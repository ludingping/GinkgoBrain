"""Export Zero-Lookahead A-Share Daily K-Line Fine-Tuning Dataset from PostgreSQL for Kronos-base.

Directly reads forward-adjusted A-share daily K-lines from ``public.cnstock_kline_day`` (no Qlib required),
applies GinkgoBrain's production price cleaning & suspension filtering, and builds temporally isolated
``train_data.pkl`` and ``val_data.pkl`` packages ready to copy to a GPU training machine.

Strict Zero-Lookahead Temporal Protocol:
1. Stock Universe Selection (No Forward Selection Bias):
   - Ranks non-ST stocks strictly by average daily turnover ``AVG(amount)`` INSIDE ``[train_start, train_end]``
     (default ``<= 2025-12-31``), plus optionally includes current portfolio holdings from ``public.positions``.
2. Train Split (``train_data.pkl``):
   - Contains strictly bars in ``[train_start, train_end]`` (default ``2018-01-01 .. 2025-12-31``).
   - Every sliding window's lookback AND target bars lie 100% on or before ``train_end``.
3. Validation Split (``val_data.pkl``):
   - Evaluates forecasts whose target horizon lies inside ``(train_end, val_end]`` (default ``2026-01-01 .. 2026-07-31``).
   - Prepends up to ``lookback`` bars immediately prior to ``train_end`` purely as causal lookback context so
     early-January 2026 validation targets have a full 240-bar history, marked via ``_is_target_eligible = 0/1``.
   - Strictly cuts off at ``val_end`` (``2026-07-31``), leaving ``2026-08-01 .. latest`` (90+ trading days)
     100% untouched as an out-of-sample blind backtest window for ``scripts/simulate_kronos_lgbm_90d.py``.
4. Timestamp Alignment with Production ``/predict`` API:
   - Sets A-share daily bar timestamps to ``15:00:00`` (``hour=15, minute=0``), matching ``_format_bar_iso`` in
     ``web/kronos_lgbm_service.py`` bit-for-bit.

Usage:
    .venv/bin/python scripts/export_kronos_ashare_dataset.py --top-n 600 --out-dir data/kronos_ashare_ft
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.db import get_contract_engine  # noqa: E402
from web.service import prepare_clean_kline_frame  # noqa: E402


def format_kronos_kline_frame(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Convert cleaned GinkgoBrain daily K-line DataFrame into Kronos 6D + timestamp format.

    Filters out suspended bars (``suspension != 0``) so zero-volume halted rows do not distort
    sliding-window Z-score statistics, and sets daily close timestamps to 15:00:00 to match
    ``web/kronos_lgbm_service.py`` live inference.
    """
    if clean_df.empty:
        return pd.DataFrame()

    df = clean_df.copy()
    if "suspension" in df.columns:
        df = df[pd.to_numeric(df["suspension"], errors="coerce").fillna(0) == 0].copy()
    if df.empty:
        return pd.DataFrame()

    base_dates = pd.to_datetime(df.index).normalize()
    ts_15 = base_dates + pd.Timedelta(hours=15)

    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)
    if "amount" in df.columns:
        amt = (
            pd.to_numeric(df["amount"], errors="coerce")
            .fillna(df["close"] * df["volume"])
            .clip(lower=0.0)
            .astype(np.float32)
        )
    else:
        amt = (df["close"].astype(float) * vol.astype(float)).clip(lower=0.0).astype(np.float32)

    out = pd.DataFrame(
        {
            "open": df["open"].astype(np.float32).to_numpy(),
            "high": df["high"].astype(np.float32).to_numpy(),
            "low": df["low"].astype(np.float32).to_numpy(),
            "close": df["close"].astype(np.float32).to_numpy(),
            "volume": vol.to_numpy(),
            "amount": amt.to_numpy(),
            # Compatibility aliases for official shiyu-coder/Kronos Qlib scripts
            "vol": vol.to_numpy(),
            "amt": amt.to_numpy(),
            "minute": np.zeros(len(df), dtype=np.int16),
            "hour": np.full(len(df), 15, dtype=np.int16),
            "weekday": ts_15.dayofweek.astype(np.int16).to_numpy(),
            "day": ts_15.day.astype(np.int16).to_numpy(),
            "month": ts_15.month.astype(np.int16).to_numpy(),
        },
        index=pd.DatetimeIndex(ts_15, name="datetime"),
    )
    # Enforce strict OHLC geometric consistency
    out["high"] = np.maximum.reduce([out["high"], out["open"], out["close"], out["low"]])
    out["low"] = np.minimum.reduce([out["low"], out["open"], out["close"], out["high"]])
    return out


def split_stock_frame_temporally(
    kdf: pd.DataFrame,
    *,
    train_start: str,
    train_end: str,
    val_end: str,
    lookback: int = 240,
    pred_len: int = 5,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, int]]:
    """Split a single stock's formatted K-line frame into strict train & val DataFrames.

    - ``train_df``: rows in ``[train_start, train_end]``, with ``_is_target_eligible = 1``.
      Requires ``len(train_df) >= lookback + pred_len``.
    - ``val_df``: rows ``<= val_end`` consisting of:
      * up to ``lookback`` warmup context bars in ``<= train_end`` (``_is_target_eligible = 0``), plus
      * validation bars in ``(train_end, val_end]`` (``_is_target_eligible = 1``).
      Requires ``len(post_train_bars) >= pred_len`` and ``len(val_df) >= lookback + pred_len``.
    """
    if kdf.empty:
        return None, None, {"train_windows": 0, "val_windows": 0}

    ts_train_start = pd.Timestamp(train_start).normalize()
    ts_train_end = pd.Timestamp(train_end).normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    ts_val_end = pd.Timestamp(val_end).normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    win_size = int(lookback) + int(pred_len)

    # 1. Training slice: strictly [train_start, train_end]
    tr = kdf.loc[(kdf.index >= ts_train_start) & (kdf.index <= ts_train_end)].copy()
    if len(tr) >= win_size:
        tr["_is_target_eligible"] = np.ones(len(tr), dtype=np.int8)
        n_tr_win = len(tr) - win_size + 1
    else:
        tr = None
        n_tr_win = 0

    # 2. Validation slice: strictly <= val_end, with lookback prefix from <= train_end
    pre_context = kdf.loc[kdf.index <= ts_train_end].tail(int(lookback)).copy()
    val_body = kdf.loc[(kdf.index > ts_train_end) & (kdf.index <= ts_val_end)].copy()

    if len(val_body) >= int(pred_len) and (len(pre_context) + len(val_body)) >= win_size:
        pre_context["_is_target_eligible"] = np.zeros(len(pre_context), dtype=np.int8)
        val_body["_is_target_eligible"] = np.ones(len(val_body), dtype=np.int8)
        va = pd.concat([pre_context, val_body], axis=0)
        # Count valid windows whose prediction horizon [i + lookback : i + win_size] starts in val_body
        elig = va["_is_target_eligible"].to_numpy(dtype=np.int8)
        n_va_win = sum(1 for i in range(len(va) - win_size + 1) if elig[i + lookback] == 1)
        if n_va_win <= 0:
            va = None
    else:
        va = None
        n_va_win = 0

    return tr, va, {"train_windows": int(n_tr_win), "val_windows": int(n_va_win)}


def select_candidate_stock_codes(
    *,
    top_n: int,
    train_start: str,
    train_end: str,
    min_train_bars: int = 320,
    include_holdings: bool = True,
    explicit_symbols: list[str] | None = None,
) -> list[str]:
    """Select active non-ST A-shares ranked strictly by pre-cutoff training turnover (zero lookahead)."""
    if explicit_symbols:
        return sorted({s.strip() for s in explicit_symbols if s.strip()})

    sql_liquid = """
        SELECT k.stock_code,
               COUNT(*) AS bar_cnt,
               AVG(COALESCE(k.amount, k.close_price * k.volume)) AS avg_amt
        FROM public.cnstock_kline_day k
        LEFT JOIN public.cnstock_security_list s ON s.stock_code = k.stock_code
        WHERE k.trade_time >= :tr_start
          AND k.trade_time <= :tr_end
          AND k.suspension = 0
          AND k.close_price > 0
          AND COALESCE(s.stock_name, '') NOT ILIKE '%ST%'
          AND LEFT(k.stock_code, 3) IN ('000', '001', '002', '003', '300', '301', '600', '601', '603', '605', '688')
        GROUP BY k.stock_code
        HAVING COUNT(*) >= :min_bars
        ORDER BY AVG(COALESCE(k.amount, k.close_price * k.volume)) DESC
    """
    params: dict[str, Any] = {
        "tr_start": train_start,
        "tr_end": train_end,
        "min_bars": int(min_train_bars),
    }
    if top_n > 0:
        sql_liquid += " LIMIT :lim"
        params["lim"] = int(top_n)

    with get_contract_engine().connect() as conn:
        df_liq = pd.read_sql(text(sql_liquid), conn, params=params)
        codes = [str(c).strip() for c in df_liq["stock_code"].tolist() if str(c).strip()]

        if include_holdings:
            try:
                df_pos = pd.read_sql(
                    text(
                        "SELECT DISTINCT security_code FROM public.positions "
                        "WHERE security_code ~ '^[0-9]{6}$' AND LEFT(security_code, 3) NOT IN ('159', '510', '520')"
                    ),
                    conn,
                )
                for hc in df_pos["security_code"].tolist():
                    hc_s = str(hc).strip()
                    if hc_s and hc_s not in codes:
                        codes.append(hc_s)
            except Exception:
                pass

    return codes


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_dataset(
    *,
    out_dir: Path,
    top_n: int = 600,
    train_start: str = "2018-01-01",
    train_end: str = "2025-12-31",
    val_end: str = "2026-07-31",
    lookback: int = 240,
    pred_len: int = 5,
    min_train_bars: int = 320,
    include_holdings: bool = True,
    explicit_symbols: list[str] | None = None,
    batch_size_sql: int = 120,
) -> dict[str, Any]:
    """Export ``train_data.pkl``, ``val_data.pkl``, and ``dataset_manifest.json`` to ``out_dir``."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"▶ 正在筛选训练期 ({train_start} → {train_end}) 高流动性非 ST 沪深 A 股池 (Top-N={top_n if top_n > 0 else 'ALL'})...",
        flush=True,
    )
    codes = select_candidate_stock_codes(
        top_n=top_n,
        train_start=train_start,
        train_end=train_end,
        min_train_bars=min_train_bars,
        include_holdings=include_holdings,
        explicit_symbols=explicit_symbols,
    )
    if not codes:
        raise RuntimeError("未筛选到满足条件的 A 股代码，请检查数据库连接或时间区间")
    print(f"  候选股票数: {len(codes)} 只。开始批量加载并执行无未来时间切分...", flush=True)

    train_dict: dict[str, pd.DataFrame] = {}
    val_dict: dict[str, pd.DataFrame] = {}
    total_train_windows = 0
    total_val_windows = 0
    total_train_rows = 0
    total_val_rows = 0

    sql_batch = """
        SELECT stock_code, trade_time, open_price, high_price, low_price, close_price,
               volume, amount, pre_close, suspension
        FROM public.cnstock_kline_day
        WHERE stock_code = ANY(:codes)
          AND trade_time >= :q_start
          AND trade_time <= :q_end
        ORDER BY stock_code ASC, trade_time ASC
    """
    q_start = (pd.Timestamp(train_start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    q_end = (pd.Timestamp(val_end) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")

    with get_contract_engine().connect() as conn:
        for b_start in range(0, len(codes), batch_size_sql):
            sub_codes = codes[b_start : b_start + batch_size_sql]
            bdf = pd.read_sql(
                text(sql_batch),
                conn,
                params={"codes": sub_codes, "q_start": q_start, "q_end": q_end},
                parse_dates=["trade_time"],
            )
            if bdf.empty:
                continue
            bdf["stock_code"] = bdf["stock_code"].astype(str).str.strip()
            for code, raw_sub in bdf.groupby("stock_code", sort=False):
                raw_k = raw_sub.drop(columns=["stock_code"]).reset_index(drop=True)
                clean_df, qc = prepare_clean_kline_frame(raw_k, code)
                if not qc.get("has_kline") or clean_df.empty:
                    continue
                kdf = format_kronos_kline_frame(clean_df)
                tr_df, va_df, stats = split_stock_frame_temporally(
                    kdf,
                    train_start=train_start,
                    train_end=train_end,
                    val_end=val_end,
                    lookback=lookback,
                    pred_len=pred_len,
                )
                if tr_df is not None:
                    train_dict[code] = tr_df
                    total_train_windows += stats["train_windows"]
                    total_train_rows += len(tr_df)
                if va_df is not None:
                    val_dict[code] = va_df
                    total_val_windows += stats["val_windows"]
                    total_val_rows += len(va_df)

            done_n = min(len(codes), b_start + batch_size_sql)
            print(
                f"  已处理 {done_n}/{len(codes)} 只 | 有效训练股={len(train_dict)} (窗口={total_train_windows:,}) "
                f"| 有效验证股={len(val_dict)} (窗口={total_val_windows:,})",
                flush=True,
            )

    if not train_dict or not val_dict:
        raise RuntimeError(f"导出样本为空 (train={len(train_dict)}, val={len(val_dict)})，请检查时间区间设置")

    train_pkl = out_dir / "train_data.pkl"
    val_pkl = out_dir / "val_data.pkl"
    manifest_json = out_dir / "dataset_manifest.json"

    with train_pkl.open("wb") as f:
        pickle.dump(train_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with val_pkl.open("wb") as f:
        pickle.dump(val_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = round(time.perf_counter() - t0, 2)
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "base_model_target": "NeoQuasar/Kronos-base",
        "tokenizer_target": "NeoQuasar/Kronos-Tokenizer-base",
        "temporal_protocol": {
            "train_start": train_start,
            "train_end": train_end,
            "val_target_start": f"first trading day after {train_end}",
            "val_end": val_end,
            "blind_test_reserved_after": val_end,
            "lookback_window": int(lookback),
            "predict_window": int(pred_len),
            "daily_timestamp_anchor": "15:00:00 (matches /predict live API)",
        },
        "counts": {
            "candidate_stocks": len(codes),
            "train_stocks": len(train_dict),
            "val_stocks": len(val_dict),
            "train_total_bars": total_train_rows,
            "val_total_bars_with_context": total_val_rows,
            "train_sliding_windows_stride1": total_train_windows,
            "val_sliding_windows_stride1": total_val_windows,
        },
        "files": {
            "train_pkl": {
                "name": train_pkl.name,
                "size_mb": round(train_pkl.stat().st_size / (1024 * 1024), 2),
                "sha256": _sha256_file(train_pkl),
            },
            "val_pkl": {
                "name": val_pkl.name,
                "size_mb": round(val_pkl.stat().st_size / (1024 * 1024), 2),
                "sha256": _sha256_file(val_pkl),
            },
        },
        "elapsed_seconds": elapsed,
    }
    manifest_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"✅ A 股无未来微调数据集导出完成 (耗时 {elapsed}s)")
    print(f"  输出目录   : {out_dir}")
    print(f"  训练集文件 : {train_pkl.name} ({manifest['files']['train_pkl']['size_mb']} MB, {len(train_dict)} 只股票, {total_train_windows:,} 窗口)")
    print(f"  验证集文件 : {val_pkl.name} ({manifest['files']['val_pkl']['size_mb']} MB, {len(val_dict)} 只股票, {total_val_windows:,} 窗口)")
    print(f"  盲测保留期 : > {val_end} (完全未入盘，供 simulate_kronos_lgbm_90d.py 独立验收)")
    print("=" * 86)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="从本地 PostgreSQL 导出无未来泄露的 Kronos-base A 股专属微调数据集",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "kronos_ashare_ft", help="导出目录")
    ap.add_argument("--top-n", type=int, default=600, help="按训练期日均成交额选取前 N 只活跃非 ST 股（0=全部合格股）")
    ap.add_argument("--symbols", nargs="*", default=None, help="可选：显式指定股票代码列表（覆盖 --top-n）")
    ap.add_argument("--train-start", default="2018-01-01", help="训练集起始日期（含）")
    ap.add_argument("--train-end", default="2025-12-31", help="训练集截止日期（含）")
    ap.add_argument("--val-end", default="2026-07-31", help="验证集截止日期（含；此日期之后留作 90 日盲测回测）")
    ap.add_argument("--lookback", type=int, default=240, help="回看窗口长度（与线上 /predict 对齐）")
    ap.add_argument("--pred-len", type=int, default=5, help="预测步长 H（与线上 /predict 对齐）")
    ap.add_argument("--min-train-bars", type=int, default=320, help="单股在训练期内最少有效非停牌日线根数")
    ap.add_argument("--no-holdings", action="store_true", help="不自动并入 positions 表中的自选/持仓个股")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    export_dataset(
        out_dir=args.out_dir,
        top_n=args.top_n,
        train_start=args.train_start,
        train_end=args.train_end,
        val_end=args.val_end,
        lookback=args.lookback,
        pred_len=args.pred_len,
        min_train_bars=args.min_train_bars,
        include_holdings=not args.no_holdings,
        explicit_symbols=args.symbols,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
