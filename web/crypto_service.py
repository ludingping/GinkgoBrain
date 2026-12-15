"""Cryptocurrency portfolio, multi-timeframe technical regime indicators, and
Binance derivatives / sentiment service for the GinkgoBrain 4K Crypto Terminal.

Integrates:
- ``public.positions`` (market_id = 4, CC) + ``accounts`` + ``brokers``
- ``public.crypto_kline_1d`` / ``crypto_kline_4h`` / ``crypto_kline_1h``
- ``public.crypto_funding_binance`` (perpetual funding rate)
- ``public.crypto_open_interest_binance`` (open interest coin & USD)
- ``public.crypto_liquidation_5min`` (long vs short forced liquidations USD)
- ``public.crypto_position_ratio_binance`` (top_position, top_account, global_account, taker_vol)
- ``public.crypto_fear_greed_index`` (0–100 crypto market sentiment)
- ``public.crypto_ticker_binance`` (latest 24h ticker snapshot)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from indicator_research.interpretation import (
    describe_direction,
    describe_donchian,
    describe_momentum,
    describe_regime,
    describe_volatility,
    describe_volume_confirmation,
)
from utils.db import get_contract_engine, get_engine
from web.service import (
    CACHE_TTL_SECONDS,
    _clean_num,
    _collect_recent_events,
    _extract_divergence_points,
    _extract_signal_points,
    _extract_volatility_markers,
    _serialize_runs,
    _series_to_list,
    align_orders_to_kline_bars,
    compute_full_indicators_from_frame,
    extract_latest_summary,
)

SUPPORTED_TIMEFRAMES: dict[str, dict[str, Any]] = {
        "1d": {
        "table": "public.crypto_kline_1d",
        "bucket": "1 day",
        "pandas_delta": pd.Timedelta(days=1),
        "label": "1D 日线",
        "bars_per_year": 365.0,
        "max_warmup_bars": 2600,
        "date_fmt": "%Y-%m-%d",
        "default_span_days": 730,
    },
    "4h": {
        "table": "public.crypto_kline_4h",
        "bucket": "4 hours",
        "pandas_delta": pd.Timedelta(hours=4),
        "label": "4H 四小时",
        "bars_per_year": 365.0 * 6.0,
        "max_warmup_bars": 4500,
        "date_fmt": "%Y-%m-%d %H:%M",
        "default_span_days": 180,
    },
    "1h": {
        "table": "public.crypto_kline_1h",
        "bucket": "1 hour",
        "pandas_delta": pd.Timedelta(hours=1),
        "label": "1H 一小时",
        "bars_per_year": 365.0 * 24.0,
        "max_warmup_bars": 4500,
        "date_fmt": "%Y-%m-%d %H:%M",
        "default_span_days": 60,
    },
}


@dataclass
class CachedCryptoComputation:
    created_at: float
    symbol: str
    timeframe: str
    full_df: pd.DataFrame
    qc: dict[str, Any]
    indicator_count: int


_CRYPTO_CACHE: dict[tuple[str, str], CachedCryptoComputation] = {}
_CRYPTO_AUX_CACHE: dict[str, tuple[float, Any]] = {}


def clear_crypto_caches() -> None:
    _CRYPTO_CACHE.clear()
    _CRYPTO_AUX_CACHE.clear()


def _normalize_tf(tf: str | None) -> str:
    t = (tf or "1d").strip().lower()
    return t if t in SUPPORTED_TIMEFRAMES else "1d"


def get_latest_fear_greed() -> dict[str, Any] | None:
    """Return latest Crypto Fear & Greed Index row."""
    now = time.monotonic()
    if "fg_latest" in _CRYPTO_AUX_CACHE and now - _CRYPTO_AUX_CACHE["fg_latest"][0] < CACHE_TTL_SECONDS:
        return _CRYPTO_AUX_CACHE["fg_latest"][1]

    with get_contract_engine().connect() as conn:
        row = conn.execute(
            text(
                "SELECT date, value, value_classification "
                "FROM public.crypto_fear_greed_index "
                "ORDER BY date DESC LIMIT 1"
            )
        ).fetchone()
    if not row:
        return None
    res = {
        "date": str(row[0]),
        "value": int(row[1]),
        "classification": str(row[2]),
    }
    _CRYPTO_AUX_CACHE["fg_latest"] = (now, res)
    return res


def list_available_crypto_symbols() -> list[dict[str, Any]]:
    """List all symbols present in ``crypto_kline_1d`` or ``positions`` (market_id=4)."""
    now = time.monotonic()
    if "symbols" in _CRYPTO_AUX_CACHE and now - _CRYPTO_AUX_CACHE["symbols"][0] < CACHE_TTL_SECONDS:
        return _CRYPTO_AUX_CACHE["symbols"][1]

    with get_contract_engine().connect() as conn:
        k_rows = conn.execute(
            text(
                "SELECT symbol, count(*), min(open_time), max(open_time) "
                "FROM public.crypto_kline_1d GROUP BY symbol ORDER BY symbol"
            )
        ).fetchall()
    items = [
        {
            "symbol": str(r[0]).strip(),
            "bars_1d": int(r[1]),
            "first_date": str(r[2])[:10],
            "last_date": str(r[3])[:10],
            "has_kline": True,
        }
        for r in k_rows
    ]
    _CRYPTO_AUX_CACHE["symbols"] = (now, items)
    return items


def _load_latest_tickers(symbols: list[str]) -> dict[str, dict[str, Any]]:
    if not symbols:
        return {}
    key = "tickers:" + ",".join(sorted(set(symbols)))
    now = time.monotonic()
    if key in _CRYPTO_AUX_CACHE and now - _CRYPTO_AUX_CACHE[key][0] < 60.0:
        return _CRYPTO_AUX_CACHE[key][1]

    sql = """
    SELECT DISTINCT ON (symbol)
        symbol, event_time, close, price_change_pct, base_volume, quote_volume, vwap, trade_count
    FROM public.crypto_ticker_binance
    WHERE symbol = ANY(:symbols)
    ORDER BY symbol, event_time DESC
    """
    out: dict[str, dict[str, Any]] = {}
    with get_contract_engine().connect() as conn:
        for r in conn.execute(text(sql), {"symbols": list(symbols)}).fetchall():
            m = r._mapping
            sym = str(m["symbol"]).strip()
            out[sym] = {
                "event_time": m["event_time"].isoformat() if m["event_time"] else None,
                "close": _clean_num(m["close"], 6),
                "change_24h_pct": _clean_num(m["price_change_pct"], 2),
                "base_volume_24h": _clean_num(m["base_volume"], 2),
                "quote_volume_24h": _clean_num(m["quote_volume"], 0),
                "vwap_24h": _clean_num(m["vwap"], 6),
                "trade_count_24h": int(m["trade_count"]) if m["trade_count"] is not None else None,
            }
    _CRYPTO_AUX_CACHE[key] = (now, out)
    return out


def _load_crypto_kline_and_derivatives(
    symbol: str,
    timeframe: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load multi-timeframe OHLCV and join aligned TimescaleDB bucketed derivatives."""
    tf = _normalize_tf(timeframe)
    cfg = SUPPORTED_TIMEFRAMES[tf]
    sym = symbol.strip()

    kline_sql = f"""
    SELECT open_time, open, high, low, close, volume
    FROM (
        SELECT open_time, open, high, low, close, volume
        FROM {cfg["table"]}
        WHERE symbol = :symbol
        ORDER BY open_time DESC
        LIMIT :limit
    ) sub
    ORDER BY open_time ASC
    """
    eng = get_contract_engine()
    with eng.connect() as conn:
        raw = pd.read_sql(
            text(kline_sql),
            conn,
            params={"symbol": sym, "limit": cfg["max_warmup_bars"]},
            parse_dates=["open_time"],
        )

        if raw.empty:
            return pd.DataFrame(), {
                "symbol": sym,
                "timeframe": tf,
                "has_kline": False,
                "reason": f"{cfg['table']} 中暂无 {sym} 的 K 线数据",
            }

        for col in ("open", "high", "low", "close", "volume"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw = raw.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
        ts_utc = pd.to_datetime(raw["open_time"], utc=True)
        raw["ts_utc"] = ts_utc
        dup_count = int(raw["ts_utc"].duplicated().sum())
        if dup_count:
            raw = raw.drop_duplicates(subset=["ts_utc"], keep="last")
        raw = raw.sort_values("ts_utc").reset_index(drop=True)

        nonpos = (raw[["open", "high", "low", "close"]] <= 0).any(axis=1)
        nonpos_count = int(nonpos.sum())
        if nonpos_count:
            raw = raw[~nonpos].reset_index(drop=True)

        if len(raw) < 10:
            return pd.DataFrame(), {
                "symbol": sym,
                "timeframe": tf,
                "has_kline": False,
                "reason": f"{sym} 有效 K 线不足 10 根",
            }

        min_ts = raw["ts_utc"].iloc[0].to_pydatetime()
        bucket_str = cfg["bucket"]

        # 1. Perpetual Funding Rate (bucket average, expressed in bp = rate * 10000 and annualized %)
        fr_df = pd.read_sql(
            text(
                f"""
                SELECT time_bucket('{bucket_str}', funding_time) AS ts_utc,
                       avg(funding_rate) AS funding_rate
                FROM public.crypto_funding_binance
                WHERE symbol = :symbol AND source = 'predicted' AND funding_time >= :since
                GROUP BY 1 ORDER BY 1 ASC
                """
            ),
            conn,
            params={"symbol": sym, "since": min_ts},
            parse_dates=["ts_utc"],
        )

        # 2. Open Interest (coin & USD notional)
        oi_df = pd.read_sql(
            text(
                f"""
                SELECT time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       avg(sum_open_interest) AS oi_coin,
                       avg(sum_open_interest_value) AS oi_usd
                FROM public.crypto_open_interest_binance
                WHERE symbol = :symbol AND bucket_time >= :since
                GROUP BY 1 ORDER BY 1 ASC
                """
            ),
            conn,
            params={"symbol": sym, "since": min_ts},
            parse_dates=["ts_utc"],
        )

        # 3. Forced Liquidations (side='sell' -> long liquidated; side='buy' -> short liquidated)
        liq_df = pd.read_sql(
            text(
                f"""
                SELECT time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       sum(CASE WHEN side = 'sell' THEN cost_sum ELSE 0 END) AS liq_long_usd,
                       sum(CASE WHEN side = 'buy' THEN cost_sum ELSE 0 END) AS liq_short_usd
                FROM public.crypto_liquidation_5min
                WHERE symbol = :symbol AND bucket_time >= :since
                GROUP BY 1 ORDER BY 1 ASC
                """
            ),
            conn,
            params={"symbol": sym, "since": min_ts},
            parse_dates=["ts_utc"],
        )

        # 4. Long/Short Position & Taker Ratios
        rat_df = pd.read_sql(
            text(
                f"""
                SELECT time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       avg(CASE WHEN ratio_type = 'top_position' THEN ratio END) AS top_pos_ratio,
                       avg(CASE WHEN ratio_type = 'top_account' THEN ratio END) AS top_acc_ratio,
                       avg(CASE WHEN ratio_type = 'global_account' THEN ratio END) AS global_acc_ratio,
                       avg(CASE WHEN ratio_type = 'taker_vol' THEN ratio END) AS taker_vol_ratio
                FROM public.crypto_position_ratio_binance
                WHERE symbol = :symbol AND bucket_time >= :since
                GROUP BY 1 ORDER BY 1 ASC
                """
            ),
            conn,
            params={"symbol": sym, "since": min_ts},
            parse_dates=["ts_utc"],
        )

        # 5. Daily Fear & Greed Index (join by UTC calendar date)
        fg_df = pd.read_sql(
            text(
                """
                SELECT date AS fg_date, value AS fear_greed, value_classification AS fg_class
                FROM public.crypto_fear_greed_index
                WHERE date >= :since_date
                ORDER BY date ASC
                """
            ),
            conn,
            params={"since_date": min_ts.date()},
        )

    frame = raw.set_index("ts_utc")
    frame["suspension"] = 0

    for sub, cols in (
        (fr_df, ["funding_rate"]),
        (oi_df, ["oi_coin", "oi_usd"]),
        (liq_df, ["liq_long_usd", "liq_short_usd"]),
        (rat_df, ["top_pos_ratio", "top_acc_ratio", "global_acc_ratio", "taker_vol_ratio"]),
    ):
        if not sub.empty:
            sub["ts_utc"] = pd.to_datetime(sub["ts_utc"], utc=True)
            sub = sub.drop_duplicates(subset=["ts_utc"], keep="last").set_index("ts_utc")
            for c in cols:
                frame[c] = pd.to_numeric(sub[c], errors="coerce")
        else:
            for c in cols:
                frame[c] = np.nan

    if not fg_df.empty:
        fg_map = dict(zip(pd.to_datetime(fg_df["fg_date"]).dt.date, pd.to_numeric(fg_df["fear_greed"], errors="coerce")))
        idx_dates = pd.Series(frame.index.tz_convert("UTC").date, index=frame.index)
        frame["fear_greed"] = idx_dates.map(fg_map).ffill()
    else:
        frame["fear_greed"] = np.nan

    # Convert display timestamps to Asia/Shanghai local string
    local_idx = frame.index.tz_convert("Asia/Shanghai").tz_localize(None)
    frame.index = local_idx

    qc = {
        "symbol": sym,
        "timeframe": tf,
        "timeframe_label": cfg["label"],
        "has_kline": True,
        "first_bar": local_idx[0].strftime(cfg["date_fmt"]),
        "last_bar": local_idx[-1].strftime(cfg["date_fmt"]),
        "total_bars": int(len(frame)),
        "duplicate_bars": dup_count,
        "nonpositive_bars": nonpos_count,
        "has_funding": bool(frame["funding_rate"].notna().any()),
        "has_oi": bool(frame["oi_usd"].notna().any()),
        "has_liquidation": bool(frame["liq_long_usd"].notna().any() or frame["liq_short_usd"].notna().any()),
        "has_ratios": bool(frame["top_pos_ratio"].notna().any() or frame["global_acc_ratio"].notna().any()),
        "warmup_ready": bool(len(frame) >= 250),
    }
    return frame, qc


def _enrich_crypto_specific_indicators(full_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Add EMA9/21, 100-bar rolling drawdown, and scaled derivative metrics."""
    cfg = SUPPORTED_TIMEFRAMES[_normalize_tf(timeframe)]
    bars_per_year = cfg["bars_per_year"]

    out = full_df.copy()
    out["ema9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema21"] = out["close"].ewm(span=21, adjust=False).mean()

    # Override annualized regression slope with crypto 365d/24h bar frequency
    out["reg_slope20_ann_pct"] = np.expm1(out["reg_slope20"] * bars_per_year) * 100.0

    # 100-bar rolling max drawdown (%) — core regime metric in utils/signals.py
    roll_max100 = out["close"].rolling(100, min_periods=1).max()
    out["drawdown100_pct"] = (out["close"] / roll_max100 - 1.0) * 100.0

    # Funding rate in basis points (1 bp = 0.01% per 8h) and annualized % (3 settlements/day * 365)
    out["funding_bp"] = out["funding_rate"] * 10_000.0
    out["funding_ann_pct"] = out["funding_rate"] * 3.0 * 365.0 * 100.0
    fr_ma_win = 7 if timeframe == "1d" else (18 if timeframe == "4h" else 24)
    out["funding_bp_ma"] = out["funding_bp"].rolling(fr_ma_win, min_periods=1).mean()

    # Open interest change % and 20-bar MA
    out["oi_usd_ma20"] = out["oi_usd"].rolling(20, min_periods=3).mean()
    out["oi_change_pct"] = out["oi_usd"].pct_change(fill_method=None) * 100.0

    # Liquidation net & Laplace-smoothed imbalance [-1, +1] (+ = long squeeze, - = short squeeze)
    liq_l = out["liq_long_usd"].fillna(0.0)
    liq_s = out["liq_short_usd"].fillna(0.0)
    liq_tot = liq_l + liq_s
    eps = 0.1 * liq_tot.rolling(24, min_periods=1).mean()
    denom = (liq_tot + eps).replace(0.0, np.nan)
    out["liq_net_usd"] = liq_l - liq_s
    out["liq_imbalance"] = ((liq_l - liq_s) / denom).fillna(0.0).clip(-1.0, 1.0)
    return out


def warm_crypto_cache_batch(
    symbols: list[str],
    timeframe: str = "1d",
    force_refresh: bool = False,
) -> None:
    """Batch-load klines & derivatives for all uncached crypto symbols in 5 SQL queries total."""
    tf = _normalize_tf(timeframe)
    cfg = SUPPORTED_TIMEFRAMES[tf]
    now = time.monotonic()

    needed = []
    for raw_sym in symbols:
        s = str(raw_sym).strip()
        if not s:
            continue
        key = (s, tf)
        if not force_refresh and key in _CRYPTO_CACHE and (now - _CRYPTO_CACHE[key].created_at < CACHE_TTL_SECONDS):
            continue
        needed.append(s)

    unique_syms = sorted(set(needed))
    if not unique_syms:
        return

    bucket_str = cfg["bucket"]
    eng = get_contract_engine()
    with eng.connect() as conn:
        k_df = pd.read_sql(
            text(
                f"""
                SELECT symbol, open_time, open, high, low, close, volume
                FROM (
                    SELECT symbol, open_time, open, high, low, close, volume,
                           row_number() OVER (PARTITION BY symbol ORDER BY open_time DESC) AS rn
                    FROM {cfg["table"]}
                    WHERE symbol = ANY(:symbols)
                ) ranked
                WHERE rn <= :limit
                ORDER BY symbol ASC, open_time ASC
                """
            ),
            conn,
            params={"symbols": unique_syms, "limit": cfg["max_warmup_bars"]},
            parse_dates=["open_time"],
        )
        if k_df.empty:
            return

        k_df["ts_utc"] = pd.to_datetime(k_df["open_time"], utc=True)
        min_ts = k_df["ts_utc"].min().to_pydatetime()

        fr_df = pd.read_sql(
            text(
                f"""
                SELECT symbol, time_bucket('{bucket_str}', funding_time) AS ts_utc,
                       avg(funding_rate) AS funding_rate
                FROM public.crypto_funding_binance
                WHERE symbol = ANY(:symbols) AND source = 'predicted' AND funding_time >= :since
                GROUP BY 1, 2
                """
            ),
            conn,
            params={"symbols": unique_syms, "since": min_ts},
            parse_dates=["ts_utc"],
        )
        oi_df = pd.read_sql(
            text(
                f"""
                SELECT symbol, time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       avg(sum_open_interest) AS oi_coin,
                       avg(sum_open_interest_value) AS oi_usd
                FROM public.crypto_open_interest_binance
                WHERE symbol = ANY(:symbols) AND bucket_time >= :since
                GROUP BY 1, 2
                """
            ),
            conn,
            params={"symbols": unique_syms, "since": min_ts},
            parse_dates=["ts_utc"],
        )
        liq_df = pd.read_sql(
            text(
                f"""
                SELECT symbol, time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       sum(CASE WHEN side = 'sell' THEN cost_sum ELSE 0 END) AS liq_long_usd,
                       sum(CASE WHEN side = 'buy' THEN cost_sum ELSE 0 END) AS liq_short_usd
                FROM public.crypto_liquidation_5min
                WHERE symbol = ANY(:symbols) AND bucket_time >= :since
                GROUP BY 1, 2
                """
            ),
            conn,
            params={"symbols": unique_syms, "since": min_ts},
            parse_dates=["ts_utc"],
        )
        rat_df = pd.read_sql(
            text(
                f"""
                SELECT symbol, time_bucket('{bucket_str}', bucket_time) AS ts_utc,
                       avg(CASE WHEN ratio_type = 'top_position' THEN ratio END) AS top_pos_ratio,
                       avg(CASE WHEN ratio_type = 'top_account' THEN ratio END) AS top_acc_ratio,
                       avg(CASE WHEN ratio_type = 'global_account' THEN ratio END) AS global_acc_ratio,
                       avg(CASE WHEN ratio_type = 'taker_vol' THEN ratio END) AS taker_vol_ratio
                FROM public.crypto_position_ratio_binance
                WHERE symbol = ANY(:symbols) AND bucket_time >= :since
                GROUP BY 1, 2
                """
            ),
            conn,
            params={"symbols": unique_syms, "since": min_ts},
            parse_dates=["ts_utc"],
        )
        fg_df = pd.read_sql(
            text(
                """
                SELECT date AS fg_date, value AS fear_greed
                FROM public.crypto_fear_greed_index
                WHERE date >= :since_date
                ORDER BY date ASC
                """
            ),
            conn,
            params={"since_date": min_ts.date()},
        )

    fg_map = (
        dict(zip(pd.to_datetime(fg_df["fg_date"]).dt.date, pd.to_numeric(fg_df["fear_greed"], errors="coerce")))
        if not fg_df.empty
        else {}
    )

    fr_by_sym = {s: g for s, g in fr_df.groupby("symbol")} if not fr_df.empty else {}
    oi_by_sym = {s: g for s, g in oi_df.groupby("symbol")} if not oi_df.empty else {}
    liq_by_sym = {s: g for s, g in liq_df.groupby("symbol")} if not liq_df.empty else {}
    rat_by_sym = {s: g for s, g in rat_df.groupby("symbol")} if not rat_df.empty else {}

    fetched_at = time.monotonic()
    for sym, sub_k in k_df.groupby("symbol", sort=False):
        sym_str = str(sym).strip()
        raw = sub_k.copy()
        for col in ("open", "high", "low", "close", "volume"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw = raw.dropna(subset=["open", "high", "low", "close", "volume"])
        dup_count = int(raw["ts_utc"].duplicated().sum())
        if dup_count:
            raw = raw.drop_duplicates(subset=["ts_utc"], keep="last")
        raw = raw.sort_values("ts_utc")
        nonpos = (raw[["open", "high", "low", "close"]] <= 0).any(axis=1)
        nonpos_count = int(nonpos.sum())
        if nonpos_count:
            raw = raw[~nonpos]
        if len(raw) < 10:
            continue

        frame = raw.set_index("ts_utc")[["open", "high", "low", "close", "volume"]].copy()
        frame["suspension"] = 0

        for sub_map, cols in (
            (fr_by_sym, ["funding_rate"]),
            (oi_by_sym, ["oi_coin", "oi_usd"]),
            (liq_by_sym, ["liq_long_usd", "liq_short_usd"]),
            (rat_by_sym, ["top_pos_ratio", "top_acc_ratio", "global_acc_ratio", "taker_vol_ratio"]),
        ):
            sdf = sub_map.get(sym_str)
            if sdf is not None and not sdf.empty:
                sdf = sdf.copy()
                sdf["ts_utc"] = pd.to_datetime(sdf["ts_utc"], utc=True)
                sdf = sdf.drop_duplicates(subset=["ts_utc"], keep="last").set_index("ts_utc")
                for c in cols:
                    frame[c] = pd.to_numeric(sdf[c], errors="coerce")
            else:
                for c in cols:
                    frame[c] = np.nan

        if fg_map:
            idx_dates = pd.Series(frame.index.tz_convert("UTC").date, index=frame.index)
            frame["fear_greed"] = idx_dates.map(fg_map).ffill()
        else:
            frame["fear_greed"] = np.nan

        local_idx = frame.index.tz_convert("Asia/Shanghai").tz_localize(None)
        frame.index = local_idx

        qc = {
            "symbol": sym_str,
            "timeframe": tf,
            "timeframe_label": cfg["label"],
            "has_kline": True,
            "first_bar": local_idx[0].strftime(cfg["date_fmt"]),
            "last_bar": local_idx[-1].strftime(cfg["date_fmt"]),
            "total_bars": int(len(frame)),
            "duplicate_bars": dup_count,
            "nonpositive_bars": nonpos_count,
            "has_funding": bool(frame["funding_rate"].notna().any()),
            "has_oi": bool(frame["oi_usd"].notna().any()),
            "has_liquidation": bool(frame["liq_long_usd"].notna().any() or frame["liq_short_usd"].notna().any()),
            "has_ratios": bool(frame["top_pos_ratio"].notna().any() or frame["global_acc_ratio"].notna().any()),
            "warmup_ready": bool(len(frame) >= 250),
        }
        full_df, indicator_count = compute_full_indicators_from_frame(frame)
        full_df = _enrich_crypto_specific_indicators(full_df, tf)
        _CRYPTO_CACHE[(sym_str, tf)] = CachedCryptoComputation(
            created_at=fetched_at,
            symbol=sym_str,
            timeframe=tf,
            full_df=full_df,
            qc=qc,
            indicator_count=indicator_count + 11,
        )


def get_crypto_computation(
    symbol: str,
    timeframe: str = "1d",
    force_refresh: bool = False,
    allow_db_fetch: bool = True,
) -> CachedCryptoComputation | None:
    sym = symbol.strip()
    tf = _normalize_tf(timeframe)
    key = (sym, tf)
    now = time.monotonic()
    if not force_refresh and key in _CRYPTO_CACHE:
        cached = _CRYPTO_CACHE[key]
        if now - cached.created_at < CACHE_TTL_SECONDS:
            return cached

    if not allow_db_fetch:
        return None

    frame, qc = _load_crypto_kline_and_derivatives(sym, tf)
    if not qc.get("has_kline") or frame.empty:
        return None

    full_df, indicator_count = compute_full_indicators_from_frame(frame)
    full_df = _enrich_crypto_specific_indicators(full_df, tf)
    res = CachedCryptoComputation(
        created_at=now,
        symbol=sym,
        timeframe=tf,
        full_df=full_df,
        qc=qc,
        indicator_count=indicator_count + 11,
    )
    _CRYPTO_CACHE[key] = res
    return res


def extract_crypto_latest_summary(full_df: pd.DataFrame) -> dict[str, Any]:
    """Extend technical indicator summary with crypto derivatives & sentiment readings."""
    base = extract_latest_summary(full_df)
    latest = full_df.iloc[-1]

    def _last_valid(col: str, digits: int = 4) -> float | None:
        if col not in full_df.columns:
            return None
        s = full_df[col].dropna()
        if s.empty:
            return None
        return _clean_num(s.iloc[-1], digits)

    base.update(
        {
            "ema9": _clean_num(latest.get("ema9"), 4),
            "ema21": _clean_num(latest.get("ema21"), 4),
            "drawdown100_pct": _clean_num(latest.get("drawdown100_pct"), 2),
            "funding_bp": _last_valid("funding_bp", 2),
            "funding_ann_pct": _last_valid("funding_ann_pct", 2),
            "oi_usd": _last_valid("oi_usd", 0),
            "oi_change_pct": _last_valid("oi_change_pct", 2),
            "liq_long_usd": _clean_num(latest.get("liq_long_usd"), 0),
            "liq_short_usd": _clean_num(latest.get("liq_short_usd"), 0),
            "liq_imbalance": _clean_num(latest.get("liq_imbalance"), 3),
            "top_pos_ratio": _last_valid("top_pos_ratio", 3),
            "top_acc_ratio": _last_valid("top_acc_ratio", 3),
            "global_acc_ratio": _last_valid("global_acc_ratio", 3),
            "taker_vol_ratio": _last_valid("taker_vol_ratio", 3),
            "fear_greed": _last_valid("fear_greed", 0),
        }
    )
    return base


def describe_crypto_derivatives(df: pd.DataFrame) -> str:
    """Generate causal Chinese interpretation for Binance derivatives & Fear/Greed."""
    latest_ts = str(df["date_str"].iloc[-1])
    items: list[str] = []

    def _last(col: str) -> float | None:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        return float(s.iloc[-1]) if not s.empty else None

    fr_bp = _last("funding_bp")
    fr_ann = _last("funding_ann_pct")
    if fr_bp is not None and fr_ann is not None:
        if fr_bp >= 3.0:
            fr_state = "多头高费率拥挤参考"
            fr_note = "永续合约明显溢价，杠杆多头持续向空头付费，需警惕追高踩踏"
        elif fr_bp > 0.3:
            fr_state = "温和正费率（常态偏多）"
            fr_note = "合约略高于现货，属正常多头持仓成本区间"
        elif fr_bp <= -2.0:
            fr_state = "显著负费率贴水参考"
            fr_note = "空头拥挤付费，若现货企稳易触发空头回补（Short Squeeze）"
        elif fr_bp < -0.3:
            fr_state = "轻微负费率偏空"
            fr_note = "永续合约轻度贴水，杠杆做多意愿偏弱"
        else:
            fr_state = "费率中性平衡"
            fr_note = "多空杠杆力量相对均衡"
        items.append(
            f"**资金费率：{fr_state}。** 当前预测均值 {fr_bp:+.2f} bp（折合年化 {fr_ann:+.2f}%）；{fr_note}。"
        )

    oi_usd = _last("oi_usd")
    oi_ma20 = _last("oi_usd_ma20")
    if oi_usd is not None:
        vs_ma = ((oi_usd / oi_ma20 - 1.0) * 100.0) if (oi_ma20 and oi_ma20 > 0) else 0.0
        oi_dir = "高于" if vs_ma >= 0 else "低于"
        items.append(
            f"**合约未平仓量（OI）：${oi_usd / 1e8:.2f} 亿 USDT。** "
            f"较 20 周期均线{oi_dir} {abs(vs_ma):.1f}%；价格趋势伴随 OI 扩张代表新杠杆资金入场，OI 回落则多为存量平仓。"
        )

    tail_liq = df.tail(6)
    l_sum = float(pd.to_numeric(tail_liq["liq_long_usd"], errors="coerce").fillna(0).sum())
    s_sum = float(pd.to_numeric(tail_liq["liq_short_usd"], errors="coerce").fillna(0).sum())
    if l_sum > 0 or s_sum > 0:
        dom = "多单被动爆仓占优" if l_sum > s_sum * 1.25 else "空单被动爆仓占优" if s_sum > l_sum * 1.25 else "多空双向出清均衡"
        items.append(
            f"**近期爆仓结构（近 6 根 K 线累计）：{dom}。** "
            f"多单强平 ${l_sum / 1e4:,.1f} 万 vs 空单强平 ${s_sum / 1e4:,.1f} 万；极端单边爆仓常见于流动性猎杀后的局部衰竭点，不单独作为逆势信号。"
        )

    top_pos = _last("top_pos_ratio")
    glob_acc = _last("global_acc_ratio")
    taker_r = _last("taker_vol_ratio")
    if top_pos is not None or glob_acc is not None:
        parts = []
        if top_pos is not None:
            parts.append(f"大户持仓量多空比 {top_pos:.2f}")
        if glob_acc is not None:
            parts.append(f"全市场人数多空比 {glob_acc:.2f}")
        if taker_r is not None:
            parts.append(f"主动买卖量比 {taker_r:.2f}")
        items.append(
            f"**币安多空情绪对照：**{'，'.join(parts)}。散户人数比极高而大户持仓比回落时多现分歧；主动买卖比 > 1 表示吃单买盘占优。"
        )

    fg = _last("fear_greed")
    if fg is not None:
        fg_i = int(round(fg))
        fg_label = (
            "极度恐慌 (≤24)" if fg_i <= 24
            else "恐慌 (25–44)" if fg_i <= 44
            else "中性 (45–55)" if fg_i <= 55
            else "贪婪 (56–74)" if fg_i <= 74
            else "极度贪婪 (≥75)"
        )
        items.append(
            f"**全市场恐慌与贪婪指数：{fg_i} / 100（{fg_label}）。** 反映全加密市场情绪温度，极端恐慌或贪婪可持续较长时间，需结合趋势状态层过滤。"
        )

    dd = _last("drawdown100_pct")
    if dd is not None:
        items.append(
            f"**100 周期高点回撤：{dd:.2f}%。** 衡量当前价格距近 100 根 K 线最高收盘价的回撤深度。"
        )

    if not items:
        items.append("当前标的暂无关联的币安永续合约衍生品历史数据。")

    bullets = "\n".join(f"- {it}" for it in items)
    return (
        f"**合约衍生品与市场情绪解读｜截至 {latest_ts}**\n\n"
        f"{bullets}\n\n"
        "*衍生品费率、OI 与爆仓结构仅作杠杆拥挤度观察，不构成独立自动开平仓指令。*"
    )


def _fetch_raw_crypto_positions() -> list[dict[str, Any]]:
    query = """
    SELECT
        p.id,
        trim(p.security_code) AS security_code,
        trim(p.security_name) AS security_name,
        p.quantity,
        p.cost_price,
        p.current_price,
        p.market_id,
        m.code AS market_code,
        m.name AS market_name,
        p.account_id,
        a.short_name AS account_name,
        a.account_no,
        p.broker_id,
        b.name AS broker_name,
        p.reason,
        p.target_price,
        p.strategy,
        p.status,
        p.updated_at
    FROM public.positions p
    LEFT JOIN public.markets m ON p.market_id = m.id
    LEFT JOIN public.accounts a ON p.account_id = a.id
    LEFT JOIN public.brokers b ON p.broker_id = b.id
    WHERE p.market_id = 4 OR m.code = 'CC'
    ORDER BY p.status DESC, trim(p.security_code) ASC, p.quantity DESC, p.id ASC
    """
    with get_engine().connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text(query)).fetchall()]


def aggregate_crypto_holdings(
    raw_rows: list[dict[str, Any]],
    scope: str = "OPEN",
    timeframe: str = "1d",
    include_indicators: bool = True,
    force_refresh: bool = False,
) -> dict[str, Any]:
    scope_norm = (scope or "OPEN").upper()
    tf = _normalize_tf(timeframe)

    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        qty = float(row.get("quantity") or 0.0)
        is_open = str(row.get("status") or "").upper() != "CLOSED" and qty > 0
        rc = dict(row)
        rc["_is_open"] = is_open
        if scope_norm == "OPEN" and is_open:
            filtered.append(rc)
        elif scope_norm == "CLOSED" and not is_open:
            filtered.append(rc)
        elif scope_norm == "ALL":
            filtered.append(rc)

    symbols = sorted({str(r["security_code"]).strip() for r in filtered})
    tickers = _load_latest_tickers(symbols) if symbols else {}
    if include_indicators and symbols:
        warm_crypto_cache_batch(symbols, tf, force_refresh=force_refresh)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in filtered:
        grouped.setdefault(str(r["security_code"]).strip(), []).append(r)

    items: list[dict[str, Any]] = []
    total_mv = 0.0
    total_cost = 0.0
    total_pnl = 0.0
    open_count = 0
    kline_ready = 0

    for sym, acc_rows in grouped.items():
        open_rows = [r for r in acc_rows if r["_is_open"]]
        active_rows = open_rows if open_rows else acc_rows
        is_open_sym = len(open_rows) > 0

        total_qty = sum(float(r.get("quantity") or 0.0) for r in open_rows)
        cost_val = sum(float(r.get("quantity") or 0.0) * float(r.get("cost_price") or 0.0) for r in open_rows)
        if total_qty > 0:
            avg_cost = cost_val / total_qty
        else:
            cs = [float(r["cost_price"]) for r in active_rows if r.get("cost_price") is not None]
            avg_cost = float(np.mean(cs)) if cs else None

        comp = (
            get_crypto_computation(sym, tf, force_refresh=False, allow_db_fetch=False)
            if include_indicators
            else None
        )
        has_kline = comp is not None
        indicators = extract_crypto_latest_summary(comp.full_df) if comp is not None else None
        tk = tickers.get(sym)

        db_prices = [float(r["current_price"]) for r in active_rows if r.get("current_price") is not None]
        latest_price = (
            (tk["close"] if tk and tk.get("close") is not None else None)
            or (indicators["close"] if indicators and indicators.get("close") is not None else None)
            or (db_prices[0] if db_prices else None)
        )

        mv = (total_qty * latest_price) if (total_qty > 0 and latest_price is not None) else 0.0
        pnl_amt = (mv - cost_val) if (total_qty > 0 and latest_price is not None) else None
        pnl_pct = (pnl_amt / cost_val * 100.0) if (pnl_amt is not None and cost_val > 0) else None

        targets = [
            (float(r.get("quantity") or 0.0), float(r["target_price"]))
            for r in active_rows
            if r.get("target_price") is not None and float(r["target_price"]) > 0
        ]
        target_price: float | None = None
        if targets:
            tq = sum(q for q, _ in targets)
            target_price = (sum(q * t for q, t in targets) / tq) if tq > 0 else max(t for _, t in targets)

        upside_pct = (
            (target_price / latest_price - 1.0) * 100.0
            if (target_price and latest_price and latest_price > 0)
            else None
        )

        strategies: list[str] = []
        reasons: list[str] = []
        accounts_detail: list[dict[str, Any]] = []
        for r in acc_rows:
            st = (r.get("strategy") or "").strip()
            if st and st not in strategies:
                strategies.append(st)
            rsn = (r.get("reason") or "").strip()
            if rsn and rsn not in reasons:
                reasons.append(rsn)
            accounts_detail.append(
                {
                    "position_id": r["id"],
                    "account_name": r.get("account_name") or "币安账户",
                    "broker_name": r.get("broker_name"),
                    "status": "OPEN" if r["_is_open"] else "CLOSED",
                    "quantity": _clean_num(r.get("quantity"), 5),
                    "cost_price": _clean_num(r.get("cost_price"), 4),
                    "current_price": _clean_num(r.get("current_price"), 4),
                    "target_price": _clean_num(r.get("target_price"), 4),
                    "strategy": st or None,
                    "reason": rsn or None,
                    "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
                }
            )

        base_asset = sym.split("/")[0] if "/" in sym else sym
        if is_open_sym:
            open_count += 1
            total_mv += mv
            total_cost += cost_val
            if pnl_amt is not None:
                total_pnl += pnl_amt
        if has_kline:
            kline_ready += 1

        items.append(
            {
                "symbol": sym,
                "base_asset": base_asset,
                "display_name": (active_rows[0].get("security_name") or base_asset).strip(),
                "status": "OPEN" if is_open_sym else "CLOSED",
                "has_kline": has_kline,
                "account_count": len(active_rows),
                "account_names": [a["account_name"] for a in accounts_detail if a["status"] == ("OPEN" if is_open_sym else "CLOSED")],
                "accounts": accounts_detail,
                "quantity": _clean_num(total_qty, 5),
                "avg_cost_price": _clean_num(avg_cost, 4),
                "negative_cost": bool(avg_cost is not None and avg_cost <= 0),
                "latest_price": _clean_num(latest_price, 6),
                "ticker": tk,
                "market_value": _clean_num(mv, 2),
                "cost_value": _clean_num(cost_val, 2),
                "pnl_amount": _clean_num(pnl_amt, 2),
                "pnl_pct": _clean_num(pnl_pct, 2),
                "target_price": _clean_num(target_price, 4),
                "upside_to_target_pct": _clean_num(upside_pct, 2),
                "strategy": " / ".join(strategies) if strategies else None,
                "reason": "；".join(reasons) if reasons else None,
                "indicators": indicators,
            }
        )

    for it in items:
        mv = it.get("market_value") or 0.0
        it["weight_pct"] = round(mv / total_mv * 100.0, 2) if (total_mv > 0 and mv > 0) else 0.0

    items.sort(
        key=lambda x: (
            0 if x["status"] == "OPEN" else 1,
            0 if x["has_kline"] else 1,
            -(x.get("market_value") or 0.0),
            x["symbol"],
        )
    )

    counts = {
        "OPEN": len({str(r["security_code"]).strip() for r in raw_rows if str(r.get("status") or "").upper() != "CLOSED" and float(r.get("quantity") or 0.0) > 0}),
        "CLOSED": len({str(r["security_code"]).strip() for r in raw_rows if str(r.get("status") or "").upper() == "CLOSED" or float(r.get("quantity") or 0.0) <= 0}),
        "ALL": len({str(r["security_code"]).strip() for r in raw_rows}),
    }

    return {
        "scope": scope_norm,
        "timeframe": tf,
        "counts": counts,
        "fear_greed": get_latest_fear_greed(),
        "available_symbols": list_available_crypto_symbols(),
        "summary": {
            "total_securities": len(items),
            "open_securities": open_count,
            "kline_ready_securities": kline_ready,
            "total_market_value": round(total_mv, 2),
            "total_cost_value": round(total_cost, 2),
            "total_pnl_amount": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl / total_cost * 100.0, 2) if total_cost > 0 else None,
        },
        "items": items,
    }


def get_crypto_holdings_payload(
    scope: str = "OPEN",
    timeframe: str = "1d",
    force_refresh: bool = False,
) -> dict[str, Any]:
    raw_rows = _fetch_raw_crypto_positions()
    return aggregate_crypto_holdings(
        raw_rows, scope=scope, timeframe=timeframe, include_indicators=True, force_refresh=force_refresh
    )


def _build_crypto_readings_table(df: pd.DataFrame) -> list[dict[str, str]]:
    latest = df.iloc[-1]

    def fmt(val: Any, spec: str, suffix: str = "") -> str:
        c = _clean_num(val)
        if c is None:
            return "NaN / 暂无"
        return f"{c:{spec}}{suffix}"

    def last_col(col: str) -> float | None:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        return float(s.iloc[-1]) if not s.empty else None

    price_fmt = ".2f" if (_clean_num(latest["close"]) or 0) >= 10 else ".4f"
    rows = [
        ("基础", "最新收盘价 (USDT)", fmt(latest["close"], price_fmt), "本周期涨跌 " + fmt(latest.get("change_pct"), "+.2f", "%")),
        ("基础", "100周期高点回撤", fmt(latest.get("drawdown100_pct"), ".2f", "%"), "距近100根K线最高收盘价回撤幅度"),
        ("衍生品", "预测资金费率 (8h / 年化)", f"{fmt(last_col('funding_bp'), '+.2f', ' bp')} ({fmt(last_col('funding_ann_pct'), '+.2f', '%')})", ">0 多付空；显著负值常见空头拥挤贴水"),
        ("衍生品", "合约未平仓量 (OI USD)", f"${fmt((last_col('oi_usd') or 0) / 1e8 if last_col('oi_usd') else None, '.2f', ' 亿')}", "币安U本位永续合约总持仓名义价值"),
        ("衍生品", "本周期多/空爆仓", f"多 ${fmt(latest.get('liq_long_usd'), ',.0f')} / 空 ${fmt(latest.get('liq_short_usd'), ',.0f')}", f"爆仓不平衡度 {fmt(latest.get('liq_imbalance'), '+.3f')}"),
        ("衍生品", "大户持仓比 / 全市场人数比", f"{fmt(last_col('top_pos_ratio'), '.2f')} / {fmt(last_col('global_acc_ratio'), '.2f')}", f"主动买卖量比 {fmt(last_col('taker_vol_ratio'), '.2f')}"),
        ("情绪", "恐慌与贪婪指数", fmt(last_col("fear_greed"), ".0f", " / 100"), "≤24 极度恐慌，≥75 极度贪婪"),
        ("方向层", "Close / SMA200 − 1", fmt(latest.get("close_vs_sma200_pct"), "+.2f", "%"), f"SMA200 20周期斜率 {fmt(latest.get('sma200_slope20') * 100 if pd.notna(latest.get('sma200_slope20')) else None, '+.2f', '%')}"),
        ("方向层", "EMA9 / EMA21 / SMA200", f"{fmt(latest.get('ema9'), price_fmt)} / {fmt(latest.get('ema21'), price_fmt)} / {fmt(latest.get('sma200'), price_fmt)}", "短中长期趋势均线参照"),
        ("方向层", "DIF / DEA / 2×Hist", f"{fmt(latest.get('dif'), '.3f')} / {fmt(latest.get('dea'), '.3f')} / {fmt(latest.get('macd_hist'), '+.3f')}", "MACD 零轴与短期动量交叉"),
        ("动量层", "RSI14 / KDJ (K/D)", f"{fmt(latest.get('rsi14'), '.1f')} / ({fmt(latest.get('kdj_k'), '.0f')}/{fmt(latest.get('kdj_d'), '.0f')})", "50 为强弱中轴，70/30 动量温度"),
        ("动量层", "ROC20 / CCI20", f"{fmt(latest.get('roc20'), '+.2f', '%')} / {fmt(latest.get('cci20'), '+.1f')}", "20周期涨跌幅与 ±100 统计偏离"),
        ("波动层", "BW 126周期分位 / %B", f"{fmt(latest.get('bb_width_rank126') * 100 if pd.notna(latest.get('bb_width_rank126')) else None, '.1f', '%')} / {fmt(latest.get('bb_pct_b'), '.3f')}", "≤10% Squeeze 波动压缩，不预示突破方向"),
        ("波动层", "NATR14 (%)", fmt(latest.get("natr14"), ".2f", "%"), "ATR14 / Close 相对真实波幅"),
        ("量价层", "MFI14 / 20周期量比", f"{fmt(latest.get('mfi14'), '.1f')} / {fmt(latest.get('volume_ratio20'), '.2f', 'x')}", "量价加权强弱与当期放缩量倍数"),
        ("状态层", "ADX14 (+DI / −DI)", f"{fmt(latest.get('adx14'), '.1f')} ({fmt(latest.get('plus_di'), '.1f')} / {fmt(latest.get('minus_di'), '.1f')})", "20/25/40 趋势强度阈值参考"),
        ("状态层", "CHOP14 / ER10 / VHF20", f"{fmt(latest.get('chop14'), '.1f')} / {fmt(latest.get('er10'), '.2f')} / {fmt(latest.get('vhf20'), '.2f')}", ">61.8 震荡，<38.2 趋势；ER/VHF 路径效率"),
        ("状态层", "20周期回归 (日均/R²)", f"{fmt(latest.get('reg_slope20_bp'), '+.1f', ' bp/bar')} / R²={fmt(latest.get('reg_r2_20'), '.3f')}", "对数价格线性拟合斜率与质量"),
    ]
    return [{"layer": l, "metric": m, "value": v, "note": n} for l, m, v, n in rows]


def _fetch_crypto_orders(symbol: str, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Fetch real spot & futures BUY/SELL executions for ``symbol`` from ``public.orders``."""
    sym = symbol.strip().upper()
    if not sym:
        return []
    sym_noslash = sym.replace("/", "")
    cache_key = f"orders_cc:{sym}"
    now = time.monotonic()
    if not force_refresh and cache_key in _CRYPTO_AUX_CACHE and now - _CRYPTO_AUX_CACHE[cache_key][0] < CACHE_TTL_SECONDS:
        return _CRYPTO_AUX_CACHE[cache_key][1]

    sql = """
    SELECT
        o.id,
        trim(o.security_code) AS security_code,
        trim(o.security_name) AS security_name,
        o.side,
        o.price,
        o.quantity,
        o.fee,
        o.capital_amount,
        o.motive,
        o.trade_time,
        a.short_name AS account_name
    FROM public.orders o
    JOIN public.accounts a ON a.id = o.account_id
    WHERE a.market_id = 4
      AND upper(trim(o.security_code)) IN (:sym, :sym_noslash)
    ORDER BY o.trade_time ASC, o.id ASC
    """
    try:
        with get_engine().connect() as conn:
            rows = [
                dict(r._mapping)
                for r in conn.execute(text(sql), {"sym": sym, "sym_noslash": sym_noslash}).fetchall()
            ]
    except Exception:
        return []
    _CRYPTO_AUX_CACHE[cache_key] = (now, rows)
    return rows


def get_crypto_detail_payload(
    symbol: str,
    timeframe: str = "1d",
    days: int | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    sym = symbol.strip().upper()
    tf = _normalize_tf(timeframe)
    cfg = SUPPORTED_TIMEFRAMES[tf]

    raw_positions = [r for r in _fetch_raw_crypto_positions() if str(r["security_code"]).strip().upper() == sym]
    holding_info: dict[str, Any] | None = None
    if raw_positions:
        agg = aggregate_crypto_holdings(raw_positions, scope="ALL", timeframe=tf, include_indicators=False)
        if agg["items"]:
            holding_info = agg["items"][0]

    tickers = _load_latest_tickers([sym])
    tk = tickers.get(sym)
    comp = get_crypto_computation(sym, tf, force_refresh=force_refresh)
    raw_orders = _fetch_crypto_orders(sym, force_refresh=force_refresh)

    if comp is None:
        return {
            "has_kline": False,
            "crypto": {
                "symbol": sym,
                "base_asset": sym.split("/")[0] if "/" in sym else sym,
                "timeframe": tf,
                "timeframe_label": cfg["label"],
                "ticker": tk,
                "holding": holding_info,
                "fear_greed": get_latest_fear_greed(),
            },
            "trades": align_orders_to_kline_bars(
                pd.DataFrame(),
                raw_orders,
                bar_mode="crypto_bucket",
                bar_duration=cfg["pandas_delta"],
                price_digits=4,
            ),
            "message": f"{sym} 在 {cfg['table']} 中暂无历史 K 线数据，仅展示持仓记录。",
        }

    full_df = comp.full_df
    span_days = cfg["default_span_days"] if days is None else days
    if span_days and span_days > 0:
        cutoff_ts = full_df.index.max() - pd.Timedelta(days=int(span_days))
        sliced = full_df[full_df.index >= cutoff_ts].copy()
        if len(sliced) < 20:
            sliced = full_df.tail(min(120, len(full_df))).copy()
    else:
        sliced = full_df.copy()

    # Cap max rendered bars to 1500 so high-frequency 1h/4h canvas rendering stays instant
    if len(sliced) > 1500:
        sliced = sliced.tail(1500).copy()

    df = sliced.reset_index(names="date")
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime(cfg["date_fmt"])

    price_digits = 2 if (float(df["close"].iloc[-1]) >= 50) else (4 if float(df["close"].iloc[-1]) >= 1 else 5)

    interpretations: dict[str, str] = {"derivatives": describe_crypto_derivatives(df)}
    if len(df) >= 2:
        for key, fn in (
            ("direction", describe_direction),
            ("donchian", describe_donchian),
            ("regime", describe_regime),
            ("momentum", describe_momentum),
            ("volatility", describe_volatility),
            ("volume", describe_volume_confirmation),
        ):
            try:
                interpretations[key] = fn(df)
            except Exception as exc:  # pragma: no cover
                interpretations[key] = f"状态解读暂不可用：{exc}"

    latest_summary = extract_crypto_latest_summary(full_df)
    if holding_info:
        lp = (tk["close"] if tk and tk.get("close") is not None else latest_summary.get("close"))
        if lp is not None:
            holding_info["latest_price"] = lp
            qty = float(holding_info.get("quantity") or 0.0)
            cost_v = float(holding_info.get("cost_value") or 0.0)
            if qty > 0:
                mv = round(qty * float(lp), 2)
                pnl = round(mv - cost_v, 2)
                holding_info["market_value"] = mv
                holding_info["pnl_amount"] = pnl
                holding_info["pnl_pct"] = round(pnl / cost_v * 100.0, 2) if cost_v > 0 else None
            if holding_info.get("target_price") and float(lp) > 0:
                holding_info["upside_to_target_pct"] = round(
                    (float(holding_info["target_price"]) / float(lp) - 1.0) * 100.0, 2
                )

    return {
        "has_kline": True,
        "crypto": {
            "symbol": sym,
            "base_asset": sym.split("/")[0] if "/" in sym else sym,
            "timeframe": tf,
            "timeframe_label": cfg["label"],
            "price_digits": price_digits,
            "ticker": tk,
            "holding": holding_info,
            "fear_greed": get_latest_fear_greed(),
        },
        "qc": {
            **comp.qc,
            "indicator_count": comp.indicator_count,
            "view_first_bar": str(df["date_str"].iloc[0]),
            "view_last_bar": str(df["date_str"].iloc[-1]),
            "view_bars": int(len(df)),
            "requested_days": span_days,
        },
        "latest_summary": latest_summary,
        "latest_readings": _build_crypto_readings_table(df),
        "interpretations": interpretations,
        "recent_events": _collect_recent_events(df, lookback=min(80, len(df))),
        "trades": align_orders_to_kline_bars(
            df,
            raw_orders,
            bar_mode="crypto_bucket",
            bar_duration=cfg["pandas_delta"],
            price_digits=price_digits,
        ),
        "series": {
            "dates": df["date_str"].tolist(),
            "open": _series_to_list(df["open"], price_digits),
            "high": _series_to_list(df["high"], price_digits),
            "low": _series_to_list(df["low"], price_digits),
            "close": _series_to_list(df["close"], price_digits),
            "change_pct": _series_to_list(df["change_pct"], 2),
            "volume": _series_to_list(df["volume"], 2),
            "vol_ma20": _series_to_list(df["vol_ma20"], 2),
            "suspension": [0] * len(df),
            # Direction & Crypto MAs
            "ema9": _series_to_list(df["ema9"], price_digits),
            "ema21": _series_to_list(df["ema21"], price_digits),
            "sma20": _series_to_list(df["sma20"], price_digits),
            "sma50": _series_to_list(df["sma50"], price_digits),
            "sma200": _series_to_list(df["sma200"], price_digits),
            "sma250": _series_to_list(df["sma250"], price_digits),
            "close_vs_sma200_pct": _series_to_list(df["close_vs_sma200_pct"], 2),
            "sma200_slope20_pct": _series_to_list(df["sma200_slope20"] * 100.0, 3),
            "drawdown100_pct": _series_to_list(df["drawdown100_pct"], 2),
            "dif": _series_to_list(df["dif"], 4),
            "dea": _series_to_list(df["dea"], 4),
            "macd_hist": _series_to_list(df["macd_hist"], 4),
            "donchian_upper20": _series_to_list(df["donchian_upper20"], price_digits),
            "donchian_middle20": _series_to_list(df["donchian_middle20"], price_digits),
            "donchian_lower20": _series_to_list(df["donchian_lower20"], price_digits),
            "donchian_pos_pct": _series_to_list(df["donchian_pos_pct"], 1),
            # Crypto Derivatives & Sentiment
            "funding_bp": _series_to_list(df["funding_bp"], 3),
            "funding_bp_ma": _series_to_list(df["funding_bp_ma"], 3),
            "funding_ann_pct": _series_to_list(df["funding_ann_pct"], 2),
            "oi_usd": _series_to_list(df["oi_usd"], 0),
            "oi_usd_ma20": _series_to_list(df["oi_usd_ma20"], 0),
            "oi_change_pct": _series_to_list(df["oi_change_pct"], 2),
            "liq_long_usd": _series_to_list(df["liq_long_usd"], 0),
            "liq_short_usd": _series_to_list(df["liq_short_usd"], 0),
            "liq_imbalance": _series_to_list(df["liq_imbalance"], 4),
            "top_pos_ratio": _series_to_list(df["top_pos_ratio"], 3),
            "top_acc_ratio": _series_to_list(df["top_acc_ratio"], 3),
            "global_acc_ratio": _series_to_list(df["global_acc_ratio"], 3),
            "taker_vol_ratio": _series_to_list(df["taker_vol_ratio"], 3),
            "fear_greed": _series_to_list(df["fear_greed"], 0),
            # Momentum
            "rsi14": _series_to_list(df["rsi14"], 2),
            "kdj_k": _series_to_list(df["kdj_k"], 2),
            "kdj_d": _series_to_list(df["kdj_d"], 2),
            "kdj_j": _series_to_list(df["kdj_j"], 2),
            "roc20": _series_to_list(df["roc20"], 2),
            "cci20": _series_to_list(df["cci20"], 2),
            # Volatility
            "bb_upper": _series_to_list(df["bb_upper"], price_digits),
            "bb_middle": _series_to_list(df["bb_middle"], price_digits),
            "bb_lower": _series_to_list(df["bb_lower"], price_digits),
            "bb_pct_b": _series_to_list(df["bb_pct_b"], 4),
            "bb_width_pct": _series_to_list(df["bb_width"] * 100.0, 3),
            "bb_width_rank126": _series_to_list(df["bb_width_rank126"], 4),
            "atr14": _series_to_list(df["atr14"], price_digits),
            "natr14": _series_to_list(df["natr14"], 3),
            # Volume
            "obv": _series_to_list(df["obv"], 0),
            "mfi14": _series_to_list(df["mfi14"], 2),
            "volume_ratio20": _series_to_list(df["volume_ratio20"], 3),
            # Regime
            "adx14": _series_to_list(df["adx14"], 2),
            "plus_di": _series_to_list(df["plus_di"], 2),
            "minus_di": _series_to_list(df["minus_di"], 2),
            "chop14": _series_to_list(df["chop14"], 2),
            "er10": _series_to_list(df["er10"], 4),
            "vhf20": _series_to_list(df["vhf20"], 4),
            "reg_slope20_bp": _series_to_list(df["reg_slope20_bp"], 2),
            "reg_slope20_ann_pct": _series_to_list(df["reg_slope20_ann_pct"], 2),
            "reg_r2_20": _series_to_list(df["reg_r2_20"], 4),
            # Discrete states
            "long_direction": [str(x) if pd.notna(x) else "warmup" for x in df["long_direction"]],
            "macd_direction": [str(x) if pd.notna(x) else "warmup" for x in df["macd_direction"]],
            "donchian_direction": [str(x) if pd.notna(x) else "warmup" for x in df["donchian_direction"]],
            "momentum_range": [str(x) if pd.notna(x) else "warmup" for x in df["momentum_range"]],
            "volatility_regime": [str(x) if pd.notna(x) else "warmup" for x in df["volatility_regime"]],
            "volume_direction": [str(x) if pd.notna(x) else "warmup" for x in df["volume_direction"]],
        },
        "runs": {
            "long_direction": _serialize_runs(df["long_direction"]),
            "macd_direction": _serialize_runs(df["macd_direction"]),
            "donchian_direction": _serialize_runs(df["donchian_direction"]),
            "momentum_range": _serialize_runs(df["momentum_range"]),
            "volatility_regime": _serialize_runs(df["volatility_regime"]),
            "volume_direction": _serialize_runs(df["volume_direction"]),
        },
        "markers": {
            "long_signal": _extract_signal_points(df, "long_signal", "close"),
            "macd_signal": _extract_signal_points(df, "macd_signal", "dif"),
            "donchian_signal": _extract_signal_points(df, "donchian_signal", "close"),
            "volume_signal": _extract_signal_points(df, "volume_signal", "close"),
            "rsi_div": _extract_divergence_points(df, "rsi", "rsi14"),
            "kdj_div": _extract_divergence_points(df, "kdj", "kdj_k"),
            "roc_div": _extract_divergence_points(df, "roc", "roc20"),
            "cci_div": _extract_divergence_points(df, "cci", "cci20"),
            "obv_div": _extract_divergence_points(df, "obv", "obv"),
            "mfi_div": _extract_divergence_points(df, "mfi", "mfi14"),
            "volatility_events": _extract_volatility_markers(df),
        },
    }


def get_portal_overview_payload() -> dict[str, Any]:
    """Fast cross-market summary for the home portal navigation page (`/`)."""
    sql = """
    SELECT
        p.market_id,
        trim(p.security_code) AS code,
        trim(p.security_name) AS name,
        p.quantity,
        p.cost_price,
        p.current_price,
        p.status
    FROM public.positions p
    WHERE p.market_id IN (1, 4)
    ORDER BY p.market_id, p.quantity * COALESCE(p.current_price, 0) DESC
    """
    with get_engine().connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(text(sql)).fetchall()]

    def _summarize_market(m_id: int) -> dict[str, Any]:
        m_rows = [r for r in rows if r["market_id"] == m_id]
        open_rows = [r for r in m_rows if str(r["status"] or "").upper() != "CLOSED" and float(r["quantity"] or 0) > 0]
        by_code: dict[str, dict[str, Any]] = {}
        for r in open_rows:
            c = r["code"]
            qty = float(r["quantity"] or 0)
            cp = float(r["cost_price"] or 0)
            lp = float(r["current_price"] or 0)
            entry = by_code.setdefault(c, {"code": c, "name": r["name"] or c, "mv": 0.0, "cost": 0.0})
            entry["mv"] += qty * lp
            entry["cost"] += qty * cp

        holdings_list = sorted(by_code.values(), key=lambda x: -x["mv"])
        tot_mv = sum(x["mv"] for x in holdings_list)
        tot_cost = sum(x["cost"] for x in holdings_list)
        tot_pnl = tot_mv - tot_cost
        return {
            "open_count": len(holdings_list),
            "closed_count": len({r["code"] for r in m_rows}) - len(holdings_list),
            "total_market_value": round(tot_mv, 2),
            "total_pnl": round(tot_pnl, 2),
            "total_pnl_pct": round(tot_pnl / tot_cost * 100.0, 2) if tot_cost > 0 else None,
            "top_holdings": [
                {"code": x["code"], "name": x["name"], "market_value": round(x["mv"], 2)}
                for x in holdings_list[:8]
            ],
        }

    return {
        "cnstock": _summarize_market(1),
        "crypto": _summarize_market(4),
        "fear_greed": get_latest_fear_greed(),
    }
