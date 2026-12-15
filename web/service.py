"""Data loading, A-share portfolio aggregation, and full indicator calculation service.

Reuses ``indicator_research`` modules directly with zero lookahead and full-history
indicator warmup before slicing display windows.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from indicator_research.direction import (
    add_direction_states,
    add_donchian_states,
    add_momentum_range_states,
    add_volume_direction_states,
    direction_runs,
)
from indicator_research.divergence import (
    add_momentum_divergences,
    add_volume_divergences,
)
from indicator_research.interpretation import (
    describe_direction,
    describe_donchian,
    describe_momentum,
    describe_regime,
    describe_volatility,
    describe_volume_confirmation,
)
from indicator_research.regime import add_regime_indicators
from indicator_research.volatility import add_volatility_regimes
from utils.db import get_contract_engine, get_engine, read_cnstock_kline_day

CACHE_TTL_SECONDS = 300.0


@dataclass
class CachedStockComputation:
    created_at: float
    full_df: pd.DataFrame
    qc: dict[str, Any]
    indicator_count: int


_STOCK_CACHE: dict[str, CachedStockComputation] = {}
_META_CACHE: dict[str, tuple[float, Any]] = {}


def clear_caches() -> None:
    """Clear all in-memory stock indicator and metadata caches."""
    _STOCK_CACHE.clear()
    _META_CACHE.clear()


def _clean_num(val: Any, digits: int | None = None) -> float | None:
    if val is None or val is pd.NA:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _series_to_list(series: pd.Series, digits: int = 4) -> list[float | None]:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out: list[float | None] = []
    for v in arr:
        if math.isfinite(v):
            out.append(round(float(v), digits))
        else:
            out.append(None)
    return out


def prepare_clean_kline_frame(raw: pd.DataFrame, stock_code: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean ``cnstock_kline_day`` DataFrame following notebook QC rules without crashing."""
    if raw is None or raw.empty:
        return pd.DataFrame(), {
            "stock_code": stock_code,
            "has_kline": False,
            "reason": "cnstock_kline_day 中暂无该标的日线数据（如场内 ETF 或未入库证券）",
        }

    frame = raw.rename(
        columns={
            "open_price": "open",
            "high_price": "high",
            "low_price": "low",
            "close_price": "close",
        }
    ).copy()

    for col in ("open", "high", "low", "close", "volume", "amount", "pre_close"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "suspension" in frame.columns:
        frame["suspension"] = pd.to_numeric(frame["suspension"], errors="coerce").fillna(0).astype(int)
    else:
        frame["suspension"] = 0

    ts = pd.to_datetime(frame["trade_time"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    frame["date"] = ts.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    frame = frame.sort_values(["date", "trade_time"])

    duplicate_dates = int(frame["date"].duplicated().sum())
    if duplicate_dates:
        frame = frame.drop_duplicates(subset=["date"], keep="last")
    frame = frame.set_index("date").sort_index()

    ohlcv = ["open", "high", "low", "close", "volume"]
    missing_ohlcv = int(frame[ohlcv].isna().sum().sum())
    if missing_ohlcv:
        frame = frame.dropna(subset=ohlcv).copy()

    if frame.empty:
        return pd.DataFrame(), {
            "stock_code": stock_code,
            "has_kline": False,
            "reason": "清洗缺失值后无有效日线记录",
        }

    invalid_mask = (
        (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
        | (frame["volume"] < 0)
    )
    invalid_ohlcv_count = int(invalid_mask.sum())
    if invalid_ohlcv_count:
        frame["high"] = frame[["open", "high", "low", "close"]].max(axis=1)
        frame["low"] = frame[["open", "high", "low", "close"]].min(axis=1)
        frame["volume"] = frame["volume"].clip(lower=0)

    raw_first_date = str(frame.index.min().date())
    nonpositive_price = (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
    nonpositive_count = int(nonpositive_price.sum())
    excluded_rows = 0
    cutoff_date: str | None = None
    cutoff_note: str | None = None
    if nonpositive_count:
        cutoff_position = int(np.flatnonzero(nonpositive_price.to_numpy())[-1])
        cutoff_date = str(frame.index[cutoff_position].date())
        excluded_rows = cutoff_position + 1
        frame = frame.iloc[cutoff_position + 1 :].copy()
        if not frame.empty:
            cutoff_note = (
                f"前复权历史含 {nonpositive_count} 行非正价格；为避免对数与比例指标失真，"
                f"截去 {cutoff_date} 及之前的 {excluded_rows} 行，指标从 {frame.index.min().date()} 开始。"
            )

    if frame.empty or len(frame) < 5:
        return pd.DataFrame(), {
            "stock_code": stock_code,
            "has_kline": False,
            "reason": f"正价格有效历史仅 {len(frame)} 行，不足以计算技术指标",
        }

    qc = {
        "stock_code": stock_code,
        "has_kline": True,
        "raw_first_date": raw_first_date,
        "analysis_first_date": str(frame.index.min().date()),
        "last_trade_date": str(frame.index.max().date()),
        "trading_days": int(len(frame)),
        "nonpositive_rows": nonpositive_count,
        "excluded_rows": excluded_rows,
        "cutoff_date": cutoff_date,
        "cutoff_note": cutoff_note,
        "suspension_days": int(frame["suspension"].sum()),
        "duplicate_dates": duplicate_dates,
        "missing_ohlcv": missing_ohlcv,
        "invalid_ohlcv": invalid_ohlcv_count,
        "warmup_ready": bool(len(frame) >= 250),
    }
    return frame, qc


def compute_full_indicators_from_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Run the complete causal indicator pipeline from ``cnstock_002594_regime.ipynb``."""
    base_col_count = len(frame.columns)
    full_df = add_regime_indicators(frame)
    indicator_count = len(full_df.columns) - base_col_count
    full_df = add_direction_states(full_df)
    full_df = add_donchian_states(full_df)
    full_df = add_momentum_range_states(full_df)
    if len(full_df) >= 10:
        full_df = add_momentum_divergences(full_df)
        full_df = add_volume_divergences(full_df)
    else:
        for prefix in ("rsi", "kdj", "roc", "cci", "obv", "mfi"):
            full_df[f"{prefix}_bullish_divergence"] = False
            full_df[f"{prefix}_bearish_divergence"] = False
    full_df = add_volume_direction_states(full_df)
    full_df = add_volatility_regimes(full_df)

    full_df["change_pct"] = full_df["close"].pct_change() * 100.0
    full_df["close_vs_sma200_pct"] = (full_df["close"] / full_df["sma200"] - 1.0) * 100.0
    don_width = (full_df["donchian_upper20"] - full_df["donchian_lower20"]).replace(0.0, np.nan)
    full_df["donchian_pos_pct"] = (full_df["close"] - full_df["donchian_lower20"]) / don_width * 100.0
    full_df["reg_slope20_bp"] = full_df["reg_slope20"] * 10_000.0
    full_df["reg_slope20_ann_pct"] = np.expm1(full_df["reg_slope20"] * 252.0) * 100.0
    full_df["vol_ma20"] = full_df["volume"].rolling(20).mean()
    return full_df, indicator_count


def warm_stock_cache_batch(codes: list[str], force_refresh: bool = False) -> None:
    """Batch-load ``cnstock_kline_day`` in a single SQL round-trip for all uncached stock codes."""
    now = time.monotonic()
    needed = []
    for raw_code in codes:
        c = str(raw_code).strip()
        if not c:
            continue
        if not force_refresh and c in _STOCK_CACHE and (now - _STOCK_CACHE[c].created_at < CACHE_TTL_SECONDS):
            continue
        needed.append(c)

    unique_needed = sorted(set(needed))
    if not unique_needed:
        return

    query = """
    SELECT stock_code, trade_time, open_price, high_price, low_price, close_price,
           volume, amount, pre_close, suspension
    FROM public.cnstock_kline_day
    WHERE stock_code = ANY(:codes)
    ORDER BY stock_code ASC, trade_time ASC
    """
    with get_contract_engine().connect() as conn:
        batch_df = pd.read_sql(
            text(query),
            conn,
            params={"codes": unique_needed},
            parse_dates=["trade_time"],
        )

    if batch_df.empty:
        return

    batch_df["stock_code"] = batch_df["stock_code"].astype(str).str.strip()
    fetched_at = time.monotonic()
    for code, sub_df in batch_df.groupby("stock_code", sort=False):
        raw = sub_df.drop(columns=["stock_code"]).reset_index(drop=True)
        frame, qc = prepare_clean_kline_frame(raw, code)
        if not qc.get("has_kline") or frame.empty:
            continue
        full_df, indicator_count = compute_full_indicators_from_frame(frame)
        _STOCK_CACHE[code] = CachedStockComputation(
            created_at=fetched_at,
            full_df=full_df,
            qc=qc,
            indicator_count=indicator_count,
        )


def get_stock_computation(
    stock_code: str,
    force_refresh: bool = False,
    allow_db_fetch: bool = True,
) -> CachedStockComputation | None:
    """Load and compute full indicators for ``stock_code`` with TTL cache."""
    code = stock_code.strip()
    now = time.monotonic()
    if not force_refresh and code in _STOCK_CACHE:
        cached = _STOCK_CACHE[code]
        if now - cached.created_at < CACHE_TTL_SECONDS:
            return cached

    if not allow_db_fetch:
        return None

    raw = read_cnstock_kline_day(code)
    frame, qc = prepare_clean_kline_frame(raw, code)
    if not qc.get("has_kline") or frame.empty:
        return None

    full_df, indicator_count = compute_full_indicators_from_frame(frame)
    result = CachedStockComputation(
        created_at=now,
        full_df=full_df,
        qc=qc,
        indicator_count=indicator_count,
    )
    _STOCK_CACHE[code] = result
    return result


def _load_security_metadata(codes: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Fetch exchange, official name, Shenwan industry, and latest daily snapshot valuation."""
    cache_key = "all_meta" if not codes else f"meta:{','.join(sorted(set(codes)))}"
    now = time.monotonic()
    if cache_key in _META_CACHE and now - _META_CACHE[cache_key][0] < CACHE_TTL_SECONDS:
        return _META_CACHE[cache_key][1]

    meta: dict[str, dict[str, Any]] = {}
    if codes is not None and not codes:
        return meta

    eng = get_contract_engine()
    with eng.connect() as conn:
        # 1. Security list
        if codes:
            sec_rows = conn.execute(
                text(
                    "SELECT stock_code, exchange_code, stock_name, is_active "
                    "FROM public.cnstock_security_list WHERE stock_code = ANY(:codes)"
                ),
                {"codes": list(codes)},
            ).fetchall()
        else:
            sec_rows = conn.execute(
                text(
                    "SELECT stock_code, exchange_code, stock_name, is_active "
                    "FROM public.cnstock_security_list"
                )
            ).fetchall()
        for r in sec_rows:
            code = str(r[0]).strip()
            meta[code] = {
                "stock_code": code,
                "exchange_code": r[1],
                "stock_name": r[2],
                "is_active": bool(r[3]),
                "industry_name": None,
                "snapshot": None,
            }

        if codes:
            # 2. Shenwan industry (latest snapshot_date per stock)
            ind_rows = conn.execute(
                text(
                    """
                    SELECT DISTINCT ON (c.stock_code)
                        c.stock_code, i.index_name, i.level
                    FROM public.cnstock_sw_index_constituent c
                    JOIN public.cnstock_sw_industry i ON c.index_code = i.index_code
                    WHERE c.stock_code = ANY(:codes)
                    ORDER BY c.stock_code, c.snapshot_date DESC, i.level DESC
                    """
                ),
                {"codes": list(codes)},
            ).fetchall()
            for r in ind_rows:
                code = str(r[0]).strip()
                meta.setdefault(
                    code,
                    {
                        "stock_code": code,
                        "exchange_code": None,
                        "stock_name": None,
                        "is_active": True,
                        "industry_name": None,
                        "snapshot": None,
                    },
                )["industry_name"] = r[1]

            # 3. Latest valuation snapshot
            snap_rows = conn.execute(
                text(
                    """
                    SELECT DISTINCT ON (stock_code)
                        stock_code, trade_date, current_price, change_pct,
                        turnover_rate, volume_ratio, change_pct_60d, change_pct_ytd,
                        pe_ratio, pb_ratio, total_market_cap, float_market_cap
                    FROM public.cnstock_daily_snapshot
                    WHERE stock_code = ANY(:codes)
                    ORDER BY stock_code, trade_date DESC
                    """
                ),
                {"codes": list(codes)},
            ).fetchall()
            for r in snap_rows:
                m = r._mapping
                code = str(m["stock_code"]).strip()
                meta.setdefault(
                    code,
                    {
                        "stock_code": code,
                        "exchange_code": None,
                        "stock_name": None,
                        "is_active": True,
                        "industry_name": None,
                        "snapshot": None,
                    },
                )["snapshot"] = {
                    "trade_date": str(m["trade_date"]) if m["trade_date"] else None,
                    "current_price": _clean_num(m["current_price"], 3),
                    "change_pct": _clean_num(m["change_pct"], 2),
                    "turnover_rate": _clean_num(m["turnover_rate"], 2),
                    "volume_ratio": _clean_num(m["volume_ratio"], 2),
                    "change_pct_60d": _clean_num(m["change_pct_60d"], 2),
                    "change_pct_ytd": _clean_num(m["change_pct_ytd"], 2),
                    "pe_ratio": _clean_num(m["pe_ratio"], 2),
                    "pb_ratio": _clean_num(m["pb_ratio"], 2),
                    "total_market_cap": _clean_num(m["total_market_cap"], 0),
                    "float_market_cap": _clean_num(m["float_market_cap"], 0),
                }

    _META_CACHE[cache_key] = (now, meta)
    return meta


def extract_latest_summary(full_df: pd.DataFrame) -> dict[str, Any]:
    """Extract compact latest-bar indicator summary for the top all-holdings matrix."""
    latest = full_df.iloc[-1]
    prev = full_df.iloc[-2] if len(full_df) >= 2 else latest
    latest_date = str(pd.to_datetime(full_df.index[-1]).date())

    don_breakout = "inside"
    if len(full_df) >= 2 and pd.notna(prev["donchian_upper20"]) and pd.notna(prev["donchian_lower20"]):
        if latest["close"] > prev["donchian_upper20"]:
            don_breakout = "break_up"
        elif latest["close"] < prev["donchian_lower20"]:
            don_breakout = "break_down"

    # Count divergences confirmed within the last 20 trading sessions
    tail20 = full_df.tail(20)
    mom_bull_divs: list[str] = []
    mom_bear_divs: list[str] = []
    for prefix, label in (("rsi", "RSI"), ("kdj", "KDJ"), ("roc", "ROC"), ("cci", "CCI")):
        if int(tail20[f"{prefix}_bullish_divergence"].sum()) > 0:
            mom_bull_divs.append(label)
        if int(tail20[f"{prefix}_bearish_divergence"].sum()) > 0:
            mom_bear_divs.append(label)

    vol_bull_divs: list[str] = []
    vol_bear_divs: list[str] = []
    for prefix, label in (("obv", "OBV"), ("mfi", "MFI")):
        if int(tail20[f"{prefix}_bullish_divergence"].sum()) > 0:
            vol_bull_divs.append(label)
        if int(tail20[f"{prefix}_bearish_divergence"].sum()) > 0:
            vol_bear_divs.append(label)

    def _str_state(val: Any, default: str = "warmup") -> str:
        if val is None or val is pd.NA or (isinstance(val, float) and math.isnan(val)):
            return default
        return str(val)

    return {
        "trade_date": latest_date,
        "open": _clean_num(latest["open"], 3),
        "high": _clean_num(latest["high"], 3),
        "low": _clean_num(latest["low"], 3),
        "close": _clean_num(latest["close"], 3),
        "change_pct": _clean_num(latest["change_pct"], 2),
        "volume": _clean_num(latest["volume"], 0),
        "suspension": int(latest.get("suspension", 0) or 0),
        # Layer 1: Direction
        "long_direction": _str_state(latest.get("long_direction")),
        "sma20": _clean_num(latest.get("sma20"), 3),
        "sma50": _clean_num(latest.get("sma50"), 3),
        "sma200": _clean_num(latest.get("sma200"), 3),
        "sma250": _clean_num(latest.get("sma250"), 3),
        "close_vs_sma200_pct": _clean_num(latest.get("close_vs_sma200_pct"), 2),
        "sma200_slope20_pct": _clean_num(
            latest.get("sma200_slope20") * 100.0 if pd.notna(latest.get("sma200_slope20")) else None,
            2,
        ),
        "macd_direction": _str_state(latest.get("macd_direction")),
        "dif": _clean_num(latest.get("dif"), 3),
        "dea": _clean_num(latest.get("dea"), 3),
        "macd_hist": _clean_num(latest.get("macd_hist"), 3),
        "donchian_direction": _str_state(latest.get("donchian_direction")),
        "donchian_breakout": don_breakout,
        "donchian_pos_pct": _clean_num(latest.get("donchian_pos_pct"), 1),
        "donchian_upper20": _clean_num(latest.get("donchian_upper20"), 3),
        "donchian_lower20": _clean_num(latest.get("donchian_lower20"), 3),
        # Layer 2: Momentum
        "momentum_range": _str_state(latest.get("momentum_range")),
        "rsi14": _clean_num(latest.get("rsi14"), 2),
        "kdj_k": _clean_num(latest.get("kdj_k"), 2),
        "kdj_d": _clean_num(latest.get("kdj_d"), 2),
        "kdj_j": _clean_num(latest.get("kdj_j"), 2),
        "roc20": _clean_num(latest.get("roc20"), 2),
        "cci20": _clean_num(latest.get("cci20"), 1),
        "mom_bull_divs_20d": mom_bull_divs,
        "mom_bear_divs_20d": mom_bear_divs,
        # Layer 3: Volatility
        "volatility_regime": _str_state(latest.get("volatility_regime")),
        "bb_pct_b": _clean_num(latest.get("bb_pct_b"), 3),
        "bb_width_pct": _clean_num(
            latest.get("bb_width") * 100.0 if pd.notna(latest.get("bb_width")) else None,
            2,
        ),
        "bb_width_rank126_pct": _clean_num(
            latest.get("bb_width_rank126") * 100.0 if pd.notna(latest.get("bb_width_rank126")) else None,
            1,
        ),
        "is_squeeze": bool(
            pd.notna(latest.get("bb_width_rank126")) and float(latest["bb_width_rank126"]) <= 0.10
        ),
        "natr14": _clean_num(latest.get("natr14"), 2),
        "atr14": _clean_num(latest.get("atr14"), 3),
        # Layer 4: Volume confirmation
        "volume_direction": _str_state(latest.get("volume_direction")),
        "obv": _clean_num(latest.get("obv"), 0),
        "mfi14": _clean_num(latest.get("mfi14"), 2),
        "volume_ratio20": _clean_num(latest.get("volume_ratio20"), 2),
        "vol_bull_divs_20d": vol_bull_divs,
        "vol_bear_divs_20d": vol_bear_divs,
        # Layer 5: Regime / State
        "adx14": _clean_num(latest.get("adx14"), 2),
        "plus_di": _clean_num(latest.get("plus_di"), 2),
        "minus_di": _clean_num(latest.get("minus_di"), 2),
        "chop14": _clean_num(latest.get("chop14"), 2),
        "er10": _clean_num(latest.get("er10"), 3),
        "vhf20": _clean_num(latest.get("vhf20"), 3),
        "reg_slope20_bp": _clean_num(latest.get("reg_slope20_bp"), 1),
        "reg_slope20_ann_pct": _clean_num(latest.get("reg_slope20_ann_pct"), 2),
        "reg_r2_20": _clean_num(latest.get("reg_r2_20"), 3),
    }


def _fetch_raw_ashare_positions() -> list[dict[str, Any]]:
    """Query all A-share rows from ``public.positions`` joined with account and broker metadata."""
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
        b.short_name AS broker_short_name,
        p.reason,
        p.target_price,
        p.strategy,
        p.status,
        p.last_close_time,
        p.created_at,
        p.updated_at
    FROM public.positions p
    LEFT JOIN public.markets m ON p.market_id = m.id
    LEFT JOIN public.accounts a ON p.account_id = a.id
    LEFT JOIN public.brokers b ON p.broker_id = b.id
    WHERE p.market_id = 1 OR m.code = 'SH'
    ORDER BY p.status DESC, trim(p.security_code) ASC, p.quantity DESC, p.id ASC
    """
    with get_engine().connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text(query)).fetchall()]


def aggregate_holdings(
    raw_rows: list[dict[str, Any]],
    scope: str = "OPEN",
    include_indicators: bool = True,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Aggregate A-share positions by ``security_code`` and attach latest indicator summaries.

    Args:
        raw_rows: rows returned by ``_fetch_raw_ashare_positions()``
        scope: ``"OPEN"`` (default), ``"CLOSED"``, or ``"ALL"``
        include_indicators: compute & attach latest indicator summaries
    """
    scope_norm = (scope or "OPEN").upper()
    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        qty = float(row.get("quantity") or 0.0)
        is_open = str(row.get("status") or "").upper() != "CLOSED" and qty > 0
        row_copy = dict(row)
        row_copy["_is_open"] = is_open
        if scope_norm == "OPEN" and is_open:
            filtered.append(row_copy)
        elif scope_norm == "CLOSED" and not is_open:
            filtered.append(row_copy)
        elif scope_norm == "ALL":
            filtered.append(row_copy)

    codes = sorted({str(r["security_code"]).strip() for r in filtered})
    meta_map = _load_security_metadata(codes) if codes else {}
    if include_indicators and codes:
        warm_stock_cache_batch(codes, force_refresh=force_refresh)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in filtered:
        code = str(row["security_code"]).strip()
        grouped.setdefault(code, []).append(row)

    items: list[dict[str, Any]] = []
    portfolio_market_value = 0.0
    portfolio_cost_value = 0.0
    portfolio_pnl = 0.0
    open_security_count = 0
    kline_ready_count = 0

    for code, acc_rows in grouped.items():
        open_rows = [r for r in acc_rows if r["_is_open"]]
        active_rows = open_rows if open_rows else acc_rows
        is_open_security = len(open_rows) > 0

        total_qty = sum(float(r.get("quantity") or 0.0) for r in open_rows)
        total_cost_value = sum(
            float(r.get("quantity") or 0.0) * float(r.get("cost_price") or 0.0)
            for r in open_rows
        )
        if total_qty > 0:
            avg_cost_price = total_cost_value / total_qty
        else:
            costs = [float(r["cost_price"]) for r in active_rows if r.get("cost_price") is not None]
            avg_cost_price = float(np.mean(costs)) if costs else None

        comp = (
            get_stock_computation(code, force_refresh=False, allow_db_fetch=False)
            if include_indicators
            else None
        )
        has_kline = comp is not None
        indicators = extract_latest_summary(comp.full_df) if comp is not None else None

        db_cur_prices = [
            float(r["current_price"]) for r in active_rows if r.get("current_price") is not None
        ]
        fallback_price = db_cur_prices[0] if db_cur_prices else None
        latest_price = (
            indicators["close"]
            if (indicators and indicators.get("close") is not None)
            else fallback_price
        )

        market_value = (total_qty * latest_price) if (total_qty > 0 and latest_price is not None) else 0.0
        pnl_amount = (market_value - total_cost_value) if total_qty > 0 and latest_price is not None else None
        pnl_pct = (
            (pnl_amount / total_cost_value * 100.0)
            if (pnl_amount is not None and total_cost_value > 0)
            else None
        )

        # Target price: quantity-weighted across open rows with target_price, else max target
        target_candidates = [
            (float(r.get("quantity") or 0.0), float(r["target_price"]))
            for r in active_rows
            if r.get("target_price") is not None and float(r["target_price"]) > 0
        ]
        target_price: float | None = None
        if target_candidates:
            t_qty = sum(q for q, _ in target_candidates)
            if t_qty > 0:
                target_price = sum(q * t for q, t in target_candidates) / t_qty
            else:
                target_price = max(t for _, t in target_candidates)

        upside_to_target_pct = (
            (target_price / latest_price - 1.0) * 100.0
            if (target_price and latest_price and latest_price > 0)
            else None
        )

        strategies = []
        reasons = []
        accounts_detail = []
        for r in acc_rows:
            strat = (r.get("strategy") or "").strip()
            if strat and strat not in strategies:
                strategies.append(strat)
            rsn = (r.get("reason") or "").strip()
            if rsn and rsn not in reasons:
                reasons.append(rsn)
            accounts_detail.append(
                {
                    "position_id": r["id"],
                    "account_name": r.get("account_name") or "默认账户",
                    "account_no": r.get("account_no"),
                    "broker_name": r.get("broker_name"),
                    "status": "OPEN" if r["_is_open"] else "CLOSED",
                    "quantity": _clean_num(r.get("quantity"), 2),
                    "cost_price": _clean_num(r.get("cost_price"), 4),
                    "current_price": _clean_num(r.get("current_price"), 4),
                    "target_price": _clean_num(r.get("target_price"), 3),
                    "strategy": strat or None,
                    "reason": rsn or None,
                    "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
                }
            )

        sec_meta = meta_map.get(code, {})
        sec_name = (
            (active_rows[0].get("security_name") or "").strip()
            or sec_meta.get("stock_name")
            or code
        )

        if is_open_security:
            open_security_count += 1
            portfolio_market_value += market_value
            portfolio_cost_value += total_cost_value
            if pnl_amount is not None:
                portfolio_pnl += pnl_amount
        if has_kline:
            kline_ready_count += 1

        items.append(
            {
                "security_code": code,
                "security_name": sec_name,
                "exchange_code": sec_meta.get("exchange_code")
                or ("SH" if code.startswith(("5", "6")) else "SZ"),
                "industry_name": sec_meta.get("industry_name"),
                "snapshot": sec_meta.get("snapshot"),
                "status": "OPEN" if is_open_security else "CLOSED",
                "has_kline": has_kline,
                "account_count": len(active_rows),
                "account_names": [a["account_name"] for a in accounts_detail if a["status"] == ("OPEN" if is_open_security else "CLOSED")],
                "accounts": accounts_detail,
                "quantity": _clean_num(total_qty, 2),
                "avg_cost_price": _clean_num(avg_cost_price, 4),
                "negative_cost": bool(avg_cost_price is not None and avg_cost_price <= 0),
                "latest_price": _clean_num(latest_price, 3),
                "market_value": _clean_num(market_value, 2),
                "cost_value": _clean_num(total_cost_value, 2),
                "pnl_amount": _clean_num(pnl_amount, 2),
                "pnl_pct": _clean_num(pnl_pct, 2),
                "target_price": _clean_num(target_price, 3),
                "upside_to_target_pct": _clean_num(upside_to_target_pct, 2),
                "strategy": " / ".join(strategies) if strategies else None,
                "reason": "；".join(reasons) if reasons else None,
                "indicators": indicators,
            }
        )

    # Compute portfolio weight % and sort OPEN holdings with kline & largest market value first
    for item in items:
        mv = item.get("market_value") or 0.0
        item["weight_pct"] = (
            round(mv / portfolio_market_value * 100.0, 2)
            if portfolio_market_value > 0 and mv > 0
            else 0.0
        )

    items.sort(
        key=lambda x: (
            0 if x["status"] == "OPEN" else 1,
            0 if x["has_kline"] else 1,
            -(x.get("market_value") or 0.0),
            x["security_code"],
        )
    )

    counts_by_scope = {
        "OPEN": len({str(r["security_code"]).strip() for r in raw_rows if str(r.get("status") or "").upper() != "CLOSED" and float(r.get("quantity") or 0.0) > 0}),
        "CLOSED": len({str(r["security_code"]).strip() for r in raw_rows if str(r.get("status") or "").upper() == "CLOSED" or float(r.get("quantity") or 0.0) <= 0}),
        "ALL": len({str(r["security_code"]).strip() for r in raw_rows}),
    }

    return {
        "scope": scope_norm,
        "counts": counts_by_scope,
        "summary": {
            "total_securities": len(items),
            "open_securities": open_security_count,
            "kline_ready_securities": kline_ready_count,
            "total_market_value": round(portfolio_market_value, 2),
            "total_cost_value": round(portfolio_cost_value, 2),
            "total_pnl_amount": round(portfolio_pnl, 2),
            "total_pnl_pct": round(portfolio_pnl / portfolio_cost_value * 100.0, 2)
            if portfolio_cost_value > 0
            else None,
        },
        "items": items,
    }


def get_holdings_payload(scope: str = "OPEN", force_refresh: bool = False) -> dict[str, Any]:
    """Public entrypoint for ``/api/holdings``."""
    raw_rows = _fetch_raw_ashare_positions()
    return aggregate_holdings(
        raw_rows, scope=scope, include_indicators=True, force_refresh=force_refresh
    )


def search_securities(query_text: str, limit: int = 20) -> list[dict[str, Any]]:
    """Search ``cnstock_security_list`` (plus positions) by code prefix or stock name."""
    q = (query_text or "").strip()
    if not q:
        return []

    eng = get_contract_engine()
    sql = """
    SELECT
        s.stock_code,
        s.stock_name,
        s.exchange_code,
        s.is_active,
        EXISTS (
            SELECT 1 FROM public.cnstock_kline_day k
            WHERE k.stock_code = s.stock_code
            LIMIT 1
        ) AS has_kline
    FROM public.cnstock_security_list s
    WHERE (s.stock_code ILIKE :prefix OR s.stock_name ILIKE :substr)
      AND s.stock_code !~ '^395'
    ORDER BY
        CASE WHEN s.stock_code = :exact THEN 0
             WHEN s.stock_code ILIKE :prefix THEN 1
             ELSE 2 END,
        s.is_active DESC,
        s.stock_code ASC
    LIMIT :limit
    """
    with eng.connect() as conn:
        rows = conn.execute(
            text(sql),
            {
                "exact": q,
                "prefix": f"{q}%",
                "substr": f"%{q}%",
                "limit": max(1, min(int(limit), 50)),
            },
        ).fetchall()

    return [
        {
            "stock_code": str(r[0]).strip(),
            "stock_name": str(r[1] or "").strip(),
            "exchange_code": r[2],
            "is_active": bool(r[3]),
            "has_kline": bool(r[4]),
        }
        for r in rows
    ]


def build_latest_readings_table(df: pd.DataFrame) -> list[dict[str, str]]:
    """Build the extended latest-readings table (all 16 notebook rows + key companions)."""
    latest = df.iloc[-1]

    def fmt(val: Any, spec: str, suffix: str = "") -> str:
        c = _clean_num(val)
        if c is None:
            return "NaN (warmup)"
        return f"{c:{spec}}{suffix}"

    close = _clean_num(latest["close"])
    sma200 = _clean_num(latest.get("sma200"))
    dist_sma200 = (close / sma200 - 1.0) if (close is not None and sma200) else None
    reg_ann = (
        float(np.expm1(float(latest["reg_slope20"]) * 252.0))
        if _clean_num(latest.get("reg_slope20")) is not None
        else None
    )

    rows = [
        ("基础", "收盘价 (前复权)", fmt(latest["close"], ".2f"), "前复权收盘价；当日涨跌 " + fmt(latest.get("change_pct"), "+.2f", "%")),
        ("方向层", "close / SMA200 − 1", fmt(dist_sma200, "+.2%") if dist_sma200 is not None else "NaN", "长期方向距离，不单独构成交易信号"),
        ("方向层", "SMA200 20日斜率", fmt(latest.get("sma200_slope20"), "+.2%"), "长均线自身方向（>0 上行，<0 下行）"),
        ("方向层", "SMA20 / 50 / 200 / 250", f"{fmt(latest.get('sma20'), '.2f')} / {fmt(latest.get('sma50'), '.2f')} / {fmt(latest.get('sma200'), '.2f')} / {fmt(latest.get('sma250'), '.2f')}", "短中长期均线族价格参照"),
        ("方向层", "DIF / DEA / 柱(2×)", f"{fmt(latest.get('dif'), '.3f')} / {fmt(latest.get('dea'), '.3f')} / {fmt(latest.get('macd_hist'), '+.3f')}", "MACD 动量与零轴位置"),
        ("方向层", "唐奇安20 (下/上轨 · 位置)", f"{fmt(latest.get('donchian_lower20'), '.2f')}—{fmt(latest.get('donchian_upper20'), '.2f')} ({fmt(latest.get('donchian_pos_pct'), '.1f', '%')})", "20日高低极值区间及收盘所处分位"),
        ("动量层", "RSI14", fmt(latest.get("rsi14"), ".2f"), "50 为中轴；70/30 是动量温度而非自动反转点"),
        ("动量层", "KDJ (K / D / J)", f"{fmt(latest.get('kdj_k'), '.1f')} / {fmt(latest.get('kdj_d'), '.1f')} / {fmt(latest.get('kdj_j'), '.1f')}", "20/80 高低位参考，强趋势可长期钝化"),
        ("动量层", "ROC20 / CCI20", f"{fmt(latest.get('roc20'), '+.2f', '%')} / {fmt(latest.get('cci20'), '+.1f')}", "20日变化率与 ±100 统计异常参考"),
        ("状态层", "ADX14", fmt(latest.get("adx14"), ".2f"), "趋势强度；20/25/40 为经典参考"),
        ("状态层", "+DI / −DI", f"{fmt(latest.get('plus_di'), '.2f')} / {fmt(latest.get('minus_di'), '.2f')}", "多空方向运动对照"),
        ("状态层", "CHOP14", fmt(latest.get("chop14"), ".2f"), ">61.8 偏震荡，<38.2 偏趋势经典参考"),
        ("状态层", "Kaufman ER10 / VHF20", f"{fmt(latest.get('er10'), '.3f')} / {fmt(latest.get('vhf20'), '.3f')}", "净位移或极值区间 / 路径长度，无方向"),
        ("状态层", "20日回归斜率 (日 / 年化)", f"{fmt(latest.get('reg_slope20_bp'), '+.1f', ' bp/d')} ({fmt(reg_ann, '+.2%') if reg_ann is not None else 'NaN'})", "20日 log close OLS 斜率及年化换算"),
        ("状态层", "20日回归 R²", fmt(latest.get("reg_r2_20"), ".3f"), "线性趋势拟合质量；0.2/0.5 为研究参考"),
        ("波动层", "布林 %B / BandWidth", f"{fmt(latest.get('bb_pct_b'), '.3f')} / {fmt(latest.get('bb_width'), '.2%')}", "20日 ±2σ 相对带内位置与相对带宽"),
        ("波动层", "BandWidth 126日分位", fmt(latest.get("bb_width_rank126"), ".1%"), "≤10% 是 Squeeze 压缩参考，不预判突破方向"),
        ("波动层", "NATR14 (ATR14)", f"{fmt(latest.get('natr14'), '.2f', '%')} ({fmt(latest.get('atr14'), '.2f')})", "ATR14 / close 相对价格波动幅度"),
        ("量价层", "MFI14", fmt(latest.get("mfi14"), ".2f"), "量价加权 RSI（20/80 参考，50 强弱轴）"),
        ("量价层", "20日量比 / OBV", f"{fmt(latest.get('volume_ratio20'), '.2f', 'x')} / {fmt(latest.get('obv'), ',.0f')}", "当日量/20日均量；OBV 只看形态与背离"),
    ]
    return [
        {"layer": layer, "metric": metric, "value": value, "note": note}
        for layer, metric, value, note in rows
    ]


def _serialize_runs(states: pd.Series) -> list[dict[str, Any]]:
    return [
        {"state": str(state), "start": int(start), "end": int(end)}
        for state, start, end in direction_runs(states)
        if str(state) != "warmup"
    ]


def _extract_signal_points(df: pd.DataFrame, signal_col: str, y_col: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"bull": [], "bear": []}
    if signal_col not in df.columns or y_col not in df.columns:
        return out
    vals = df[signal_col]
    ys = df[y_col]
    dates = df["date_str"]
    for idx in range(len(df)):
        st = vals.iloc[idx]
        if pd.notna(st) and str(st) in ("bull", "bear"):
            yv = _clean_num(ys.iloc[idx], 4)
            if yv is not None:
                out[str(st)].append({"i": idx, "y": yv, "date": dates.iloc[idx]})
    return out


def _extract_divergence_points(df: pd.DataFrame, prefix: str, y_col: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"bullish": [], "bearish": []}
    dates = df["date_str"]
    ys = df[y_col]
    for kind in ("bullish", "bearish"):
        col = f"{prefix}_{kind}_divergence"
        if col not in df.columns:
            continue
        mask = df[col].fillna(False).to_numpy(dtype=bool)
        for idx in np.flatnonzero(mask):
            yv = _clean_num(ys.iloc[int(idx)], 4)
            if yv is not None:
                out[kind].append({"i": int(idx), "y": yv, "date": dates.iloc[int(idx)]})
    return out


def _extract_volatility_markers(df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    dates = df["date_str"]
    ys = df["bb_width_rank126"]
    for state in ("trend", "range"):
        for event in ("start", "end"):
            key = f"{state}_{event}"
            col = f"volatility_{key}"
            pts: list[dict[str, Any]] = []
            if col in df.columns:
                mask = df[col].fillna(False).to_numpy(dtype=bool)
                for idx in np.flatnonzero(mask):
                    yv = _clean_num(ys.iloc[int(idx)], 4)
                    if yv is not None:
                        pts.append({"i": int(idx), "y": yv, "date": dates.iloc[int(idx)]})
            out[key] = pts
    return out


def _collect_recent_events(df: pd.DataFrame, lookback: int = 60) -> list[dict[str, Any]]:
    """Collect causal signals, divergences, and volatility events over the last ``lookback`` sessions."""
    sub = df.tail(lookback)
    offset = len(df) - len(sub)
    events: list[dict[str, Any]] = []

    for rel_i in range(len(sub)):
        row = sub.iloc[rel_i]
        abs_i = offset + rel_i
        d_str = str(row["date_str"])

        for col, label in (
            ("long_signal", "长均线"),
            ("macd_signal", "MACD"),
            ("donchian_signal", "唐奇安20"),
            ("volume_signal", "20日量价"),
        ):
            st = row.get(col)
            if pd.notna(st) and str(st) in ("bull", "bear"):
                st_str = str(st)
                events.append(
                    {
                        "index": abs_i,
                        "date": d_str,
                        "category": "direction",
                        "tone": "bull" if st_str == "bull" else "bear",
                        "title": f"{label}进入{'牛市参考' if st_str == 'bull' else '熊市参考'}",
                    }
                )

        for prefix, label in (
            ("rsi", "RSI14"),
            ("kdj", "KDJ"),
            ("roc", "ROC20"),
            ("cci", "CCI20"),
            ("obv", "OBV"),
            ("mfi", "MFI14"),
        ):
            if bool(row.get(f"{prefix}_bullish_divergence", False)):
                events.append(
                    {
                        "index": abs_i,
                        "date": d_str,
                        "category": "divergence",
                        "tone": "bull",
                        "title": f"{label} 确认底背离 (▲)",
                    }
                )
            if bool(row.get(f"{prefix}_bearish_divergence", False)):
                events.append(
                    {
                        "index": abs_i,
                        "date": d_str,
                        "category": "divergence",
                        "tone": "bear",
                        "title": f"{label} 确认顶背离 (▼)",
                    }
                )

        for state, s_label, tone in (("trend", "波动扩张", "warn"), ("range", "Squeeze压缩", "info")):
            if bool(row.get(f"volatility_{state}_start", False)):
                events.append(
                    {
                        "index": abs_i,
                        "date": d_str,
                        "category": "volatility",
                        "tone": tone,
                        "title": f"{s_label}参考起点 (●)",
                    }
                )
            if bool(row.get(f"volatility_{state}_end", False)):
                events.append(
                    {
                        "index": abs_i,
                        "date": d_str,
                        "category": "volatility",
                        "tone": "neutral",
                        "title": f"{s_label}状态失效终点 (✕)",
                    }
                )

    events.sort(key=lambda e: e["index"], reverse=True)
    return events[:40]


def _fetch_ashare_orders(stock_code: str, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Fetch real A-share BUY/SELL executions for ``stock_code`` from ``public.orders``."""
    code = stock_code.strip()
    if not code:
        return []
    cache_key = f"orders_cn:{code}"
    now = time.monotonic()
    if not force_refresh and cache_key in _META_CACHE and now - _META_CACHE[cache_key][0] < CACHE_TTL_SECONDS:
        return _META_CACHE[cache_key][1]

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
    LEFT JOIN public.accounts a ON a.id = o.account_id
    WHERE (a.market_id = 1 OR a.market_id IS NULL)
      AND trim(o.security_code) = :code
    ORDER BY o.trade_time ASC, o.id ASC
    """
    try:
        with get_engine().connect() as conn:
            rows = [dict(r._mapping) for r in conn.execute(text(sql), {"code": code}).fetchall()]
    except Exception:
        return []
    _META_CACHE[cache_key] = (now, rows)
    return rows


def align_orders_to_kline_bars(
    df: pd.DataFrame,
    raw_orders: list[dict[str, Any]],
    *,
    bar_mode: str = "ashare_day",
    bar_duration: pd.Timedelta | None = None,
    price_digits: int = 3,
) -> dict[str, Any]:
    """Align raw ``public.orders`` executions onto sliced K-line bar indices ``0..len(df)-1``."""
    pdig = max(int(price_digits), 4)
    total_buy = 0
    total_sell = 0
    total_buy_qty = 0.0
    total_sell_qty = 0.0
    total_buy_amt = 0.0
    total_sell_amt = 0.0
    total_fees = 0.0

    parsed_orders: list[dict[str, Any]] = []
    for r in raw_orders or []:
        price = _clean_num(r.get("price"), pdig)
        qty = _clean_num(r.get("quantity"), 5)
        if price is None or price <= 0 or qty is None or qty <= 0 or r.get("trade_time") is None:
            continue
        side_raw = str(r.get("side") or "BUY").strip().upper()
        side = "SELL" if side_raw == "SELL" else "BUY"
        fee = _clean_num(r.get("fee"), 2) or 0.0
        cap = _clean_num(r.get("capital_amount"), 2)
        notional = round(abs(cap), 2) if (cap is not None and abs(cap) > 0) else round(price * qty, 2)

        ts = pd.Timestamp(r["trade_time"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Shanghai")
        else:
            ts = ts.tz_convert("Asia/Shanghai")

        if side == "BUY":
            total_buy += 1
            total_buy_qty += qty
            total_buy_amt += notional
        else:
            total_sell += 1
            total_sell_qty += qty
            total_sell_amt += notional
        total_fees += fee

        parsed_orders.append(
            {
                "id": int(r["id"]) if r.get("id") is not None else 0,
                "side": side,
                "price": price,
                "quantity": qty,
                "amount": notional,
                "fee": fee,
                "account_name": str(r.get("account_name") or "").strip() or "默认账户",
                "motive": str(r.get("motive") or "").strip() or None,
                "ts_sh": ts,
                "ts_naive": ts.tz_localize(None),
                "trade_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    summary = {
        "total_orders": total_buy + total_sell,
        "buy_orders": total_buy,
        "sell_orders": total_sell,
        "view_orders": 0,
        "view_buy_orders": 0,
        "view_sell_orders": 0,
        "total_buy_qty": round(total_buy_qty, 5),
        "total_sell_qty": round(total_sell_qty, 5),
        "total_buy_amount": round(total_buy_amt, 2),
        "total_sell_amount": round(total_sell_amt, 2),
        "total_fees": round(total_fees, 2),
    }

    if df is None or df.empty or not parsed_orders:
        return {"summary": summary, "markers": [], "by_bar": {}}

    bar_ts = pd.to_datetime(df["date"])
    bar_ns = bar_ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    first_ts = bar_ts.iloc[0]
    last_ts = bar_ts.iloc[-1]
    dur = bar_duration or pd.Timedelta(days=1)

    by_bar: dict[str, list[dict[str, Any]]] = {}
    grouped_side: dict[tuple[int, str], list[dict[str, Any]]] = {}

    for po in parsed_orders:
        ts_naive = po["ts_naive"]
        if bar_mode == "ashare_day":
            target = ts_naive.normalize()
            if target < first_ts - pd.Timedelta(days=1) or target > last_ts + pd.Timedelta(days=5):
                continue
            t_ns = int(target.to_datetime64().astype("datetime64[ns]").astype(np.int64))
            pos = int(np.searchsorted(bar_ns, t_ns, side="right") - 1)
            cands = [idx for idx in (pos, pos + 1) if 0 <= idx < len(bar_ns)]
            if not cands:
                continue
            bar_idx = min(cands, key=lambda idx: abs(bar_ns[idx] - t_ns))
            if abs(bar_ns[bar_idx] - t_ns) > int(pd.Timedelta(days=7).value):
                continue
        else:
            if ts_naive < first_ts or ts_naive > last_ts + dur * 1.5:
                continue
            t_ns = int(ts_naive.to_datetime64().astype("datetime64[ns]").astype(np.int64))
            pos = int(np.searchsorted(bar_ns, t_ns, side="right") - 1)
            bar_idx = max(0, min(len(bar_ns) - 1, pos))

        bar_lo = float(df["low"].iloc[bar_idx])
        bar_hi = float(df["high"].iloc[bar_idx])
        bar_cl = float(df["close"].iloc[bar_idx])
        price = po["price"]
        if price < bar_lo * 0.85 or price > bar_hi * 1.15:
            plot_price = round(bar_cl, pdig)
            unadj = True
        else:
            plot_price = price
            unadj = False

        item = {
            "id": po["id"],
            "bar_index": bar_idx,
            "bar_date": str(df["date_str"].iloc[bar_idx]),
            "side": po["side"],
            "price": price,
            "plot_price": plot_price,
            "unadjusted_price": unadj,
            "quantity": po["quantity"],
            "amount": po["amount"],
            "fee": po["fee"],
            "account_name": po["account_name"],
            "trade_time": po["trade_time"],
            "motive": po["motive"],
        }
        by_bar.setdefault(str(bar_idx), []).append(item)
        grouped_side.setdefault((bar_idx, po["side"]), []).append(item)
        summary["view_orders"] += 1
        if po["side"] == "BUY":
            summary["view_buy_orders"] += 1
        else:
            summary["view_sell_orders"] += 1

    markers: list[dict[str, Any]] = []
    for (bar_idx, side), grp in sorted(
        grouped_side.items(), key=lambda kv: (kv[0][0], 0 if kv[0][1] == "BUY" else 1)
    ):
        tot_q = sum(o["quantity"] for o in grp)
        vwap = sum(o["price"] * o["quantity"] for o in grp) / tot_q if tot_q > 0 else grp[-1]["price"]
        plot_vwap = sum(o["plot_price"] * o["quantity"] for o in grp) / tot_q if tot_q > 0 else grp[-1]["plot_price"]
        accs: list[str] = []
        for o in grp:
            if o["account_name"] not in accs:
                accs.append(o["account_name"])
        markers.append(
            {
                "bar_index": bar_idx,
                "date": str(df["date_str"].iloc[bar_idx]),
                "side": side,
                "count": len(grp),
                "total_qty": round(tot_q, 5),
                "total_amount": round(sum(o["amount"] for o in grp), 2),
                "vwap_price": round(vwap, pdig),
                "plot_price": round(plot_vwap, pdig),
                "accounts": accs,
                "orders": grp,
            }
        )

    return {
        "summary": summary,
        "markers": markers,
        "by_bar": by_bar,
    }


def get_stock_detail_payload(
    stock_code: str,
    years: float | None = 2.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build the complete chart + readings + interpretation payload for one stock."""
    code = stock_code.strip()
    meta_map = _load_security_metadata([code])
    sec_meta = meta_map.get(code, {})

    # Attach holding details if this stock exists in public.positions
    raw_positions = [r for r in _fetch_raw_ashare_positions() if str(r["security_code"]).strip() == code]
    holding_info: dict[str, Any] | None = None
    if raw_positions:
        agg_all = aggregate_holdings(raw_positions, scope="ALL", include_indicators=False)
        if agg_all["items"]:
            holding_info = agg_all["items"][0]

    comp = get_stock_computation(code, force_refresh=force_refresh)
    stock_name = (
        (holding_info.get("security_name") if holding_info else None)
        or sec_meta.get("stock_name")
        or code
    )

    raw_orders = _fetch_ashare_orders(code, force_refresh=force_refresh)

    if comp is None:
        return {
            "has_kline": False,
            "stock": {
                "stock_code": code,
                "stock_name": stock_name,
                "exchange_code": sec_meta.get("exchange_code")
                or ("SH" if code.startswith(("5", "6")) else "SZ"),
                "industry_name": sec_meta.get("industry_name"),
                "snapshot": sec_meta.get("snapshot"),
                "holding": holding_info,
            },
            "trades": align_orders_to_kline_bars(pd.DataFrame(), raw_orders, bar_mode="ashare_day", price_digits=3),
            "message": f"{code} ({stock_name}) 在 cnstock_kline_day 中暂无有效前复权日线数据，仅展示持仓信息。",
        }

    full_df = comp.full_df
    if years is not None and years > 0:
        days_offset = int(round(years * 365.25))
        cutoff_ts = full_df.index.max() - pd.Timedelta(days=days_offset)
        sliced = full_df[full_df.index >= cutoff_ts].copy()
        if len(sliced) < 10:
            sliced = full_df.tail(min(60, len(full_df))).copy()
    else:
        sliced = full_df.copy()

    df = sliced.reset_index(names="date")
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    interpretations: dict[str, str] = {}
    if len(df) >= 2:
        for key, fn in (
            ("direction", describe_direction),
            ("donchian", describe_donchian),
            ("momentum", describe_momentum),
            ("volatility", describe_volatility),
            ("volume", describe_volume_confirmation),
            ("regime", describe_regime),
        ):
            try:
                interpretations[key] = fn(df)
            except Exception as exc:  # pragma: no cover - defensive guard
                interpretations[key] = f"状态解读暂不可用：{exc}"

    latest_summary = extract_latest_summary(full_df)
    if holding_info and latest_summary.get("close") is not None:
        qty = float(holding_info.get("quantity") or 0.0)
        cost_val = float(holding_info.get("cost_value") or 0.0)
        lp = float(latest_summary["close"])
        holding_info["latest_price"] = lp
        if qty > 0:
            mv = round(qty * lp, 2)
            pnl = round(mv - cost_val, 2)
            holding_info["market_value"] = mv
            holding_info["pnl_amount"] = pnl
            holding_info["pnl_pct"] = round(pnl / cost_val * 100.0, 2) if cost_val > 0 else None
        if holding_info.get("target_price") and lp > 0:
            holding_info["upside_to_target_pct"] = round(
                (float(holding_info["target_price"]) / lp - 1.0) * 100.0, 2
            )

    return {
        "has_kline": True,
        "stock": {
            "stock_code": code,
            "stock_name": stock_name,
            "exchange_code": sec_meta.get("exchange_code")
            or ("SH" if code.startswith(("5", "6")) else "SZ"),
            "industry_name": sec_meta.get("industry_name"),
            "snapshot": sec_meta.get("snapshot"),
            "holding": holding_info,
        },
        "qc": {
            **comp.qc,
            "indicator_count": comp.indicator_count,
            "view_first_date": str(df["date_str"].iloc[0]),
            "view_last_date": str(df["date_str"].iloc[-1]),
            "view_trading_days": int(len(df)),
            "requested_years": years,
        },
        "latest_summary": latest_summary,
        "latest_readings": build_latest_readings_table(df),
        "interpretations": interpretations,
        "recent_events": _collect_recent_events(df, lookback=60),
        "trades": align_orders_to_kline_bars(df, raw_orders, bar_mode="ashare_day", price_digits=3),
        "series": {
            "dates": df["date_str"].tolist(),
            "open": _series_to_list(df["open"], 3),
            "high": _series_to_list(df["high"], 3),
            "low": _series_to_list(df["low"], 3),
            "close": _series_to_list(df["close"], 3),
            "change_pct": _series_to_list(df["change_pct"], 2),
            "volume": _series_to_list(df["volume"], 0),
            "vol_ma20": _series_to_list(df["vol_ma20"], 0),
            "suspension": [int(x) for x in df["suspension"].fillna(0).tolist()],
            # Direction
            "sma20": _series_to_list(df["sma20"], 3),
            "sma50": _series_to_list(df["sma50"], 3),
            "sma200": _series_to_list(df["sma200"], 3),
            "sma250": _series_to_list(df["sma250"], 3),
            "close_vs_sma200_pct": _series_to_list(df["close_vs_sma200_pct"], 2),
            "sma200_slope20_pct": _series_to_list(df["sma200_slope20"] * 100.0, 3),
            "dif": _series_to_list(df["dif"], 4),
            "dea": _series_to_list(df["dea"], 4),
            "macd_hist": _series_to_list(df["macd_hist"], 4),
            "donchian_upper20": _series_to_list(df["donchian_upper20"], 3),
            "donchian_middle20": _series_to_list(df["donchian_middle20"], 3),
            "donchian_lower20": _series_to_list(df["donchian_lower20"], 3),
            "donchian_pos_pct": _series_to_list(df["donchian_pos_pct"], 1),
            # Momentum
            "rsi14": _series_to_list(df["rsi14"], 2),
            "kdj_k": _series_to_list(df["kdj_k"], 2),
            "kdj_d": _series_to_list(df["kdj_d"], 2),
            "kdj_j": _series_to_list(df["kdj_j"], 2),
            "roc20": _series_to_list(df["roc20"], 2),
            "cci20": _series_to_list(df["cci20"], 2),
            # Volatility
            "bb_upper": _series_to_list(df["bb_upper"], 3),
            "bb_middle": _series_to_list(df["bb_middle"], 3),
            "bb_lower": _series_to_list(df["bb_lower"], 3),
            "bb_pct_b": _series_to_list(df["bb_pct_b"], 4),
            "bb_width_pct": _series_to_list(df["bb_width"] * 100.0, 3),
            "bb_width_rank126": _series_to_list(df["bb_width_rank126"], 4),
            "atr14": _series_to_list(df["atr14"], 3),
            "natr14": _series_to_list(df["natr14"], 3),
            # Volume confirmation
            "obv": _series_to_list(df["obv"], 0),
            "mfi14": _series_to_list(df["mfi14"], 2),
            "volume_ratio20": _series_to_list(df["volume_ratio20"], 3),
            # Regime / state
            "adx14": _series_to_list(df["adx14"], 2),
            "plus_di": _series_to_list(df["plus_di"], 2),
            "minus_di": _series_to_list(df["minus_di"], 2),
            "chop14": _series_to_list(df["chop14"], 2),
            "er10": _series_to_list(df["er10"], 4),
            "vhf20": _series_to_list(df["vhf20"], 4),
            "reg_slope20_bp": _series_to_list(df["reg_slope20_bp"], 2),
            "reg_slope20_ann_pct": _series_to_list(df["reg_slope20_ann_pct"], 2),
            "reg_r2_20": _series_to_list(df["reg_r2_20"], 4),
            # Per-bar discrete states for hover/locked inspector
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
