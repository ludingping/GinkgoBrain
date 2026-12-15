"""v3 全量合格候选的前瞻事件研究；不运行或修改组合回测。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from strategies.cn_a_trend_base.costs import limit_up_open

HORIZONS = (5, 20, 60)
EVENT_COLUMNS = [
    "signal_i", "code_i", "signal_date", "code", "entry_date", "entry_open", "entry_gap",
    "score", "candidate_rank", "forward_ret_5", "forward_ret_20", "forward_ret_60",
]
DAILY_COUNT_COLUMNS = [
    "raw_candidates", "entry_executable", "duplicate20", "events", "entry_block_suspension",
    "entry_block_limit_up", "entry_block_missing_open",
]


@dataclass
class IndustryEnvironment:
    price: pd.DataFrame
    return20: pd.DataFrame
    above_sma20: pd.DataFrame


def _check_aligned(close: pd.DataFrame, frames: Iterable[pd.DataFrame | None]) -> None:
    for frame in frames:
        if frame is None:
            continue
        if not close.index.equals(frame.index) or not close.columns.equals(frame.columns):
            raise ValueError("事件研究的日期和股票列必须完全对齐")


def select_candidate_events(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                            mask: pd.DataFrame, suspension: pd.DataFrame | None,
                            eligible: pd.DataFrame, score: pd.DataFrame, *, start: str | pd.Timestamp,
                            end: str | pd.Timestamp, separation: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T 日候选在 T+1 可成交时入样，同一股票按全市场交易日间隔去重。"""
    if separation < 1:
        raise ValueError("同股事件间隔至少为 1 个交易日")
    _check_aligned(close, [open_px, pre_close, mask, suspension, eligible, score])
    start_i = int(close.index.searchsorted(pd.Timestamp(start)))
    end_i = int(close.index.searchsorted(pd.Timestamp(end), side="right"))
    if start_i >= end_i:
        raise ValueError("事件研究窗口没有交易日")

    open_values = open_px.to_numpy(float)
    close_values = close.to_numpy(float)
    score_values = score.to_numpy(float)
    eligible_values = eligible.fillna(False).to_numpy(bool)
    limit_up = limit_up_open(open_px, pre_close).fillna(False).to_numpy(bool)
    if suspension is None:
        halted = np.zeros(close.shape, dtype=bool)
    else:
        halted = suspension.fillna(1).ne(0).to_numpy(bool)
    last_accepted = np.full(close.shape[1], -separation - 1, dtype=int)
    rows: list[dict] = []
    counts: list[dict] = []

    for t in range(start_i, end_i):
        candidates = np.flatnonzero(eligible_values[t] & np.isfinite(score_values[t]))
        daily = {name: 0 for name in DAILY_COUNT_COLUMNS}
        daily["raw_candidates"] = len(candidates)
        if len(candidates) and t + 1 < len(close):
            order = np.argsort(-score_values[t, candidates], kind="stable")
            ranks = np.empty(len(candidates), dtype=int)
            ranks[order] = np.arange(1, len(candidates) + 1)
            rank_by_code = {int(code_i): int(rank) for code_i, rank in zip(candidates, ranks)}
            valid_open = np.isfinite(open_values[t + 1, candidates]) & (open_values[t + 1, candidates] > 0)
            valid_open &= np.isfinite(close_values[t, candidates]) & (close_values[t, candidates] > 0)
            stopped = halted[t + 1, candidates]
            blocked_limit = valid_open & ~stopped & limit_up[t + 1, candidates]
            executable = valid_open & ~stopped & ~limit_up[t + 1, candidates]
            daily["entry_block_suspension"] = int(stopped.sum())
            daily["entry_block_missing_open"] = int((~valid_open & ~stopped).sum())
            daily["entry_block_limit_up"] = int(blocked_limit.sum())
            daily["entry_executable"] = int(executable.sum())
            for position in np.flatnonzero(executable):
                code_i = int(candidates[position])
                if t - last_accepted[code_i] < separation:
                    continue
                last_accepted[code_i] = t
                rows.append({
                    "signal_i": t,
                    "code_i": code_i,
                    "signal_date": close.index[t],
                    "code": close.columns[code_i],
                    "entry_date": close.index[t + 1],
                    "entry_open": open_values[t + 1, code_i],
                    "entry_gap": open_values[t + 1, code_i] / close_values[t, code_i] - 1.0,
                    "score": score_values[t, code_i],
                    "candidate_rank": rank_by_code[code_i],
                })
            daily["events"] = len(rows) - sum(item["events"] for item in counts)
            daily["duplicate20"] = daily["entry_executable"] - daily["events"]
        counts.append({"signal_date": close.index[t], **daily})

    events = pd.DataFrame(rows)
    if events.empty:
        events = pd.DataFrame(columns=[name for name in EVENT_COLUMNS if not name.startswith("forward_ret_")])
    else:
        events = events.sort_values(["signal_date", "candidate_rank", "code"], kind="stable").reset_index(drop=True)
    daily = pd.DataFrame(counts).set_index("signal_date")
    daily.index.name = "signal_date"
    return events, daily


def add_forward_outcomes(events: pd.DataFrame, close: pd.DataFrame, open_px: pd.DataFrame,
                         mask: pd.DataFrame, *, horizons: tuple[int, ...] = HORIZONS,
                         continuation_horizon: int = 20, continuation_mfe: float = 0.05
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """用 T+1 开盘到第 H 个持仓日收盘计算个股和同期全 A 等权收益。"""
    _check_aligned(close, [open_px, mask])
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("前瞻期限必须为正整数")
    out = events.copy()
    if out.empty:
        for h in horizons:
            for prefix in ("forward_ret", "benchmark_ret", "excess_ret", "mfe", "mae"):
                out[f"{prefix}_{h}"] = pd.Series(dtype=float)
        out[f"continuation{continuation_horizon}"] = pd.Series(dtype="boolean")
        return out, pd.DataFrame(columns=["signal_date", "benchmark_n_20"]).set_index("signal_date")

    required = {"signal_i", "code_i", "entry_open", "signal_date"}
    if required - set(out.columns):
        raise ValueError(f"事件缺少字段: {sorted(required - set(out.columns))}")
    signal_i = out["signal_i"].to_numpy(int)
    code_i = out["code_i"].to_numpy(int)
    entry_i = signal_i + 1
    entry = out["entry_open"].to_numpy(float)
    close_values = close.to_numpy(float)
    open_values = open_px.to_numpy(float)
    universe = mask.fillna(False).to_numpy(bool)
    benchmark = pd.DataFrame(index=pd.Index(sorted(out["signal_date"].unique()), name="signal_date"))
    benchmark_signal_i = np.array(sorted(out["signal_i"].unique()), dtype=int)
    if len(benchmark) != len(benchmark_signal_i):
        raise ValueError("signal_i 与 signal_date 必须一一对应")

    for h in horizons:
        end_i = signal_i + h
        complete_index = end_i < len(close)
        end_price = np.full(len(out), np.nan)
        valid_end = complete_index & (entry_i < len(close))
        end_price[valid_end] = close_values[end_i[valid_end], code_i[valid_end]]
        complete = valid_end & np.isfinite(end_price) & (end_price > 0) & np.isfinite(entry) & (entry > 0)
        ret = np.full(len(out), np.nan)
        ret[complete] = end_price[complete] / entry[complete] - 1.0
        highest = np.full(len(out), np.nan)
        lowest = np.full(len(out), np.nan)
        for offset in range(h):
            path_i = entry_i + offset
            valid_path = complete & (path_i < len(close))
            path_price = np.full(len(out), np.nan)
            path_price[valid_path] = close_values[path_i[valid_path], code_i[valid_path]]
            valid_price = valid_path & np.isfinite(path_price) & (path_price > 0)
            highest[valid_price] = np.fmax(highest[valid_price], path_price[valid_price])
            lowest[valid_price] = np.fmin(lowest[valid_price], path_price[valid_price])
        out[f"forward_ret_{h}"] = ret
        out[f"mfe_{h}"] = highest / entry - 1.0
        out[f"mae_{h}"] = lowest / entry - 1.0

        bm_end_i = benchmark_signal_i + h
        bm_ret = np.full(len(benchmark), np.nan)
        bm_n = np.zeros(len(benchmark), dtype=int)
        for j, (t, end) in enumerate(zip(benchmark_signal_i, bm_end_i)):
            if end >= len(close):
                continue
            entry_prices = open_values[t + 1]
            end_prices = close_values[end]
            valid = universe[t] & np.isfinite(entry_prices) & (entry_prices > 0)
            valid &= np.isfinite(end_prices) & (end_prices > 0)
            bm_n[j] = int(valid.sum())
            if bm_n[j]:
                bm_ret[j] = float(np.mean(end_prices[valid] / entry_prices[valid] - 1.0))
        benchmark[f"benchmark_ret_{h}"] = bm_ret
        benchmark[f"benchmark_n_{h}"] = bm_n
        out[f"benchmark_ret_{h}"] = benchmark[f"benchmark_ret_{h}"].reindex(out["signal_date"]).to_numpy()
        out[f"excess_ret_{h}"] = out[f"forward_ret_{h}"] - out[f"benchmark_ret_{h}"]

    if continuation_horizon in horizons:
        ret = out[f"excess_ret_{continuation_horizon}"]
        mfe = out[f"mfe_{continuation_horizon}"]
        success = ret.gt(0) & mfe.ge(continuation_mfe)
        out[f"continuation{continuation_horizon}"] = success.astype("boolean").where(ret.notna() & mfe.notna())
    return out, benchmark


def build_market_environment(close: pd.DataFrame, mask: pd.DataFrame, bm: pd.DataFrame,
                             *, breadth_threshold: float = 0.45) -> pd.DataFrame:
    _check_aligned(close, [mask])
    if not close.index.equals(bm.index) or "idx_gross" not in bm:
        raise ValueError("全 A 等权指数必须与行情日期对齐且包含 idx_gross")
    sma20 = close.rolling(20, min_periods=20).mean()
    valid = mask.fillna(False).astype(bool) & close.notna() & sma20.notna()
    n = valid.sum(axis=1)
    breadth = close.gt(sma20).where(valid).sum(axis=1).div(n.where(n > 0))
    index_sma60 = bm["idx_gross"].rolling(60, min_periods=60).mean()
    index_above = bm["idx_gross"].ge(index_sma60).where(index_sma60.notna())
    breadth_above = breadth.ge(breadth_threshold).where(breadth.notna())
    weak = index_above.eq(False) & breadth_above.eq(False) & index_above.notna() & breadth_above.notna()
    state = pd.Series("mixed", index=close.index, dtype="object")
    state.loc[index_above.eq(True) & breadth_above.eq(True)] = "strong"
    state.loc[weak] = "weak"
    state.loc[index_above.isna() | breadth_above.isna()] = pd.NA
    return pd.DataFrame({
        "idx_gross": bm["idx_gross"], "idx_sma60": index_sma60, "index_above_sma60": index_above,
        "breadth20": breadth, "breadth_n": n, "breadth_above_45": breadth_above,
        "weak_market": weak.astype("boolean").where(index_above.notna() & breadth_above.notna()),
        "market_state": state,
    })


def build_industry_environment(close: pd.DataFrame, mask: pd.DataFrame,
                               industry: pd.Series) -> IndustryEnvironment:
    _check_aligned(close, [mask])
    mapping = industry.reindex(close.columns).fillna("").astype(str)
    returns = close.pct_change(fill_method=None).where(mask.shift(1, fill_value=False).astype(bool))
    prices: dict[str, pd.Series] = {}
    returns20: dict[str, pd.Series] = {}
    above: dict[str, pd.Series] = {}
    for name in sorted(value for value in mapping.unique() if value):
        columns = close.columns[mapping.eq(name).to_numpy()]
        industry_ret = returns.loc[:, columns].mean(axis=1)
        price = (1.0 + industry_ret.fillna(0.0)).cumprod()
        valid20 = industry_ret.rolling(20, min_periods=20).count().eq(20)
        sma20 = price.rolling(20, min_periods=20).mean()
        prices[name] = price
        returns20[name] = price.div(price.shift(20)).sub(1.0).where(valid20)
        above[name] = price.gt(sma20).where(valid20 & sma20.notna())
    return IndustryEnvironment(
        pd.DataFrame(prices, index=close.index), pd.DataFrame(returns20, index=close.index),
        pd.DataFrame(above, index=close.index),
    )


def enrich_events(events: pd.DataFrame, close: pd.DataFrame, feature_values: dict[str, pd.DataFrame],
                  industry: pd.Series, industry_env: IndustryEnvironment, market: pd.DataFrame,
                  stock_return20: pd.DataFrame) -> pd.DataFrame:
    _check_aligned(close, [*feature_values.values(), stock_return20])
    if not close.index.equals(market.index):
        raise ValueError("市场环境日期必须与行情对齐")
    out = events.copy()
    if out.empty:
        return out
    signal_i = out["signal_i"].to_numpy(int)
    code_i = out["code_i"].to_numpy(int)
    mapping = industry.reindex(close.columns).fillna("").astype(str)
    out["industry"] = mapping.iloc[code_i].to_numpy()
    out["signal_close"] = close.to_numpy(float)[signal_i, code_i]
    for name, frame in feature_values.items():
        out[name] = frame.to_numpy(float)[signal_i, code_i]
    out["stock_return20"] = stock_return20.to_numpy(float)[signal_i, code_i]
    for name in ("idx_gross", "idx_sma60", "breadth20"):
        out[name] = market[name].iloc[signal_i].to_numpy()
    out["weak_market"] = market["weak_market"].iloc[signal_i].to_numpy()
    out["market_state"] = market["market_state"].iloc[signal_i].to_numpy()
    industry_i = industry_env.price.columns.get_indexer(out["industry"])
    if (industry_i < 0).any():
        raise ValueError("候选存在未映射的行业")
    out["industry_return20"] = industry_env.return20.to_numpy(float)[signal_i, industry_i]
    industry_above = industry_env.above_sma20.to_numpy(float)[signal_i, industry_i]
    industry_above_valid = np.isfinite(industry_above)
    out["industry_above_sma20"] = pd.Series(industry_above, index=out.index, dtype="boolean").where(industry_above_valid)
    confirmed = out["industry_return20"].gt(0) & out["industry_above_sma20"].eq(True)
    confirmed &= out["stock_return20"].gt(out["industry_return20"])
    valid = out[["industry_return20", "stock_return20"]].notna().all(axis=1) & industry_above_valid
    out["industry_confirmed"] = confirmed.astype("boolean").where(valid)
    return out


def mark_actual_entries(events: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    if out.empty:
        out["actual_v3_entry"] = pd.Series(dtype=bool)
        out["position_id"] = pd.Series(dtype=str)
        return out
    keys = ["signal_date", "code", "entry_date"]
    actual = positions.loc[:, [*keys, "position_id"]].copy()
    for column in ("signal_date", "entry_date"):
        actual[column] = pd.to_datetime(actual[column])
        out[column] = pd.to_datetime(out[column])
    actual["code"] = actual["code"].astype(str).str.zfill(6)
    if actual.duplicated(keys).any():
        raise ValueError("v3 实际持仓的事件键不唯一")
    out = out.merge(actual, on=keys, how="left", validate="one_to_one", sort=False)
    out["actual_v3_entry"] = out["position_id"].notna()
    return out


SUMMARY_COLUMNS = [
    "events", "signal_days", "actual_v3_entries", "complete20", "complete60", "ret5_median",
    "ret20_mean", "ret20_median", "excess5_median", "excess20_mean", "excess20_median",
    "excess20_mean_without_top5pct", "benchmark20_median", "excess60_median",
    "positive_excess20_rate", "continuation20_rate", "mfe20_median", "mae20_median",
    "ret60_median", "entry_gap_median", "signal_days20", "daily_continuation20", "daily_excess20",
]


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if values.notna().any() else float("nan")


def _median(values: pd.Series) -> float:
    return float(values.median()) if values.notna().any() else float("nan")


def summarize_event_frame(frame: pd.DataFrame) -> dict:
    continuation = frame["continuation20"].dropna()
    excess = frame["excess_ret_20"].dropna()
    trim_n = int(np.floor(len(excess) * 0.95))
    trimmed_excess = excess.sort_values().iloc[:trim_n]
    daily_source = frame.dropna(subset=["continuation20", "excess_ret_20"])
    if daily_source.empty:
        daily_success = daily_excess = float("nan")
        days20 = 0
    else:
        by_day = daily_source.groupby("signal_date", sort=False).agg(
            success=("continuation20", lambda values: values.astype(bool).mean()),
            excess=("excess_ret_20", "mean"),
        )
        daily_success = _mean(by_day["success"])
        daily_excess = _mean(by_day["excess"])
        days20 = len(by_day)
    return {
        "events": int(len(frame)), "signal_days": int(frame["signal_date"].nunique()),
        "actual_v3_entries": int(frame["actual_v3_entry"].sum()),
        "complete20": int(frame["forward_ret_20"].notna().sum()),
        "complete60": int(frame["forward_ret_60"].notna().sum()),
        "ret5_median": _median(frame["forward_ret_5"]),
        "ret20_mean": _mean(frame["forward_ret_20"]),
        "ret20_median": _median(frame["forward_ret_20"]),
        "excess5_median": _median(frame["excess_ret_5"]),
        "excess20_mean": _mean(excess), "excess20_median": _median(excess),
        "excess20_mean_without_top5pct": _mean(trimmed_excess),
        "benchmark20_median": _median(frame["benchmark_ret_20"]),
        "excess60_median": _median(frame["excess_ret_60"]),
        "positive_excess20_rate": float(excess.gt(0).mean()) if len(excess) else float("nan"),
        "continuation20_rate": float(continuation.astype(bool).mean()) if len(continuation) else float("nan"),
        "mfe20_median": _median(frame["mfe_20"]), "mae20_median": _median(frame["mae_20"]),
        "ret60_median": _median(frame["forward_ret_60"]),
        "entry_gap_median": _median(frame["entry_gap"]),
        "signal_days20": days20, "daily_continuation20": daily_success, "daily_excess20": daily_excess,
    }


def summarize_groups(events: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=([group] if group else ["group"]) + SUMMARY_COLUMNS)
    if group is None:
        return pd.DataFrame([{"group": "all", **summarize_event_frame(events)}])
    rows = []
    for value, frame in events.groupby(group, dropna=False, sort=False, observed=True):
        rows.append({group: value, **summarize_event_frame(frame)})
    return pd.DataFrame(rows)


__all__ = [
    "HORIZONS", "IndustryEnvironment", "add_forward_outcomes", "build_industry_environment",
    "build_market_environment", "enrich_events", "mark_actual_entries", "select_candidate_events",
    "summarize_event_frame", "summarize_groups",
]
