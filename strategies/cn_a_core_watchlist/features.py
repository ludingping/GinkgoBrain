"""月度核心观察池与独立的收缩突破入场特征。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CoreFeaturePanel:
    base_valid: pd.DataFrame
    pool: pd.DataFrame
    pool_rank: pd.DataFrame
    pool_asof: pd.Series
    stable_score: pd.DataFrame
    return252: pd.DataFrame
    downside_vol252: pd.DataFrame
    excess_consistency: pd.DataFrame
    amount20: pd.DataFrame
    setup: pd.DataFrame
    core_setup: pd.DataFrame
    structure_pass: pd.DataFrame
    contraction_pass: pd.DataFrame
    first_breakout: pd.DataFrame
    volume_pass: pd.DataFrame
    not_extended: pd.DataFrame
    previous_high20: pd.DataFrame
    vol10_before: pd.DataFrame
    vol60_before: pd.DataFrame
    amount_ratio: pd.DataFrame
    return20: pd.DataFrame
    bias20: pd.DataFrame
    sma60: pd.DataFrame
    sma60_slope20: pd.DataFrame
    monthly_members: pd.DataFrame
    monthly_stats: pd.DataFrame


def _aligned(close: pd.DataFrame, frame: pd.DataFrame, name: str) -> None:
    if not close.index.equals(frame.index) or not close.columns.equals(frame.columns):
        raise ValueError(f"{name} 必须与 close 的日期和股票列完全对齐")


def build_monthly_pool(eligible: pd.DataFrame, score: pd.DataFrame, industry: pd.Series,
                       *, pool_size: int = 20, max_per_industry: int = 2
                       ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    _aligned(eligible, score, "稳定评分")
    if pool_size < 1 or not 1 <= max_per_industry <= pool_size:
        raise ValueError("观察池数量或行业上限无效")
    if industry.index.duplicated().any():
        raise ValueError("行业映射代码必须唯一")
    mapping = industry.reindex(eligible.columns).fillna("").astype(str)
    dates = eligible.index
    rebalance_dates = list(pd.Series(dates, index=dates).groupby(dates.to_period("M")).first())
    pool = pd.DataFrame(False, index=dates, columns=eligible.columns)
    pool_rank = pd.DataFrame(np.nan, index=dates, columns=eligible.columns, dtype=np.float32)
    pool_asof = pd.Series(pd.NaT, index=dates, dtype="datetime64[ns]", name="pool_asof")
    member_rows: list[dict] = []
    stats_rows: list[dict] = []
    previous: set[str] | None = None

    for rebalance_i, date in enumerate(rebalance_dates):
        date_i = dates.get_loc(date)
        candidates = score.loc[date].where(eligible.loc[date].fillna(False)).dropna()
        candidates = candidates.sort_values(ascending=False, kind="stable")
        chosen: list[str] = []
        industry_counts: dict[str, int] = {}
        for code, value in candidates.items():
            name = mapping.loc[code]
            if not name or industry_counts.get(name, 0) >= max_per_industry:
                continue
            chosen.append(code)
            industry_counts[name] = industry_counts.get(name, 0) + 1
            member_rows.append({
                "rebalance_date": date, "code": code, "industry": name,
                "pool_rank": len(chosen), "stable_score": float(value),
            })
            if len(chosen) >= pool_size:
                break
        segment_end = (dates.get_loc(rebalance_dates[rebalance_i + 1])
                       if rebalance_i + 1 < len(rebalance_dates) else len(dates))
        if chosen:
            locations = eligible.columns.get_indexer(chosen)
            pool.iloc[date_i:segment_end, locations] = True
            pool_rank.iloc[date_i:segment_end, locations] = np.asarray(
                range(1, len(chosen) + 1), dtype=np.float32)
        pool_asof.iloc[date_i:segment_end] = date
        current = set(chosen)
        turnover = (np.nan if previous is None else
                    1.0 - len(current & previous) / max(len(current | previous), 1))
        stats_rows.append({
            "rebalance_date": date, "eligible": int(len(candidates)), "selected": len(chosen),
            "industries": len(industry_counts), "turnover": turnover,
            "max_per_industry_actual": max(industry_counts.values(), default=0),
        })
        previous = current

    members = pd.DataFrame(member_rows, columns=[
        "rebalance_date", "code", "industry", "pool_rank", "stable_score"])
    stats = pd.DataFrame(stats_rows)
    return pool, pool_rank, pool_asof, members, stats


def build_core_features(close: pd.DataFrame, amount: pd.DataFrame, mask: pd.DataFrame,
                        bm: pd.DataFrame, industry: pd.Series, *, pool_size: int = 20,
                        max_pool_industry: int = 2, liquidity_min_pct: float = 0.50,
                        min_excess_consistency: float = 0.50, contraction_max: float = 0.75,
                        max_return20: float = 0.20, max_bias20: float = 0.10) -> CoreFeaturePanel:
    for frame, name in ((amount, "amount"), (mask, "universe")):
        _aligned(close, frame, name)
    if not close.index.equals(bm.index) or "idx_gross" not in bm:
        raise ValueError("全 A 指数必须与 close 日期对齐且包含 idx_gross")
    if not 0 <= liquidity_min_pct <= 1 or not 0 <= min_excess_consistency <= 1:
        raise ValueError("流动性或一致性下限无效")
    if contraction_max <= 0 or max_return20 < 0 or max_bias20 < 0:
        raise ValueError("收缩或短期位置参数无效")

    prices = close.ffill()
    daily_return = prices.pct_change(fill_method=None)
    return63 = prices.div(prices.shift(63)).sub(1.0)
    bm_return63 = bm["idx_gross"].div(bm["idx_gross"].shift(63)).sub(1.0)
    excess_wins = pd.DataFrame(0.0, index=close.index, columns=close.columns, dtype=np.float32)
    excess_valid = pd.DataFrame(True, index=close.index, columns=close.columns)
    for k in range(4):
        excess = return63.shift(63 * k).sub(bm_return63.shift(63 * k), axis=0)
        excess_valid &= excess.notna()
        excess_wins = excess_wins.add(excess.gt(0).astype(np.float32).where(excess.notna()))
    consistency = excess_wins.div(4.0).where(excess_valid).astype(np.float32)
    return252 = prices.div(prices.shift(252)).sub(1.0).astype(np.float32)
    downside = daily_return.clip(upper=0.0).pow(2).rolling(252, min_periods=252).mean()
    downside = downside.mul(np.sqrt(252.0)).pow(0.5).astype(np.float32)
    amount20 = amount.rolling(20, min_periods=20).median().astype(np.float32)

    mapping = industry.reindex(close.columns).fillna("").astype(str)
    history_valid = return252.notna() & consistency.notna() & downside.notna() & amount20.notna()
    rank_universe = mask.fillna(False).astype(bool) & history_valid & mapping.ne("").to_numpy()
    liquidity_pct = amount20.where(rank_universe).rank(axis=1, pct=True)
    consistency_pct = consistency.where(rank_universe).rank(axis=1, pct=True)
    return_pct = return252.where(rank_universe).rank(axis=1, pct=True)
    downside_pct = downside.where(rank_universe).rank(axis=1, ascending=False, pct=True)
    stable_score = pd.concat(
        [consistency_pct, return_pct, downside_pct, liquidity_pct]
    ).groupby(level=0).mean().reindex(close.index).astype(np.float32)
    base_valid = rank_universe & liquidity_pct.ge(liquidity_min_pct).fillna(False)
    stable_eligible = base_valid & return252.gt(0).fillna(False)
    stable_eligible &= consistency.ge(min_excess_consistency).fillna(False)

    pool, pool_rank, pool_asof, members, monthly_stats = build_monthly_pool(
        stable_eligible, stable_score, industry,
        pool_size=pool_size, max_per_industry=max_pool_industry)
    pool &= mask.fillna(False).astype(bool)
    pool_rank = pool_rank.where(pool)
    if not members.empty:
        date_i = close.index.get_indexer(pd.to_datetime(members["rebalance_date"]))
        code_i = close.columns.get_indexer(members["code"].astype(str))
        for name, frame in (("return252", return252), ("downside_vol252", downside),
                            ("excess_consistency", consistency), ("amount20", amount20)):
            members[name] = frame.to_numpy()[date_i, code_i]

    sma20 = close.rolling(20, min_periods=20).mean()
    sma60 = close.rolling(60, min_periods=60).mean()
    sma60_slope20 = sma60.div(sma60.shift(20)).sub(1.0).astype(np.float32)
    structure = close.gt(sma60) & sma60_slope20.gt(0)
    vol10_before = daily_return.rolling(10, min_periods=10).std().shift(1).astype(np.float32)
    vol60_before = daily_return.rolling(60, min_periods=60).std().shift(1).astype(np.float32)
    contraction = vol10_before.le(vol60_before.mul(contraction_max)) & vol60_before.gt(0)
    previous_high20 = close.shift(1).rolling(20, min_periods=20).max()
    breakout_valid = previous_high20.notna() & close.notna()
    breakout = close.gt(previous_high20) & breakout_valid
    previous_valid = breakout_valid.shift(1).rolling(5, min_periods=5).sum().eq(5)
    previous_breakouts = breakout.shift(1).rolling(5, min_periods=5).sum()
    first_breakout = breakout & previous_valid & previous_breakouts.eq(0)
    amount_base = amount.shift(1).rolling(20, min_periods=20).median()
    amount_ratio = amount.div(amount_base.where(amount_base.gt(0))).astype(np.float32)
    volume_pass = amount_ratio.ge(1.0).fillna(False)
    return20 = prices.div(prices.shift(20)).sub(1.0).astype(np.float32)
    bias20 = close.div(sma20).sub(1.0).astype(np.float32)
    not_extended = return20.le(max_return20) & bias20.le(max_bias20)
    setup = (base_valid & structure.fillna(False) & contraction.fillna(False)
             & first_breakout.fillna(False) & volume_pass & not_extended.fillna(False))
    core_setup = setup & pool
    return CoreFeaturePanel(
        base_valid, pool, pool_rank.astype(np.float32), pool_asof, stable_score, return252, downside,
        consistency, amount20, setup, core_setup, structure.fillna(False), contraction.fillna(False),
        first_breakout.fillna(False), volume_pass, not_extended.fillna(False), previous_high20,
        vol10_before, vol60_before, amount_ratio, return20, bias20, sma60,
        sma60_slope20, members, monthly_stats,
    )


__all__ = ["CoreFeaturePanel", "build_core_features", "build_monthly_pool"]
