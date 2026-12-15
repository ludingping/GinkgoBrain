"""只按原资格退出的月度观察池及逐月成员去向。"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from strategies.cn_a_core_watchlist.features import CoreFeaturePanel


MEMBER_COLUMNS = [
    "rebalance_date", "code", "industry", "pool_rank", "stable_score", "entry_type",
    "previous_rank", "consecutive_reviews",
]
REVIEW_COLUMNS = [
    "review_date", "code", "industry", "previous_rank", "was_eligible", "retained",
    "current_rank", "stable_score", "exit_reasons",
]
STAT_COLUMNS = [
    "rebalance_date", "eligible", "selected", "retained", "new_members", "qualification_exits",
    "industries", "max_per_industry_actual", "replacement", "conditional_retention",
]


@dataclass
class RetentionPoolPanel:
    eligible: pd.DataFrame
    pool: pd.DataFrame
    pool_rank: pd.DataFrame
    pool_asof: pd.Series
    monthly_members: pd.DataFrame
    monthly_reviews: pd.DataFrame
    monthly_stats: pd.DataFrame
    failure_reasons: dict[str, pd.DataFrame]


def _aligned(reference: pd.DataFrame, frame: pd.DataFrame, name: str) -> None:
    if not reference.index.equals(frame.index) or not reference.columns.equals(frame.columns):
        raise ValueError(f"{name} 必须与日期和股票列完全对齐")


def _review_rows(date: pd.Timestamp, previous: list[str], current: list[str],
                 eligible: pd.DataFrame, score: pd.DataFrame, industry: pd.Series,
                 failure_reasons: dict[str, pd.DataFrame], previous_ranks: dict[str, int],
                 current_ranks: dict[str, int]) -> list[dict]:
    rows = []
    current_set = set(current)
    for code in previous:
        reasons = [name for name, frame in failure_reasons.items()
                   if bool(frame.at[date, code])]
        was_eligible = bool(eligible.at[date, code]) and np.isfinite(score.at[date, code])
        retained = code in current_set
        if was_eligible and not retained:
            reasons.append("rank_or_industry_capacity")
        rows.append({
            "review_date": date, "code": code, "industry": industry.get(code, ""),
            "previous_rank": previous_ranks[code], "was_eligible": was_eligible,
            "retained": retained, "current_rank": current_ranks.get(code, np.nan),
            "stable_score": float(score.at[date, code]),
            "exit_reasons": "" if retained else "|".join(reasons),
        })
    return rows


def build_retention_pool(eligible: pd.DataFrame, score: pd.DataFrame, industry: pd.Series, *,
                         failure_reasons: dict[str, pd.DataFrame] | None = None,
                         pool_size: int = 20, max_per_industry: int = 2) -> RetentionPoolPanel:
    _aligned(eligible, score, "稳定评分")
    if pool_size < 1 or not 1 <= max_per_industry <= pool_size:
        raise ValueError("观察池数量或行业上限无效")
    if industry.index.duplicated().any():
        raise ValueError("行业映射代码必须唯一")
    failure_reasons = failure_reasons or {}
    for name, frame in failure_reasons.items():
        _aligned(eligible, frame, f"资格失效原因 {name}")

    dates = eligible.index
    mapping = industry.reindex(eligible.columns).fillna("").astype(str)
    rebalance_dates = list(pd.Series(dates, index=dates).groupby(dates.to_period("M")).first())
    pool = pd.DataFrame(False, index=dates, columns=eligible.columns)
    pool_rank = pd.DataFrame(np.nan, index=dates, columns=eligible.columns, dtype=np.float32)
    pool_asof = pd.Series(pd.NaT, index=dates, dtype="datetime64[ns]", name="pool_asof")
    member_rows: list[dict] = []
    review_rows: list[dict] = []
    stats_rows: list[dict] = []
    previous: list[str] = []
    previous_ranks: dict[str, int] = {}
    previous_streaks: dict[str, int] = {}

    for rebalance_i, date in enumerate(rebalance_dates):
        qualified = eligible.loc[date].fillna(False) & score.loc[date].notna()
        retained = [code for code in previous if bool(qualified.get(code, False))]
        retained_set = set(retained)
        current = retained.copy()
        industry_counts = mapping.loc[current].value_counts().to_dict() if current else {}
        candidates = score.loc[date].where(qualified & ~score.columns.isin(retained_set)).dropna()
        candidates = candidates.sort_values(ascending=False, kind="stable")
        for code in candidates.index:
            if len(current) >= pool_size:
                break
            name = mapping.loc[code]
            if not name or industry_counts.get(name, 0) >= max_per_industry:
                continue
            current.append(code)
            industry_counts[name] = industry_counts.get(name, 0) + 1
        current = sorted(current, key=lambda code: (-float(score.at[date, code]), code))
        current_ranks = {code: rank for rank, code in enumerate(current, start=1)}
        current_streaks = {
            code: previous_streaks.get(code, 0) + 1 if code in retained_set else 1
            for code in current
        }
        for code in current:
            member_rows.append({
                "rebalance_date": date, "code": code, "industry": mapping.loc[code],
                "pool_rank": current_ranks[code], "stable_score": float(score.at[date, code]),
                "entry_type": ("retained" if code in retained_set else
                               "initial_fill" if not previous else "vacancy_fill"),
                "previous_rank": previous_ranks.get(code, np.nan),
                "consecutive_reviews": current_streaks[code],
            })
        review_rows.extend(_review_rows(
            date, previous, current, eligible, score, mapping, failure_reasons,
            previous_ranks, current_ranks))

        date_i = dates.get_loc(date)
        segment_end = (dates.get_loc(rebalance_dates[rebalance_i + 1])
                       if rebalance_i + 1 < len(rebalance_dates) else len(dates))
        if current:
            locations = eligible.columns.get_indexer(current)
            pool.iloc[date_i:segment_end, locations] = True
            pool_rank.iloc[date_i:segment_end, locations] = np.asarray(
                [current_ranks[code] for code in current], dtype=np.float32)
        pool_asof.iloc[date_i:segment_end] = date
        previous_set = set(previous)
        current_set = set(current)
        intersection = len(current_set & previous_set)
        stats_rows.append({
            "rebalance_date": date, "eligible": int(qualified.sum()), "selected": len(current),
            "retained": intersection, "new_members": len(current_set - previous_set),
            "qualification_exits": len(previous_set - {code for code in previous if qualified.get(code, False)}),
            "industries": len(industry_counts),
            "max_per_industry_actual": max(industry_counts.values(), default=0),
            "replacement": (np.nan if rebalance_i == 0 else
                            1.0 - intersection / max(len(current), 1)),
            "conditional_retention": (np.nan if not previous else intersection / len(previous)),
        })
        previous = current
        previous_ranks = current_ranks
        previous_streaks = current_streaks

    members = pd.DataFrame(member_rows, columns=MEMBER_COLUMNS)
    reviews = pd.DataFrame(review_rows, columns=REVIEW_COLUMNS)
    stats = pd.DataFrame(stats_rows, columns=STAT_COLUMNS)
    return RetentionPoolPanel(
        eligible.fillna(False).astype(bool), pool, pool_rank, pool_asof,
        members, reviews, stats, failure_reasons,
    )


def build_failure_reasons(close: pd.DataFrame, amount_mask: pd.DataFrame, core: CoreFeaturePanel,
                          industry: pd.Series) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    for frame, name in ((amount_mask, "universe"), (core.base_valid, "base_valid"),
                        (core.return252, "return252"), (core.excess_consistency, "consistency"),
                        (core.downside_vol252, "downside"), (core.amount20, "amount20")):
        _aligned(close, frame, name)
    mapping = industry.reindex(close.columns).fillna("").astype(str)
    history = (core.return252.notna() & core.excess_consistency.notna()
               & core.downside_vol252.notna() & core.amount20.notna())
    rank_universe = amount_mask.fillna(False).astype(bool) & history & mapping.ne("").to_numpy()
    reasons = {
        "not_in_universe": ~amount_mask.fillna(False).astype(bool),
        "missing_industry": pd.DataFrame(
            np.broadcast_to(mapping.eq("").to_numpy(), close.shape), index=close.index, columns=close.columns),
        "insufficient_history": ~history,
        "liquidity_below_median": rank_universe & ~core.base_valid.fillna(False).astype(bool),
        "return252_nonpositive": core.return252.le(0).fillna(False),
        "excess_consistency_below_half": core.excess_consistency.lt(0.5).fillna(False),
        "invalid_score": rank_universe & core.stable_score.isna(),
    }
    eligible = (core.base_valid.fillna(False).astype(bool)
                & core.return252.gt(0).fillna(False)
                & core.excess_consistency.ge(0.5).fillna(False))
    return eligible, reasons


def build_retention_features(close: pd.DataFrame, mask: pd.DataFrame, industry: pd.Series,
                             core: CoreFeaturePanel, *, pool_size: int = 20,
                             max_per_industry: int = 2) -> RetentionPoolPanel:
    eligible, reasons = build_failure_reasons(close, mask, core, industry)
    result = build_retention_pool(
        eligible, core.stable_score, industry, failure_reasons=reasons,
        pool_size=pool_size, max_per_industry=max_per_industry)
    result.pool &= mask.fillna(False).astype(bool)
    result.pool_rank = result.pool_rank.where(result.pool)
    members = result.monthly_members
    if not members.empty:
        date_i = close.index.get_indexer(pd.to_datetime(members["rebalance_date"]))
        code_i = close.columns.get_indexer(members["code"].astype(str))
        for name, frame in (("return252", core.return252), ("downside_vol252", core.downside_vol252),
                            ("excess_consistency", core.excess_consistency), ("amount20", core.amount20)):
            members[name] = frame.to_numpy()[date_i, code_i]
    return result


def review_rank_reset(core: CoreFeaturePanel, eligible: pd.DataFrame,
                      failure_reasons: dict[str, pd.DataFrame], industry: pd.Series) -> pd.DataFrame:
    members = core.monthly_members
    rows: list[dict] = []
    dates = list(core.monthly_stats["rebalance_date"])
    for i in range(1, len(dates)):
        previous_date, date = dates[i - 1], dates[i]
        previous_frame = members.loc[members["rebalance_date"].eq(previous_date)]
        current_frame = members.loc[members["rebalance_date"].eq(date)]
        previous_ranks = dict(zip(previous_frame["code"], previous_frame["pool_rank"]))
        current_ranks = dict(zip(current_frame["code"], current_frame["pool_rank"]))
        rows.extend(_review_rows(
            pd.Timestamp(date), list(previous_ranks), list(current_ranks), eligible,
            core.stable_score, industry.reindex(core.stable_score.columns).fillna("").astype(str),
            failure_reasons, previous_ranks, current_ranks))
    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)


def as_core_panel(core: CoreFeaturePanel, retention: RetentionPoolPanel) -> CoreFeaturePanel:
    return replace(
        core, pool=retention.pool, pool_rank=retention.pool_rank,
        pool_asof=retention.pool_asof, core_setup=core.setup & retention.pool,
        monthly_members=retention.monthly_members, monthly_stats=retention.monthly_stats,
    )


__all__ = [
    "RetentionPoolPanel", "as_core_panel", "build_failure_reasons", "build_retention_features",
    "build_retention_pool", "review_rank_reset",
]
