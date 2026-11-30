"""资格留存名单、固定期限留存和同股重复事件测试。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_core_persistence.pool import (
    as_core_panel, build_retention_pool, review_rank_reset,
)
from strategies.cn_a_core_persistence.study import (
    add_actual_trade_sequence, exit_reason_counts, membership_diagnostics, repeat_event_study,
)
from strategies.cn_a_core_watchlist.features import build_monthly_pool


def _pool_frames(periods=130):
    dates = pd.bdate_range("2024-01-01", periods=periods)
    codes = ["A", "B", "C", "D"]
    score = pd.DataFrame(0.1, index=dates, columns=codes)
    eligible = pd.DataFrame(True, index=dates, columns=codes)
    industry = pd.Series({"A": "一", "B": "二", "C": "三", "D": "四"})
    return dates, codes, score, eligible, industry


def test_retention_ignores_rank_and_only_fills_real_vacancies():
    dates, codes, score, eligible, industry = _pool_frames()
    months = sorted(dates.to_period("M").unique())
    first = dates[dates.to_period("M") == months[0]][0]
    second = dates[dates.to_period("M") == months[1]][0]
    third = dates[dates.to_period("M") == months[2]][0]
    score.loc[first, ["A", "B", "C", "D"]] = [0.9, 0.8, 0.7, 0.6]
    score.loc[second:, ["A", "B", "C", "D"]] = [0.1, 0.2, 0.9, 0.8]
    eligible.loc[third:, "B"] = False
    failures = {"return252_nonpositive": eligible.eq(False)}
    result = build_retention_pool(eligible, score, industry, failure_reasons=failures, pool_size=2)
    second_members = result.monthly_members.loc[result.monthly_members["rebalance_date"].eq(second)]
    assert set(second_members["code"]) == {"A", "B"}
    assert second_members["entry_type"].eq("retained").all()
    third_members = result.monthly_members.loc[result.monthly_members["rebalance_date"].eq(third)]
    assert set(third_members["code"]) == {"A", "C"}
    assert third_members.set_index("code").loc["C", "entry_type"] == "vacancy_fill"
    b_review = result.monthly_reviews.loc[
        result.monthly_reviews["review_date"].eq(third) & result.monthly_reviews["code"].eq("B")].iloc[0]
    assert not b_review["retained"] and b_review["exit_reasons"] == "return252_nonpositive"
    assert not result.monthly_reviews["exit_reasons"].str.contains("rank_or_industry_capacity").any()
    assert result.monthly_stats["max_per_industry_actual"].max() <= 2
    assert result.pool.loc[second:dates[-1]].sum(axis=1).max() == 2


def test_rank_reset_review_identifies_rank_replacement_and_retention_adapter():
    @dataclass
    class CoreStub:
        monthly_members: pd.DataFrame
        monthly_stats: pd.DataFrame
        stable_score: pd.DataFrame
        pool: pd.DataFrame
        pool_rank: pd.DataFrame
        pool_asof: pd.Series
        setup: pd.DataFrame
        core_setup: pd.DataFrame | None = None

    dates, codes, score, eligible, industry = _pool_frames(40)
    first, second = [dates[dates.to_period("M") == month][0] for month in sorted(dates.to_period("M").unique())]
    score.loc[first, codes] = [0.9, 0.8, 0.7, 0.6]
    score.loc[second:, codes] = [0.1, 0.2, 0.9, 0.8]
    pool, rank, asof, members, stats = build_monthly_pool(
        eligible, score, industry, pool_size=2, max_per_industry=1)
    core = CoreStub(
        monthly_members=members, monthly_stats=stats, stable_score=score,
        pool=pool, pool_rank=rank, pool_asof=asof, setup=pd.DataFrame(True, index=dates, columns=codes))
    failures = {"return252_nonpositive": pd.DataFrame(False, index=dates, columns=codes)}
    reviews = review_rank_reset(core, eligible, failures, industry)
    replaced = reviews.loc[reviews["code"].isin(["A", "B"])]
    assert replaced["was_eligible"].all() and not replaced["retained"].any()
    assert replaced["exit_reasons"].eq("rank_or_industry_capacity").all()
    retention = build_retention_pool(eligible, score, industry, failure_reasons=failures, pool_size=2)
    adapted = as_core_panel(core, retention)
    assert set(adapted.monthly_members.loc[
        adapted.monthly_members["rebalance_date"].eq(second), "code"]) == {"A", "B"}
    assert adapted.core_setup.equals(retention.pool)


def test_retention_pool_does_not_use_future_changes():
    dates, codes, score, eligible, industry = _pool_frames(65)
    score.loc[:, "A"] = np.linspace(0.9, 0.4, len(dates))
    score.loc[:, "B"] = np.linspace(0.8, 0.3, len(dates))
    score.loc[:, "C"] = 0.2
    score.loc[:, "D"] = 0.1
    original = build_retention_pool(eligible, score, industry, pool_size=2)
    cutoff_i = 40
    changed_score = score.copy()
    changed_eligible = eligible.copy()
    changed_score.iloc[cutoff_i + 1:] = 100.0
    changed_eligible.iloc[cutoff_i + 1:] = False
    changed = build_retention_pool(changed_eligible, changed_score, industry, pool_size=2)
    pd.testing.assert_frame_equal(original.pool.iloc[:cutoff_i + 1], changed.pool.iloc[:cutoff_i + 1])
    old_members = original.monthly_members.loc[original.monthly_members["rebalance_date"] <= dates[cutoff_i]]
    new_members = changed.monthly_members.loc[changed.monthly_members["rebalance_date"] <= dates[cutoff_i]]
    pd.testing.assert_frame_equal(old_members, new_members)


def test_membership_retention_curve_spells_and_censoring():
    dates = pd.DatetimeIndex(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01",
                              "2024-05-01", "2024-06-01", "2024-07-01", "2024-08-01"])
    rows = []
    for i, date in enumerate(dates):
        rows.append({"rebalance_date": date, "code": "A", "industry": "一"})
        if i < 6:
            rows.append({"rebalance_date": date, "code": "B", "industry": "二"})
        if i in (0, 3):
            rows.append({"rebalance_date": date, "code": "C", "industry": "三"})
    result = membership_diagnostics(pd.DataFrame(rows), dates, start="2024-01-01", end="2024-08-01")
    retention = result["retention"].set_index("lag_reviews")
    assert retention.loc[1, "cohorts"] == 7
    assert retention.loc[6, "cohorts"] == 2
    assert retention.loc[12, "cohorts"] == 0
    assert retention.loc[1, "retention_rate"] == pytest.approx(12 / 15)
    spells = result["spells"].set_index(["code", "start_date"])
    assert spells.loc[("B", dates[0]), "months"] == 6
    assert not spells.loc[("B", dates[0]), "right_censored"]
    assert spells.loc[("A", dates[0]), "right_censored"]
    assert spells.loc[("C", dates[3]), "months"] == 1
    assert result["summary"]["single_month_spell_share"] == pytest.approx(0.5)
    assert result["summary"]["replacement_mean"] > 0


def test_exit_reasons_explode_all_failures():
    reviews = pd.DataFrame({
        "review_date": [pd.Timestamp("2024-02-01")] * 2,
        "code": ["A", "B"], "retained": [False, True],
        "exit_reasons": ["return252_nonpositive|liquidity_below_median", ""],
    })
    counts = exit_reason_counts(reviews, start="2024-01-01", end="2024-12-31").set_index("exit_reason")
    assert counts.loc["return252_nonpositive", "exits"] == 1
    assert counts.loc["liquidity_below_median", "exits"] == 1
    assert len(counts) == 2


def _repeat_events():
    rows = []
    values = {"A": [0.10, 0.20, -0.10, -0.20], "B": [0.05, 0.10, 0.02, 0.08], "C": [0.03, 0.04]}
    for code_i, (code, outcomes) in enumerate(values.items()):
        for i, value in enumerate(outcomes):
            rows.append({
                "signal_i": i * 20, "code_i": code_i,
                "signal_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=365 * i),
                "entry_date": pd.Timestamp("2020-01-02") + pd.Timedelta(days=365 * i),
                "code": code, "industry": "一" if code == "A" else "二",
                "entry_open": 10.0, "forward_ret_20": value, "forward_ret_60": value,
                "excess_ret_20": value, "continuation20": value > 0,
                "actual_entry": i == 1,
            })
    return pd.DataFrame(rows)


def test_repeat_event_study_uses_chronological_halves_and_sample_ladder():
    result = repeat_event_study(_repeat_events())
    events = result["events"]
    assert events.groupby("code")["code_event_seq"].max().to_dict() == {"A": 4, "B": 4, "C": 2}
    assert set(events.loc[events["code_event_seq"].gt(1), "event_stage"]) == {"repeat"}
    ladder = result["sample_ladder"].set_index("min_complete20_per_code")
    assert ladder.loc[3, "codes"] == 2
    assert ladder.loc[3, "codes_cross_2_years"] == 2
    assert ladder.loc[5, "codes"] == 0
    pairs = result["split_half"].set_index("code")
    assert pairs.loc["A", "early_excess20_median"] == pytest.approx(0.15)
    assert pairs.loc["A", "late_excess20_median"] == pytest.approx(-0.15)
    assert not pairs.loc["A", "same_excess_sign"]
    assert pairs.loc["B", "same_excess_sign"]
    assert result["summary"]["paired_codes"] == 2
    assert result["summary"]["excess_spearman"] == pytest.approx(-1.0)
    assert not result["summary"]["sample_gate_30_codes"]
    stages = result["stages"].set_index("event_stage")
    assert stages.loc["first", "complete20"] == 3
    assert stages.loc["repeat", "complete20"] == 7
    assert result["stocks"].set_index("code").loc["A", "actual_positions"] == 1


def test_actual_trade_sequence_is_per_code_and_chronological():
    positions = pd.DataFrame({
        "code": ["B", "A", "B"], "entry_date": pd.to_datetime(["2024-02-02", "2024-01-02", "2024-01-03"]),
        "position_id": [2, 1, 3],
    })
    result = add_actual_trade_sequence(positions)
    assert result.set_index("position_id")["actual_trade_seq"].to_dict() == {1: 1, 2: 2, 3: 1}



def test_vacancy_fill_respects_industry_cap_after_retention():
    dates, codes, score, eligible, industry = _pool_frames(130)
    industry.loc[:] = ["一", "一", "二", "三"]
    months = sorted(dates.to_period("M").unique())
    first, second, third = [dates[dates.to_period("M") == month][0] for month in months[:3]]
    score.loc[first, codes] = [0.9, 0.8, 0.7, 0.6]
    score.loc[second:, codes] = [0.1, 1.0, 0.2, 0.9]
    score.loc[third:, codes] = [0.1, 1.0, 0.2, 0.8]
    eligible.loc[third:, "C"] = False
    result = build_retention_pool(eligible, score, industry, pool_size=2, max_per_industry=1)
    members = result.monthly_members
    assert set(members.loc[members["rebalance_date"].eq(first), "code"]) == {"A", "C"}
    assert set(members.loc[members["rebalance_date"].eq(second), "code"]) == {"A", "C"}
    third_members = members.loc[members["rebalance_date"].eq(third)]
    assert set(third_members["code"]) == {"A", "D"}
    assert third_members.set_index("code").loc["D", "entry_type"] == "vacancy_fill"
    assert members.groupby(["rebalance_date", "industry"]).size().max() == 1



def test_position_report_contains_entry_evidence_and_balanced_table():
    from strategies.cn_a_core_persistence.reporting import _position_lines
    positions = pd.DataFrame([{
        "code": "000001", "actual_trade_seq": 2, "industry": "银行",
        "signal_date": pd.Timestamp("2024-01-02"), "entry_date": pd.Timestamp("2024-01-03"),
        "entry_open": 10.0, "pool_asof": pd.Timestamp("2024-01-01"), "pool_rank": 3,
        "stable_score": 0.8, "return20": 0.1, "bias20": 0.05, "vol10_before": 0.01,
        "vol60_before": 0.02, "amount_ratio": 1.5, "exit_date": pd.Timestamp("2024-02-01"),
        "exit_reasons": "sma5_x_sma20|sma5_x_sma120", "holding_days": 20,
        "mfe_price": 0.08, "mae_price": -0.03, "net_ret": 0.04, "net_pnl": 1000.0, "status": "closed",
    }])
    lines = _position_lines(positions)
    assert all(line.count("|") == 21 for line in lines)
    assert "0.50" in lines[2] and "1.50" in lines[2]
    assert "sma5_x_sma20 / sma5_x_sma120" in lines[2]
