"""核心观察池、精选入场和路径标签的因果时序与端到端测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_core_watchlist.backtest import adapt_features, run_window
from strategies.cn_a_core_watchlist.features import build_core_features, build_monthly_pool
from strategies.cn_a_core_watchlist.study import add_path_labels, summarize_events
from strategies.cn_a_uptrend_v3.backtest import RuleParams
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features


def test_monthly_pool_is_fixed_between_rebalances_and_enforces_industry_cap():
    dates = pd.bdate_range("2024-01-01", periods=65)
    codes = ["A", "B", "C", "D", "E"]
    score = pd.DataFrame([np.arange(5, 0, -1)] * len(dates), index=dates, columns=codes, dtype=float)
    eligible = pd.DataFrame(True, index=dates, columns=codes)
    industry = pd.Series({"A": "一", "B": "一", "C": "二", "D": "二", "E": "三"})
    pool, rank, asof, members, stats = build_monthly_pool(
        eligible, score, industry, pool_size=3, max_per_industry=1)
    first_month = dates[dates.to_period("M") == dates[0].to_period("M")]
    assert pool.loc[first_month].sum(axis=1).eq(3).all()
    assert pool.loc[first_month, ["A", "C", "E"]].all().all()
    assert not pool.loc[first_month, ["B", "D"]].any().any()
    assert rank.loc[first_month[-1], ["A", "C", "E"]].tolist() == [1, 2, 3]
    assert asof.loc[first_month[-1]] == first_month[0]
    assert stats["max_per_industry_actual"].max() == 1
    assert members.groupby("rebalance_date").size().eq(3).all()


def _realistic_frames(periods=320):
    dates = pd.bdate_range("2023-01-02", periods=periods)
    a = np.empty(periods)
    a[:260] = 10.0 + 0.02 * np.arange(min(260, periods))
    if periods > 260:
        flat_end = min(300, periods)
        a[260:flat_end] = a[259] + np.where(np.arange(flat_end - 260) % 2 == 0, -0.001, 0.001)
        if periods > 300:
            a[300] = a[299] + 0.30
            a[301:] = a[300] + 0.01 * np.arange(1, periods - 300)
    b = 20.0 * np.power(1.0002, np.arange(periods))
    close = pd.DataFrame({"000001": a, "000002": b}, index=dates)
    amount = pd.DataFrame(100_000_000.0, index=dates, columns=close.columns)
    amount["000002"] = 200_000_000.0
    if periods > 300:
        amount.loc[dates[300], "000001"] = 150_000_000.0
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    bm = pd.DataFrame({"idx_gross": np.power(1.0001, np.arange(periods))}, index=dates)
    industry = pd.Series({"000001": "电子", "000002": "银行"})
    return close, amount, mask, bm, industry


def test_features_are_causal_and_breakout_uses_prior_close_and_prior_contraction():
    close, amount, mask, bm, industry = _realistic_frames()
    features = build_core_features(close, amount, mask, bm, industry, pool_size=2, max_pool_industry=1)
    signal_i = 300
    signal_date = close.index[signal_i]
    assert bool(features.first_breakout.loc[signal_date, "000001"])
    assert bool(features.contraction_pass.loc[signal_date, "000001"])
    assert bool(features.setup.loc[signal_date, "000001"])
    assert features.previous_high20.loc[signal_date, "000001"] == pytest.approx(
        close["000001"].iloc[signal_i - 20:signal_i].max())
    expected_vol10 = close.ffill().pct_change(fill_method=None)["000001"].iloc[
        signal_i - 10:signal_i].std()
    assert features.vol10_before.loc[signal_date, "000001"] == pytest.approx(expected_vol10, rel=1e-5)
    expected_rebalance = close.index[close.index.to_period("M") == signal_date.to_period("M")][0]
    assert features.pool_asof.loc[signal_date] == expected_rebalance

    changed = close.copy()
    changed.iloc[signal_i + 1:, :] *= 4.0
    changed_features = build_core_features(changed, amount, mask, bm, industry, pool_size=2, max_pool_industry=1)
    for name in ("stable_score", "pool", "setup", "core_setup", "first_breakout"):
        pd.testing.assert_frame_equal(
            getattr(features, name).iloc[:signal_i + 1], getattr(changed_features, name).iloc[:signal_i + 1])


def test_core_setup_backtest_connects_entry_evidence_and_respects_concentration():
    close, amount, mask, bm, industry = _realistic_frames()
    core = build_core_features(close, amount, mask, bm, industry, pool_size=2, max_pool_industry=1)
    v3 = build_v3_features(close, mask)
    features = adapt_features(v3.base, core, core.core_setup)
    pre_close = close.shift(1).fillna(close)
    suspension = pd.DataFrame(0, index=close.index, columns=close.columns)
    result = run_window(
        close, close, pre_close, mask, suspension, industry, features,
        RuleParams(k=5, max_per_industry=1), start="2024-02-01", end=close.index[-1],
        core=core, entry_mode="core_setup")
    assert not result.positions.empty
    assert result.daily["n"].max() <= 5
    assert result.industry_counts.to_numpy().max() <= 1
    position = result.positions.iloc[0]
    assert position["entry_mode"] == "core_setup"
    assert bool(position["pool_member"]) and bool(position["setup_pass"])
    assert bool(position["first_breakout"]) and bool(position["contraction_pass"])
    assert position["signal_close"] == pytest.approx(close.loc[position["signal_date"], position["code"]])
    assert position["entry_date"] > position["signal_date"]

    from strategies.cn_a_core_watchlist.reporting import _position_table, add_position_paths
    enriched = add_position_paths(result.positions, result.reductions, close)
    enriched.loc[:, "exit_reasons"] = "sma5_x_sma20|sma5_x_sma120"
    table = _position_table(enriched)
    assert "sma5_x_sma20 / sma5_x_sma120" in table[2]
    assert all(line.count("|") == 20 for line in table)


def test_path_labels_identify_first_barrier_and_ignore_incomplete_paths():
    dates = pd.bdate_range("2024-01-01", periods=21)
    close = pd.DataFrame(10.0, index=dates, columns=["A", "B", "C", "D"])
    close.loc[dates[2], "A"] = 10.6
    close.loc[dates[4], "A"] = 9.4
    close.loc[dates[3], "B"] = 9.4
    close.loc[dates[5], "B"] = 10.6
    events = pd.DataFrame({
        "signal_i": [0, 0, 0, 19], "code_i": [0, 1, 2, 3],
        "signal_date": [dates[0], dates[0], dates[0], dates[19]],
        "code": ["A", "B", "C", "D"], "entry_open": [10.0] * 4,
        "actual_entry": [True, False, False, False],
    })
    from strategies.cn_a_uptrend_v3.continuation_study import add_forward_outcomes
    open_px = pd.DataFrame(10.0, index=dates, columns=close.columns)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    events, _ = add_forward_outcomes(events, close, open_px, mask)
    out = add_path_labels(events, close)
    assert out["path_outcome20"].tolist()[:3] == ["up_first", "down_first", "neither"]
    assert out.loc[0, "first_up20_date"] == dates[2]
    assert out.loc[1, "first_down20_date"] == dates[3]
    assert not bool(out.loc[3, "path_complete20"])
    assert pd.isna(out.loc[3, "path_outcome20"])
    summary = summarize_events(out).iloc[0]
    assert summary["events"] == 4 and summary["path_complete20"] == 3
    assert summary["path_up_first_rate"] == pytest.approx(1 / 3)
    assert summary["actual_entries"] == 1


def test_empty_path_events_have_stable_schema():
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, 10.0]}, index=dates)
    out = add_path_labels(pd.DataFrame(), close)
    assert out.empty and "path_success20" in out
    assert summarize_events(out).iloc[0]["events"] == 0
