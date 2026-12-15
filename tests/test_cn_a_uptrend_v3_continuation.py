"""v3 候选事件研究的时间对齐、可交易性、去重与统计口径。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v3.continuation_study import (
    add_forward_outcomes,
    build_industry_environment,
    build_market_environment,
    enrich_events,
    mark_actual_entries,
    select_candidate_events,
    summarize_groups,
)


def _selection_frames():
    dates = pd.bdate_range("2024-01-01", periods=7)
    codes = ["A", "B", "C", "D"]
    close = pd.DataFrame(10.0, index=dates, columns=codes)
    open_px = close.copy()
    pre_close = close.copy()
    mask = pd.DataFrame(True, index=dates, columns=codes)
    suspension = pd.DataFrame(0, index=dates, columns=codes)
    eligible = pd.DataFrame(False, index=dates, columns=codes)
    eligible.loc[:, "A"] = True
    eligible.loc[dates[0], ["B", "C", "D"]] = True
    score = pd.DataFrame({"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, index=dates, columns=codes)
    return close, open_px, pre_close, mask, suspension, eligible, score


def test_candidate_entry_is_next_open_and_only_accepted_events_start_separation():
    close, op, pc, mask, suspension, eligible, score = _selection_frames()
    op.loc[close.index[2], "A"] = 11.0
    op.loc[close.index[1], "C"] = 0.0
    suspension.loc[close.index[1], "D"] = 1
    events, daily = select_candidate_events(
        close, op, pc, mask, suspension, eligible, score,
        start=close.index[0], end=close.index[-1], separation=2,
    )
    assert events.loc[events["code"].eq("A"), "signal_i"].tolist() == [0, 2, 4]
    assert events.loc[events["code"].eq("A"), "entry_date"].tolist() == [
        close.index[1], close.index[3], close.index[5],
    ]
    assert events.loc[events["signal_i"].eq(0), "code"].tolist() == ["A", "B"]
    assert events.loc[events["signal_i"].eq(0), "candidate_rank"].tolist() == [1, 2]
    first = daily.iloc[0]
    assert first["raw_candidates"] == 4 and first["entry_executable"] == 2
    assert first["entry_block_missing_open"] == 1 and first["entry_block_suspension"] == 1
    assert daily.iloc[1]["entry_block_limit_up"] == 1
    assert daily.iloc[1]["events"] == 0
    assert daily.iloc[3]["duplicate20"] == 1
    assert daily.iloc[-1]["raw_candidates"] == 1
    assert daily.iloc[-1]["entry_executable"] == 0


def test_forward_outcomes_use_entry_day_as_first_day_and_same_period_benchmark():
    dates = pd.bdate_range("2024-01-01", periods=6)
    close = pd.DataFrame({
        "A": [10, 12, 8, 11, 14, 13],
        "B": [10, 11, 11, 11, 11, 11],
    }, index=dates, dtype=float)
    op = pd.DataFrame(10.0, index=dates, columns=close.columns)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    events = pd.DataFrame({
        "signal_i": [0, 4], "code_i": [0, 0], "signal_date": [dates[0], dates[4]],
        "entry_open": [10.0, 10.0],
    })
    out, benchmark = add_forward_outcomes(events, close, op, mask, horizons=(2, 3))
    first = out.iloc[0]
    assert first["forward_ret_2"] == pytest.approx(-0.2)
    assert first["mfe_2"] == pytest.approx(0.2)
    assert first["mae_2"] == pytest.approx(-0.2)
    assert first["benchmark_ret_2"] == pytest.approx(-0.05)
    assert first["excess_ret_2"] == pytest.approx(-0.15)
    assert first["forward_ret_3"] == pytest.approx(0.1)
    assert first["mfe_3"] == pytest.approx(0.2)
    assert first["mae_3"] == pytest.approx(-0.2)
    assert np.isnan(out.iloc[1]["forward_ret_2"])
    assert benchmark.loc[dates[0], "benchmark_n_2"] == 2
    assert benchmark.loc[dates[4], "benchmark_n_2"] == 0


def test_continuation_label_requires_positive_excess_and_five_percent_mfe():
    dates = pd.bdate_range("2024-01-01", periods=21)
    close = pd.DataFrame({
        "A": np.linspace(10, 11, len(dates)),
        "B": np.linspace(10, 10.5, len(dates)),
    }, index=dates)
    op = pd.DataFrame(10.0, index=dates, columns=close.columns)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    events = pd.DataFrame({"signal_i": [0], "code_i": [0], "signal_date": [dates[0]], "entry_open": [10.0]})
    out, _ = add_forward_outcomes(events, close, op, mask, horizons=(20,))
    assert out.iloc[0]["forward_ret_20"] == pytest.approx(0.1)
    assert out.iloc[0]["benchmark_ret_20"] == pytest.approx(0.075)
    assert out.iloc[0]["excess_ret_20"] == pytest.approx(0.025)
    assert bool(out.iloc[0]["continuation20"])
    out.loc[0, "mfe_20"] = 0.049
    out["continuation20"] = (
        out["excess_ret_20"].gt(0) & out["mfe_20"].ge(0.05)
    ).astype("boolean")
    assert not bool(out.iloc[0]["continuation20"])


def test_market_gate_uses_gross_index_sma60_and_strict_breadth_threshold():
    dates = pd.bdate_range("2023-01-02", periods=70)
    close = pd.DataFrame({"A": 100.0, "B": 100.0}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    bm = pd.DataFrame({"idx_gross": np.linspace(100, 90, len(dates))}, index=dates)
    market = build_market_environment(close, mask, bm)
    assert market["breadth20"].iloc[-1] == 0
    assert bool(market["weak_market"].iloc[-1])
    flat_bm = pd.DataFrame({"idx_gross": 100.0}, index=dates)
    flat = build_market_environment(close, mask, flat_bm, breadth_threshold=0.0)
    assert flat["breadth20"].iloc[-1] == 0
    assert not bool(flat["weak_market"].iloc[-1])
    assert flat["market_state"].iloc[-1] == "strong"


def test_industry_environment_and_enrichment_preserve_point_in_time_values():
    dates = pd.bdate_range("2023-01-02", periods=30)
    close = pd.DataFrame({
        "A": np.linspace(10, 13, len(dates)),
        "B": np.linspace(10, 11, len(dates)),
        "C": np.linspace(10, 15, len(dates)),
    }, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    industry = pd.Series({"A": "电子", "B": "银行", "C": "银行"})
    env = build_industry_environment(close, mask, industry)
    assert env.return20.loc[dates[-1], "电子"] == pytest.approx(close["A"].iloc[-1] / close["A"].iloc[-21] - 1)
    assert bool(env.above_sma20.loc[dates[-1], "电子"])
    changed = close.copy()
    changed.iloc[26:, :] *= 5
    changed_env = build_industry_environment(changed, mask, industry)
    pd.testing.assert_frame_equal(env.price.iloc[:26], changed_env.price.iloc[:26])

    market = pd.DataFrame({
        "idx_gross": 1.0, "idx_sma60": 1.0, "breadth20": 0.5,
        "weak_market": pd.array([False] * len(dates), dtype="boolean"),
        "market_state": "strong",
    }, index=dates)
    feature = pd.DataFrame(0.2, index=dates, columns=close.columns)
    events = pd.DataFrame({"signal_i": [25, 25], "code_i": [0, 1], "signal_date": [dates[25]] * 2})
    enriched = enrich_events(events, close, {"score": feature}, industry, env, market,
                             close.pct_change(20, fill_method=None))
    assert enriched["industry"].tolist() == ["电子", "银行"]
    assert bool(enriched.iloc[0]["industry_confirmed"])
    assert not bool(enriched.iloc[1]["industry_confirmed"])


def test_actual_entry_merge_and_daily_weighted_summary_ignore_incomplete_outcomes():
    dates = pd.bdate_range("2024-01-01", periods=3)
    events = pd.DataFrame({
        "signal_date": [dates[0], dates[0], dates[1], dates[2]],
        "entry_date": [dates[1], dates[1], dates[2], dates[2]],
        "code": ["000001", "000002", "000003", "000004"],
        "forward_ret_5": [0.1, -0.1, 0.2, np.nan],
        "forward_ret_20": [0.1, -0.1, 0.2, np.nan],
        "forward_ret_60": [0.1, -0.1, 0.2, np.nan],
        "excess_ret_5": [0.1, -0.1, 0.2, np.nan],
        "excess_ret_20": [0.1, -0.1, 0.3, np.nan],
        "benchmark_ret_20": [0.0, 0.0, -0.1, np.nan],
        "excess_ret_60": [0.1, -0.1, 0.3, np.nan],
        "mfe_20": [0.1, 0.1, 0.1, np.nan], "mae_20": [-0.1, -0.1, -0.1, np.nan],
        "entry_gap": [0.0] * 4,
        "continuation20": pd.array([True, False, True, pd.NA], dtype="boolean"),
    })
    positions = pd.DataFrame({
        "signal_date": [dates[0]], "entry_date": [dates[1]], "code": [1], "position_id": ["P1"],
    })
    marked = mark_actual_entries(events, positions)
    assert marked["actual_v3_entry"].tolist() == [True, False, False, False]
    summary = summarize_groups(marked).iloc[0]
    assert summary["events"] == 4 and summary["complete20"] == 3
    assert summary["continuation20_rate"] == pytest.approx(2 / 3)
    assert summary["daily_continuation20"] == pytest.approx(0.75)
    assert summary["daily_excess20"] == pytest.approx(0.15)
    assert summary["actual_v3_entries"] == 1
    assert summarize_groups(marked.iloc[0:0]).empty

    incomplete = marked.copy()
    for column in ("forward_ret_5", "forward_ret_20", "forward_ret_60", "excess_ret_5",
                   "excess_ret_20", "benchmark_ret_20", "excess_ret_60", "mfe_20", "mae_20"):
        incomplete[column] = np.nan
    incomplete["continuation20"] = pd.array([pd.NA] * len(incomplete), dtype="boolean")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        empty_outcomes = summarize_groups(incomplete).iloc[0]
    assert empty_outcomes["complete20"] == 0 and empty_outcomes["complete60"] == 0
    assert np.isnan(empty_outcomes["excess20_mean"]) and np.isnan(empty_outcomes["ret60_median"])


def test_forward_cli_selects_only_fixed_forward_window(monkeypatch, tmp_path):
    from scripts import cn_study_uptrend_v3_continuation as study

    captured = {}
    monkeypatch.setattr(study, "run_study", lambda cache, report, windows: captured.update(
        cache=cache, report=report, windows=windows))
    assert study.main(["--cache", str(tmp_path / "cache"), "--forward"]) == 0
    assert captured["windows"] == study.FORWARD_WINDOWS
    assert captured["cache"] == tmp_path / "cache"
    assert captured["report"].name == "cn_uptrend_v3_continuation_study_forward_20261125.md"
