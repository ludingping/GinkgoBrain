"""A 股上升趋势 v2：全部使用合成行情验证过滤、分级退出与完整账务。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_trend_base.costs import buy_cost, sell_cost
from strategies.cn_a_uptrend_v2.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v2.features import FeaturePanel, build_features, crossed_below
from strategies.cn_a_uptrend_v2.metrics import position_stats, summarize_result
from strategies.cn_a_uptrend_v2.reporting import build_detail_sections, write_report_assets


def _frames(codes: list[str], n: int = 12, prices: dict[str, list[float]] | None = None):
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame(100.0, index=dates, columns=codes)
    if prices:
        for code, values in prices.items():
            close[code] = values
    open_px = close.copy()
    pre_close = close.shift(1).fillna(close.iloc[0])
    mask = pd.DataFrame(True, index=dates, columns=codes)
    suspension = pd.DataFrame(0, index=dates, columns=codes)
    return close, open_px, pre_close, mask, suspension


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, candidates=None, trend_candidates=None,
              momentum=None, crosses=None, bias: float = 0.1):
    if candidates is None:
        candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    if trend_candidates is None:
        trend_candidates = candidates.copy()
    if momentum is None:
        momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    bias_frame = pd.DataFrame(bias, index=close.index, columns=close.columns)
    overheated = trend_candidates & ~candidates
    if crosses is None:
        crosses = {}
    cross_frames = {
        window: crosses.get(window, pd.DataFrame(False, index=close.index, columns=close.columns))
        for window in (20, 60, 120)
    }
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    long_mas = {window: pd.DataFrame(100.0, index=close.index, columns=close.columns)
                for window in (20, 60, 120)}
    return FeaturePanel(candidates, trend_candidates, momentum, bias_frame, overheated,
                        cross_frames, short, long_mas)


def _params(k: int = 1, cash: float = 300_000.0) -> RuleParams:
    return RuleParams(k=k, initial_cash=cash)


def _cross(close: pd.DataFrame, crosses: dict[int, pd.DataFrame], window: int, day: int, code: str) -> None:
    crosses[window].loc[close.index[day], code] = True


def _staged_result(n: int = 12):
    close, op, pc, mask, suspension = _frames(["A"], n)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    for window, day in ((20, 2), (60, 4), (120, 6)):
        _cross(close, crosses, window, day, "A")
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    features = _features(close, mask, candidates=candidates, crosses=crosses)
    return run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)


def test_bias_filter_is_applied_before_momentum_ranking() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"], 5)
    trend = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates = pd.DataFrame({"A": False, "B": True}, index=close.index)
    momentum = pd.DataFrame({"A": 2.0, "B": 1.0}, index=close.index)
    features = _features(close, mask, candidates=candidates, trend_candidates=trend, momentum=momentum)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    first = result.selections.iloc[0]
    assert first["code"] == "B" and first["rank"] == 1
    excluded = result.overheated_exclusions.iloc[0]
    assert excluded["code"] == "A" and excluded["base_rank"] == 1
    assert excluded["reason"] == "overheated"
    assert result.selection_stats.iloc[0]["overheated_excluded"] == 1
    assert result.selection_stats.iloc[0]["eligible_candidates"] == 1


def test_real_features_use_exact_bias_threshold_and_cross_math() -> None:
    dates = pd.bdate_range("2023-01-02", periods=160)
    close = pd.DataFrame({"A": 100 * np.exp(np.linspace(0, 2.5, len(dates)))}, index=dates)
    mask = pd.DataFrame(True, index=close.index, columns=close.columns)
    baseline = build_features(close, mask, max_bias=10.0)
    assert bool(baseline.trend_candidates["A"].iloc[-1])
    threshold = float(baseline.bias["A"].iloc[-1])
    assert threshold > 0.60
    at_threshold = build_features(close, mask, max_bias=threshold)
    above_threshold = build_features(close, mask, max_bias=threshold - 1e-10)
    assert not bool(at_threshold.overheated["A"].iloc[-1])
    assert bool(at_threshold.candidates["A"].iloc[-1])
    assert bool(above_threshold.overheated["A"].iloc[-1])
    assert not bool(above_threshold.candidates["A"].iloc[-1])

    short = pd.DataFrame({"A": [3.0, 3.0, 1.5, 1.0, 2.0, 1.0, np.nan]})
    long = pd.DataFrame({"A": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]})
    cross = crossed_below(short, long)["A"]
    assert cross.tolist()[:2] == [pd.NA, False]
    assert bool(cross.iloc[2]) and not bool(cross.iloc[3])
    assert not bool(cross.iloc[4]) and bool(cross.iloc[5]) and cross.iloc[6] is pd.NA


def test_ten_slots_and_stable_momentum_order() -> None:
    codes = [f"C{i:02d}" for i in range(12)]
    close, op, pc, mask, suspension = _frames(codes, 5)
    momentum = pd.DataFrame({code: float(i) for i, code in enumerate(codes)}, index=close.index)
    features = _features(close, mask, momentum=momentum)
    result = run_backtest(close, op, pc, mask, _params(k=10), suspension=suspension, features=features)
    first = result.selections.loc[result.selections["signal_date"].eq(close.index[0])]
    assert first["code"].tolist() == list(reversed(codes))[0:10]
    assert len(result.positions) == 10
    assert result.daily["n"].max() == 10
    assert result.daily["n"].iloc[-1] == 10
    assert result.weights.gt(0).sum(axis=1).max() == 10


def test_three_stages_sell_original_thirds_and_reconcile_accounting() -> None:
    result = _staged_result()
    reductions = result.reductions
    assert reductions["exit_date"].tolist() == [result.daily.index[3], result.daily.index[5], result.daily.index[7]]
    np.testing.assert_allclose(reductions["exit_fraction"], [1 / 3, 1 / 3, 1 / 3])
    np.testing.assert_allclose(reductions["remaining_fraction"], [2 / 3, 1 / 3, 0], atol=1e-12)
    assert reductions["exit_units"].sum() == pytest.approx(reductions["entry_units"].iloc[0])
    assert reductions["allocated_entry_value"].sum() == pytest.approx(reductions["entry_value"].iloc[0])
    assert reductions["allocated_entry_cost"].sum() == pytest.approx(reductions["entry_cost"].iloc[0])
    position = result.positions.iloc[0]
    assert position["status"] == "closed" and position["reductions"] == 3
    assert position["net_pnl"] == pytest.approx(reductions["net_pnl"].sum())
    assert position["net_ret"] == pytest.approx(position["net_pnl"] / (position["entry_value"] + position["entry_cost"]))
    assert result.daily["cash"].iloc[-1] == 1.0
    assert result.daily["cash_value"].min() >= 0
    np.testing.assert_allclose(result.daily["ret_net"], result.daily["ret_gross"] - result.daily["cost"])
    np.testing.assert_allclose(result.weights.sum(axis=1) + result.daily["cash"], 1.0)
    np.testing.assert_allclose(result.daily["daily_pnl"].sum(), result.daily["equity"].iloc[-1] - 300_000)
    stats = position_stats(result.positions)
    assert stats["closed_positions"] == 1 and stats["win_rate"] == 0.0
    assert summarize_result(result.daily, result.positions)["closed_positions"] == 1


def test_same_stage_does_not_repeat_and_new_position_resets_stages() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 10)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    for day in (2, 3, 4):
        _cross(close, crosses, 20, day, "A")
    features = _features(close, mask, crosses=crosses)
    once = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    assert len(once.reductions) == 1 and len(once.exit_signals) == 1
    assert once.positions.iloc[0]["remaining_fraction"] == pytest.approx(2 / 3)

    crosses[20].loc[:, "A"] = False
    _cross(close, crosses, 20, 2, "A")
    _cross(close, crosses, 120, 4, "A")
    _cross(close, crosses, 20, 7, "A")
    features = _features(close, mask, crosses=crosses)
    reset = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    assert len(reset.positions) == 2
    assert len(reset.reductions) == 3
    assert reset.positions.iloc[0]["status"] == "closed"
    assert reset.positions.iloc[1]["remaining_fraction"] == pytest.approx(2 / 3)
    assert reset.exit_signals.groupby("position_id").size().tolist() == [2, 1]


def test_simultaneous_stages_are_merged_with_all_reasons() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 8)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 20, 2, "A")
    _cross(close, crosses, 60, 2, "A")
    _cross(close, crosses, 120, 4, "A")
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    first, last = result.reductions.itertuples()
    assert first.exit_fraction == pytest.approx(2 / 3)
    assert first.exit_stages == "1|2"
    assert first.exit_reason == "sma5_x_sma20|sma5_x_sma60"
    assert first.exit_signal_dates == f"{close.index[2].date()}|{close.index[2].date()}"
    assert last.exit_fraction == pytest.approx(1 / 3) and last.remaining_fraction == 0
    assert result.positions.iloc[0]["reductions"] == 2


def test_blocked_exit_accumulates_next_stage_without_duplicate_sale() -> None:
    close, op, pc, mask, suspension = _frames(["600000"], 8)
    op.loc[close.index[3], "600000"] = 90.0
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 20, 2, "600000")
    _cross(close, crosses, 60, 3, "600000")
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    reduction = result.reductions.iloc[0]
    assert len(result.reductions) == 1
    assert reduction["exit_date"] == close.index[4]
    assert reduction["exit_signal_date"] == close.index[2]
    assert reduction["exit_delay_days"] == 1
    assert reduction["exit_fraction"] == pytest.approx(2 / 3)
    assert reduction["exit_stages"] == "1|2"
    assert result.exit_signals["delay_days"].tolist() == [1, 0]
    assert result.positions.iloc[0]["remaining_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("block,note", [("limit_up", "limit_up"), ("suspension", "suspension"),
                                        ("missing_open", "missing_open")])
def test_unbuyable_entry_stays_cash(block: str, note: str) -> None:
    close, op, pc, mask, suspension = _frames(["A"], 6)
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    if block == "limit_up":
        op.loc[close.index[1], "A"] = 110.0
    elif block == "suspension":
        suspension.loc[close.index[1], "A"] = 1
    else:
        op.loc[close.index[1], "A"] = np.nan
    features = _features(close, mask, candidates=candidates)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    assert result.positions.empty and result.reductions.empty
    assert result.selections.iloc[0]["status"] == "skipped"
    assert result.selections.iloc[0]["note"] == note
    assert result.daily["cash"].eq(1.0).all() and result.daily["turnover"].eq(0.0).all()


def test_only_full_exit_releases_slot_and_refills_next_open() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"], 8)
    momentum = pd.DataFrame({"A": 2.0, "B": 1.0}, index=close.index)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 20, 2, "A")
    _cross(close, crosses, 120, 4, "A")
    features = _features(close, mask, momentum=momentum, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    b_entries = result.selections.loc[result.selections["code"].eq("B")]
    assert b_entries.iloc[0]["signal_date"] == close.index[4]
    assert b_entries.iloc[0]["entry_date"] == close.index[5]
    assert result.positions.set_index("code").loc["A", "status"] == "closed"
    assert result.positions.set_index("code").loc["B", "status"] == "open"
    assert result.weights.loc[close.index[5], "A"] == 0
    assert result.weights.loc[close.index[5], "B"] > 0
    assert result.daily["n"].max() == 1


def test_blocked_full_exit_does_not_overfill_slot() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"], 8)
    momentum = pd.DataFrame({"A": 2.0, "B": 1.0}, index=close.index)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 120, 4, "A")
    op.loc[close.index[5], "A"] = 90.0
    features = _features(close, mask, momentum=momentum, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    b_entries = result.selections.loc[result.selections["code"].eq("B")]
    assert b_entries.iloc[0]["status"] == "skipped"
    assert b_entries.iloc[0]["note"] == "no_slot_exit_blocked"
    assert result.weights.loc[close.index[5], "A"] > 0
    assert result.weights.loc[close.index[5], "B"] == 0
    assert b_entries.iloc[1]["entry_date"] == close.index[6]
    assert result.daily["n"].max() == 1


def test_open_position_mark_and_realized_pnl_reconcile() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 7, {"A": [100, 100, 100, 110, 110, 120, 120]})
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 20, 2, "A")
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _params(), suspension=suspension, features=features)
    position = result.positions.iloc[0]
    reduction = result.reductions.iloc[0]
    assert position["status"] == "open" and position["remaining_fraction"] == pytest.approx(2 / 3)
    assert position["market_value"] == pytest.approx(position["entry_units"] * 2 / 3 * 120)
    expected_unrealized = position["market_value"] - position["remaining_fraction"] * (
        position["entry_value"] + position["entry_cost"])
    assert position["unrealized_pnl"] == pytest.approx(expected_unrealized)
    assert position["net_pnl"] == pytest.approx(reduction["net_pnl"] + expected_unrealized)
    assert position["market_value"] == pytest.approx(result.weights["A"].iloc[-1] * result.daily["equity"].iloc[-1])
    assert position_stats(result.positions)["closed_positions"] == 0


def test_detailed_report_files_match_partial_exit_logs(tmp_path) -> None:
    result = _staged_result()
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 300_000)
    text = build_detail_sections(result, assets, 300_000)
    assert "全部减仓成交（3 条）" in text and "全部完整持仓（1 条，含未平仓）" in text
    assert "全部退出信号（3 条）" in text and "过热排除明细" in text
    reductions = pd.read_csv(tmp_path / "reductions_v2.csv")
    positions = pd.read_csv(tmp_path / "positions_v2.csv")
    signals = pd.read_csv(tmp_path / "exit_signals_v2.csv")
    daily = pd.read_csv(tmp_path / "daily_v2.csv")
    assert len(reductions) == len(result.reductions) == 3
    assert len(positions) == len(result.positions) == 1
    assert len(signals) == len(result.exit_signals) == 3
    assert len(daily) == len(result.daily)
    assert reductions["net_pnl"].sum() == pytest.approx(positions["net_pnl"].iloc[0])
    assert daily["equity"].iloc[-1] == pytest.approx(result.daily["equity"].iloc[-1])
    assert daily["cost_value"].sum() == pytest.approx(result.daily["cost_value"].sum())
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_cli_end_to_end_without_high_low_cache(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v2 import main

    dates = pd.bdate_range("2023-01-02", periods=240)
    codes = ["600000", "600001", "000001", "000002"]
    close = pd.DataFrame({code: np.arange(len(dates), dtype=float) + 100 + i
                          for i, code in enumerate(codes)}, index=dates)
    panels = {
        "close": close, "open": close.copy(), "pre_close": close.shift(1).fillna(close.iloc[0]),
        "suspension": pd.DataFrame(0, index=dates, columns=codes),
        "universe": pd.DataFrame(True, index=dates, columns=codes),
    }
    for name, frame in panels.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    report = tmp_path / "report.md"
    assert main(["--cache", str(tmp_path), "--start", str(dates[150].date()),
                 "--end", str(dates[220].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert "开发期回测" in text and "全部减仓成交" in text and "全部完整持仓" in text
    assert summary["trading_days"] == 71 and summary["rules"]["k"] == 10
    assert summary["rules"]["exit_windows"] == [20, 60, 120]
    assert summary["first_selections"]
    assert summary["v2"]["total_return"] > 0
    assert "closed_trades" not in summary["v2"]
    monthly_values = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")["v2"]
    nonzero_month = monthly_values.loc[monthly_values.abs().gt(1e-8)].iloc[0]
    assert f"{nonzero_month:+.2%}" in text
    assert not (tmp_path / "high.parquet").exists() and not (tmp_path / "low.parquet").exists()
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000
    for filename in ("daily_v2", "reductions_v2", "positions_v2", "open_positions_v2", "selections_v2",
                     "exit_signals_v2", "overheated_exclusions_v2", "selection_stats_v2", "stock_stats_v2",
                     "exit_stats_v2", "daily_BM", "monthly_returns", "yearly_returns"):
        assert (tmp_path / "report" / f"{filename}.csv").exists()
