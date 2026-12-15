"""A 股上升趋势 v9：v3 原退出与浮盈峰值回撤保护。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from strategies.cn_a_uptrend_v3.data import CACHE_NAME
from strategies.cn_a_uptrend_v3.features import FeaturePanel
from strategies.cn_a_uptrend_v9.backtest import RuleParams, run_backtest


def _frames(codes: list[str], n: int = 10, prices: dict[str, list[float]] | None = None):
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


def _features(close, mask, *, entries=None, crosses=None):
    timing = pd.DataFrame(False, index=close.index, columns=close.columns)
    for code, day in (entries or {code: 0 for code in close.columns}).items():
        timing.loc[close.index[day], code] = True
    momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    volatility = pd.DataFrame(0.2, index=close.index, columns=close.columns)
    trend_r2 = pd.DataFrame(0.8, index=close.index, columns=close.columns)
    smooth = pd.DataFrame(True, index=close.index, columns=close.columns)
    bias = pd.DataFrame(0.1, index=close.index, columns=close.columns)
    cross_frames = {
        window: (crosses or {}).get(window, pd.DataFrame(False, index=close.index, columns=close.columns))
        for window in (20, 60, 120)
    }
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    long_mas = {window: pd.DataFrame(90.0, index=close.index, columns=close.columns)
                for window in (20, 60, 120)}
    base = V2FeaturePanel(timing, timing.copy(), momentum, bias, pd.DataFrame(False, index=close.index, columns=close.columns),
                          cross_frames, short, long_mas)
    return FeaturePanel(base, timing, volatility, trend_r2, smooth, momentum)


def _params(k: int = 1) -> RuleParams:
    return RuleParams(k=k, initial_cash=300_000, max_per_industry=min(2, k))


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i}" for i, code in enumerate(close.columns)}, name="industry")


def test_without_activation_v9_is_exactly_v3_staged_exit() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 12)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    for window, day in ((20, 2), (60, 4), (120, 6)):
        crosses[window].loc[close.index[day], "A"] = True
    features = _features(close, mask, crosses=crosses)
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(), suspension=suspension, features=features)
    baseline = run_v3_backtest(
        close, op, pc, mask, industry, V3RuleParams(k=1, initial_cash=300_000, max_per_industry=1),
        suspension=suspension, features=features,
    )
    assert not result.exit_signals["signal_type"].eq("profit_trailing").any()
    np.testing.assert_allclose(result.reductions["exit_fraction"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
    pd.testing.assert_frame_equal(result.daily, baseline.daily)
    pd.testing.assert_frame_equal(result.reductions, baseline.reductions)
    pd.testing.assert_frame_equal(result.positions, baseline.positions)


def test_activation_is_inclusive_and_peak_only_moves_up() -> None:
    prices = {
        "A": [100, 100, 109, 100, 100, 100, 100, 100, 100],
        "B": [100, 100, 110, 101.2, 101.2, 101.2, 101.2, 101.2, 101.2],
        "C": [100, 100, 110, 105, 120, 110.4, 110.4, 110.4, 110.4],
    }
    close, op, pc, mask, suspension = _frames(["A", "B", "C"], 9, prices)
    features = _features(close, mask, entries={"A": 0, "B": 0, "C": 0})
    result = run_backtest(close, op, pc, mask, _industry(close), _params(k=3),
                          suspension=suspension, features=features)
    trailing = result.exit_signals.loc[result.exit_signals["signal_type"].eq("profit_trailing")]
    assert len(trailing) == 2 and set(trailing["code"]) == {"B", "C"}
    signals = trailing.set_index("code")
    assert signals.loc["B", "signal_date"] == close.index[3]
    assert signals.loc["B", "reference_price"] == pytest.approx(110)
    assert signals.loc["B", "trigger_price"] == pytest.approx(101.2)
    assert signals.loc["C", "signal_date"] == close.index[5]
    assert signals.loc["C", "reference_price"] == pytest.approx(120)
    assert signals.loc["C", "trigger_price"] == pytest.approx(110.4)
    reductions = result.reductions.set_index("code")
    assert reductions.loc["B", "exit_date"] == close.index[4]
    assert reductions.loc["C", "exit_date"] == close.index[6]
    assert result.reductions["exit_reason"].eq("profit_trailing_10pct_8pct").all()
    assert result.positions.set_index("code").loc["A", "status"] == "open"


def test_trailing_after_first_reduction_sells_only_remaining_two_thirds() -> None:
    prices = {"A": [100, 100, 110, 105, 101.2, 101.2, 101.2, 101.2]}
    close, op, pc, mask, suspension = _frames(["A"], 8, prices)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    crosses[20].loc[close.index[2], "A"] = True
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    np.testing.assert_allclose(result.reductions["exit_fraction"], [1 / 3, 2 / 3], atol=1e-12)
    np.testing.assert_allclose(result.reductions["remaining_fraction"], [2 / 3, 0], atol=1e-12)
    assert result.reductions["exit_stage"].tolist() == [1, 4]
    assert result.reductions.iloc[-1]["exit_units"] == pytest.approx(
        result.positions.iloc[0]["entry_units"] * 2 / 3)


def test_same_day_sma_and_trailing_signals_merge_without_double_selling() -> None:
    prices = {"A": [100, 100, 110, 105, 101.2, 101.2, 101.2, 101.2]}
    close, op, pc, mask, suspension = _frames(["A"], 8, prices)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    crosses[20].loc[close.index[2], "A"] = True
    crosses[60].loc[close.index[4], "A"] = True
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    final = result.reductions.iloc[-1]
    assert final["exit_stages"] == "2|4"
    assert final["exit_reason"] == "sma5_x_sma60|profit_trailing_10pct_8pct"
    assert final["exit_stage"] == 4 and final["remaining_fraction"] == 0
    assert result.reductions["exit_units"].sum() == pytest.approx(result.positions.iloc[0]["entry_units"])
    filled = result.exit_signals.loc[result.exit_signals["stage"].isin([2, 4])]
    assert filled["status"].eq("filled").all() and filled["execution_date"].nunique() == 1


def test_blocked_trailing_exit_retries_and_does_not_release_slot() -> None:
    prices = {"A": [100, 100, 110, 101.2, 101.2, 101.2, 101.2, 101.2]}
    close, op, pc, mask, suspension = _frames(["A", "B"], 8, prices)
    op.loc[close.index[4], "A"] = 90.0
    op.loc[close.index[5], "A"] = 90.0
    pc.loc[close.index[5], "A"] = 90.0
    features = _features(close, mask, entries={"A": 0, "B": 3})
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["A"]
    reduction = result.reductions.iloc[0]
    assert reduction["exit_signal_date"] == close.index[3]
    assert reduction["exit_date"] == close.index[5] and reduction["exit_delay_days"] == 1
    order_b = result.selections.loc[result.selections["code"].eq("B")].iloc[0]
    assert order_b["status"] == "skipped" and order_b["note"] == "no_slot_exit_blocked"
    assert result.daily.loc[close.index[4], "n"] == 1


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="浮盈激活"):
        RuleParams(profit_trailing_activation=0)
    with pytest.raises(ValueError, match="峰值回撤"):
        RuleParams(profit_trailing_drawdown=1)


def test_cli_report_and_position_analysis_end_to_end(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v9 import main

    dates = pd.bdate_range("2023-01-02", periods=240)
    codes = ["600000", "600001", "000001", "000002", "300001", "300002"]
    close = pd.DataFrame({code: np.arange(len(dates), dtype=float) + 100 + i
                          for i, code in enumerate(codes)}, index=dates)
    for code in codes:
        close.loc[dates[190]:, code] = close[code].iloc[189] * 0.92
    mask = pd.DataFrame(True, index=dates, columns=codes)
    mask.loc[dates[190]:, :] = False
    panels = {
        "close": close, "open": close.copy(), "pre_close": close.shift(1).fillna(close.iloc[0]),
        "suspension": pd.DataFrame(0, index=dates, columns=codes), "universe": mask,
    }
    for name, frame in panels.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    industry = pd.DataFrame({
        "code": codes, "industry_code": [f"80{i:04d}" for i in range(6)],
        "industry_name": ["电子", "电子", "银行", "银行", "医药生物", "医药生物"],
        "snapshot_date": [pd.Timestamp("2026-09-23")] * len(codes),
    })
    industry.to_parquet(tmp_path / CACHE_NAME, index=False)
    report = tmp_path / "report.md"
    assert main(["--cache", str(tmp_path), "--start", str(dates[150].date()),
                 "--end", str(dates[220].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["trailing_signals"] == 6 and summary["trailing_reductions"] == 6
    assert summary["v9"]["closed_positions"] == 6 and summary["open_positions"] == 0
    assert summary["rules"]["profit_trailing_activation"] == 0.10
    assert summary["rules"]["profit_trailing_drawdown"] == 0.08
    assert "v3 基线与浮盈回撤保护" in text and "stage=4" in text
    assert len(list((tmp_path / "report").glob("*.csv"))) == 19
    assert len(summary["artifacts"]["charts"]) == 7
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000

    from strategies.cn_a_uptrend_v9.position_analysis import write_position_analysis

    analysis_output = tmp_path / "position_analysis.md"
    analysis = write_position_analysis(tmp_path / "report", close, analysis_output)
    assert len(analysis.positions) == 6 and len(analysis.reductions) == 6
    assert analysis.positions["trailing_signal_date"].notna().all()
    assert analysis.positions["trailing_peak_close"].notna().all()
    assert analysis.positions["entry_basis"].str.contains("v9 沿用 v3").all()
    assert analysis.reductions["exit_basis"].str.contains("浮盈回撤").all()
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "浮盈回撤保护核验" in analysis_text and "每笔持仓的买入依据与卖出时间线" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v9.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v9.csv").exists()
