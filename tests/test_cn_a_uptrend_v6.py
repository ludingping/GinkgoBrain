"""A 股上升趋势 v6：前 20 日减半与之后 SMA5/SMA20 清仓。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v5.features import FeaturePanel as V5FeaturePanel
from strategies.cn_a_uptrend_v6.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v6.features import FeaturePanel


def _frames(codes: list[str], n: int = 30, prices: dict[str, list[float]] | None = None):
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


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, bull_start=None, early_cross=None,
              crosses=None, short=None, long20=None):
    if bull_start is None:
        bull_start = pd.DataFrame(True, index=close.index, columns=close.columns)
    timing = pd.DataFrame(True, index=close.index, columns=close.columns)
    momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    volatility = pd.DataFrame(0.2, index=close.index, columns=close.columns)
    trend_r2 = pd.DataFrame(0.8, index=close.index, columns=close.columns)
    smooth = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates = timing & smooth & bull_start
    bias = pd.DataFrame(0.1, index=close.index, columns=close.columns)
    overheated = pd.DataFrame(False, index=close.index, columns=close.columns)
    crosses = crosses or {}
    cross_frames = {window: crosses.get(window, pd.DataFrame(False, index=close.index, columns=close.columns))
                    for window in (20, 60, 120)}
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns) if short is None else short
    long20 = pd.DataFrame(90.0, index=close.index, columns=close.columns) if long20 is None else long20
    long_mas = {20: long20, 60: long20.copy(), 120: long20.copy()}
    base = V2FeaturePanel(timing, timing.copy(), momentum, bias, overheated, cross_frames, short, long_mas)
    dif = pd.DataFrame(2.0, index=close.index, columns=close.columns)
    dea = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    v5 = V5FeaturePanel(base, candidates, volatility, trend_r2, smooth, momentum.copy(),
                        dif, dea, 2 * (dif - dea), bull_start)
    early_short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    early_long = pd.DataFrame(90.0, index=close.index, columns=close.columns)
    early_cross = (pd.DataFrame(False, index=close.index, columns=close.columns)
                   if early_cross is None else early_cross)
    return FeaturePanel(v5.base, v5.candidates, v5.volatility, v5.trend_r2, v5.smooth, v5.score,
                        v5.dif, v5.dea, v5.macd_hist, v5.macd_bull_start,
                        early_short, early_long, early_cross)


def _params(k: int = 1) -> RuleParams:
    return RuleParams(k=k, initial_cash=300_000.0, max_per_industry=min(2, k), max_daily_entries=min(2, k))


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i}" for i, code in enumerate(close.columns)}, name="industry")


def _entry_start(close: pd.DataFrame, code: str, day: int = 0) -> pd.DataFrame:
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    start.loc[close.index[day], code] = True
    return start


def _set_early_cross(close: pd.DataFrame, features: FeaturePanel, day: int, code: str = "A") -> None:
    features.early_cross.loc[close.index[day], code] = True
    features.early_short_ma.loc[close.index[day], code] = 80.0


def _set_late_cross(close: pd.DataFrame, features: FeaturePanel, day: int, code: str = "A") -> None:
    features.base.crosses[20].loc[close.index[day], code] = True
    features.base.short_ma.loc[close.index[day], code] = 80.0


def test_early_cross_sells_half_then_late_cross_clears_remaining() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    features = _features(close, mask, bull_start=_entry_start(close, "A"))
    _set_early_cross(close, features, 5)
    _set_late_cross(close, features, 24)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    reductions = result.reductions
    assert reductions["exit_fraction"].tolist() == [0.5, 0.5]
    assert reductions["remaining_fraction"].tolist() == [0.5, 0.0]
    assert reductions["exit_stage"].tolist() == [1, 2]
    assert reductions["exit_signal_date"].tolist() == [close.index[5], close.index[24]]
    assert reductions["exit_date"].tolist() == [close.index[6], close.index[25]]
    assert reductions["exit_reason"].tolist() == ["sma10_x_sma50_half", "sma5_x_sma20_after20"]
    early = result.exit_signals.set_index("stage").loc[1]
    assert early["short_window"] == 10 and early["long_window"] == 50
    assert early["previous_short_ma"] == 100 and early["short_ma"] == 80
    assert result.positions.iloc[0]["status"] == "closed"


def test_late_transition_clears_immediately_if_already_below() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    short.loc[close.index[20:22], "A"] = 80.0
    features = _features(close, mask, bull_start=_entry_start(close, "A"), short=short)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    signal = result.exit_signals.iloc[0]
    reduction = result.reductions.iloc[0]
    assert signal["stage"] == 2 and signal["signal_type"] == "sma_state"
    assert signal["signal_date"] == close.index[21]
    assert reduction["exit_date"] == close.index[22]
    assert reduction["exit_fraction"] == 1 and reduction["remaining_fraction"] == 0
    assert reduction["exit_reason"] == "sma5_below_sma20_after20"


def test_late_transition_waits_for_cross_if_not_below() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    features = _features(close, mask, bull_start=_entry_start(close, "A"))
    _set_late_cross(close, features, 24)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert len(result.exit_signals) == 1
    signal = result.exit_signals.iloc[0]
    assert signal["signal_date"] == close.index[24] and signal["signal_type"] == "sma_cross"
    assert result.reductions.iloc[0]["exit_date"] == close.index[25]


def test_early_and_old_v5_crosses_after_or_outside_rules_are_ignored() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns)
               for window in (20, 60, 120)}
    crosses[60].loc[close.index[5], "A"] = True
    crosses[120].loc[close.index[6], "A"] = True
    features = _features(close, mask, bull_start=_entry_start(close, "A"), crosses=crosses)
    _set_early_cross(close, features, 22)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert result.exit_signals.empty and result.reductions.empty
    assert result.positions.iloc[0]["status"] == "open"


def test_blocked_early_half_merges_with_late_full_exit() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    suspension.loc[close.index[6:22], "A"] = 1
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    short.loc[close.index[21], "A"] = 80.0
    features = _features(close, mask, bull_start=_entry_start(close, "A"), short=short)
    _set_early_cross(close, features, 5)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert len(result.exit_signals) == 2 and len(result.reductions) == 1
    reduction = result.reductions.iloc[0]
    assert reduction["exit_stages"] == "1|2" and reduction["exit_stage"] == 2
    assert reduction["exit_reason"] == "sma10_x_sma50_half|sma5_below_sma20_after20"
    assert reduction["exit_date"] == close.index[22] and reduction["exit_fraction"] == 1
    assert result.daily.loc[close.index[21], "n"] == 1
    assert result.daily.loc[close.index[22], "n"] == 0


def test_half_does_not_release_slot_but_full_exit_does() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"])
    start = _entry_start(close, "A")
    start.loc[close.index[6], "B"] = True
    start.loc[close.index[21], "B"] = True
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    short.loc[close.index[21], "A"] = 80.0
    features = _features(close, mask, bull_start=start, short=short)
    _set_early_cross(close, features, 5)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    b_entries = result.selections.loc[result.selections["code"].eq("B")]
    assert b_entries["signal_date"].tolist() == [close.index[21]]
    assert b_entries.iloc[0]["entry_date"] == close.index[22]
    assert result.positions.set_index("code").loc["A", "status"] == "closed"
    assert result.positions.set_index("code").loc["B", "status"] == "open"


def test_v6_parameter_validation() -> None:
    with pytest.raises(ValueError, match="早期持仓窗口"):
        RuleParams(early_holding_days=0)
    with pytest.raises(ValueError, match="早期退出均线"):
        RuleParams(early_short_window=50, early_long_window=10)
    with pytest.raises(ValueError, match="后期退出均线"):
        RuleParams(late_window=10)


def test_v6_report_uses_two_exit_stages(tmp_path) -> None:
    from strategies.cn_a_uptrend_v5.backtest import RuleParams as V5RuleParams
    from strategies.cn_a_uptrend_v5.backtest import run_backtest as run_v5
    from strategies.cn_a_uptrend_v6.reporting import build_detail_sections, write_report_assets

    close, op, pc, mask, suspension = _frames(["A"])
    features = _features(close, mask, bull_start=_entry_start(close, "A"))
    _set_early_cross(close, features, 5)
    _set_late_cross(close, features, 24)
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(), suspension=suspension, features=features)
    baseline = run_v5(close, op, pc, mask, industry,
                      V5RuleParams(k=1, max_per_industry=1, max_daily_entries=1, initial_cash=300_000),
                      suspension=suspension, features=features)
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 300_000, baseline=baseline)
    text = build_detail_sections(result, assets, 300_000)
    assert len(assets["charts"]) == 7 and "stage=0" not in text
    exit_stats = pd.read_csv(tmp_path / "exit_stats_v6.csv").set_index("exit_stage")
    assert exit_stats.loc[1, "reductions"] == 1 and exit_stats.loc[2, "reductions"] == 1
    assert (tmp_path / "daily_v6.csv").exists() and (tmp_path / "daily_v5.csv").exists()
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_v6_cli_and_position_analysis_end_to_end(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v6 import main
    from strategies.cn_a_uptrend_v3.data import CACHE_NAME
    from strategies.cn_a_uptrend_v6.position_analysis import write_position_analysis

    dates = pd.bdate_range("2023-01-02", periods=250)
    codes = ["600000", "600001", "000001", "000002", "300001", "300002"]
    x = np.arange(len(dates), dtype=float)
    close = pd.DataFrame({
        code: 100 + 0.22 * x + 2 * i + 4 * np.sin(x / 6 + i * 0.8)
        for i, code in enumerate(codes)
    }, index=dates)
    panels = {
        "close": close, "open": close.copy(), "pre_close": close.shift(1).fillna(close.iloc[0]),
        "suspension": pd.DataFrame(0, index=dates, columns=codes),
        "universe": pd.DataFrame(True, index=dates, columns=codes),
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
                 "--end", str(dates[240].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["trading_days"] == 91 and summary["entry_signals"] > 0
    assert summary["rules"]["early_holding_days"] == 20
    assert summary["rules"]["early_short_window"] == 10 and summary["rules"]["early_long_window"] == 50
    assert summary["rules"]["max_daily_entries"] == 2 and "stop_loss_pct" not in summary["rules"]
    assert summary["late_full_signals"] > 0
    assert summary["late_state_signals"] + summary["late_cross_signals"] == summary["late_full_signals"]
    assert "前 20 日减半与后期清仓" in text and "不使用固定百分比止损" in text
    monthly = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")
    assert {"v6", "v5", "BM"}.issubset(monthly.columns)
    for filename in ("daily_v6", "daily_v5", "reductions_v6", "positions_v6", "open_positions_v6",
                     "selections_v6", "exit_signals_v6", "overheated_exclusions_v6", "smooth_exclusions_v6",
                     "macd_exclusions_v6", "industry_exclusions_v6", "selection_stats_v6", "stock_stats_v6",
                     "exit_stats_v6", "industry_stats_v6", "industry_weights_v6", "industry_counts_v6", "daily_BM",
                     "monthly_returns", "yearly_returns"):
        assert (tmp_path / "report" / f"{filename}.csv").exists()

    analysis_output = tmp_path / "position_analysis.md"
    analysis = write_position_analysis(tmp_path / "report", close, analysis_output)
    assert len(analysis.positions) == summary["v6"]["closed_positions"] + summary["open_positions"]
    assert len(analysis.reductions) == summary["reduction_events"]
    assert (analysis.positions["previous_dif"] <= analysis.positions["previous_dea"]).all()
    assert (analysis.positions["dif"] > analysis.positions["dea"]).all()
    assert analysis.positions["entry_basis"].str.contains("MACD").all()
    assert analysis.reductions["exit_reason_cn"].str.contains("SMA").all()
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "v6 逐持仓明细与盈亏分析" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v6.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v6.csv").exists()
