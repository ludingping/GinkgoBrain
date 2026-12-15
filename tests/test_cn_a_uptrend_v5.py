"""A 股上升趋势 v5：每日建仓上限、MACD 牛市起点与无止损回归。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from ta.trend import MACD

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.features import FeaturePanel as V3FeaturePanel
from strategies.cn_a_uptrend_v5.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v5.features import FeaturePanel, macd_features


def _frames(codes: list[str], n: int = 9, prices: dict[str, list[float]] | None = None):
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


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, timing_candidates=None, score=None,
              crosses=None, bull_start=None, dif=None, dea=None):
    if timing_candidates is None:
        timing_candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    trend_candidates = timing_candidates.copy()
    momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    score = momentum.copy() if score is None else score
    volatility = pd.DataFrame(0.2, index=close.index, columns=close.columns)
    trend_r2 = pd.DataFrame(0.8, index=close.index, columns=close.columns)
    smooth = pd.DataFrame(True, index=close.index, columns=close.columns)
    if bull_start is None:
        bull_start = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates = timing_candidates & smooth & bull_start
    bias = pd.DataFrame(0.1, index=close.index, columns=close.columns)
    overheated = pd.DataFrame(False, index=close.index, columns=close.columns)
    crosses = crosses or {}
    cross_frames = {window: crosses.get(window, pd.DataFrame(False, index=close.index, columns=close.columns))
                    for window in (20, 60, 120)}
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    long_mas = {window: pd.DataFrame(100.0, index=close.index, columns=close.columns)
                for window in (20, 60, 120)}
    base = V2FeaturePanel(timing_candidates, trend_candidates, momentum, bias, overheated,
                          cross_frames, short, long_mas)
    v3 = V3FeaturePanel(base, candidates, volatility, trend_r2, smooth, score)
    dif = pd.DataFrame(2.0, index=close.index, columns=close.columns) if dif is None else dif
    dea = pd.DataFrame(1.0, index=close.index, columns=close.columns) if dea is None else dea
    return FeaturePanel(v3.base, candidates, volatility, trend_r2, smooth, score,
                        dif, dea, 2.0 * (dif - dea), bull_start)


def _params(k: int = 1, cash: float = 300_000.0) -> RuleParams:
    return RuleParams(k=k, initial_cash=cash, max_per_industry=min(2, k), max_daily_entries=min(2, k))


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i}" for i, code in enumerate(close.columns)}, name="industry")


def test_macd_matches_ta_and_does_not_use_future_data() -> None:
    dates = pd.bdate_range("2023-01-02", periods=140)
    x = np.arange(len(dates), dtype=float)
    close = pd.DataFrame({
        "A": 100 + 0.2 * x + 3 * np.sin(x / 5),
        "B": 100 + 0.1 * x + 2 * np.cos(x / 7),
    }, index=dates)
    dif, dea, hist, start = macd_features(close)
    for code in close:
        expected = MACD(close[code], window_fast=12, window_slow=26, window_sign=9)
        np.testing.assert_allclose(dif[code], expected.macd(), equal_nan=True)
        np.testing.assert_allclose(dea[code], expected.macd_signal(), equal_nan=True)
        np.testing.assert_allclose(hist[code], 2 * expected.macd_diff(), equal_nan=True)
        valid = dif[code].shift(1).notna() & dea[code].shift(1).notna() & dif[code].notna() & dea[code].notna()
        expected_start = dif[code].shift(1).le(dea[code].shift(1)) & dif[code].gt(dea[code])
        pd.testing.assert_series_equal(start[code], expected_start.astype("boolean").where(valid),
                                       check_names=False)
    cutoff = 90
    changed = close.copy()
    changed.iloc[cutoff + 1:, :] *= 3.0
    changed_values = macd_features(changed)
    for original, updated in zip((dif, dea, hist, start), changed_values):
        pd.testing.assert_frame_equal(original.iloc[:cutoff + 1], updated.iloc[:cutoff + 1])


def test_only_cross_day_can_enter_not_whole_macd_bull_state() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B", "C"])
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    start.loc[close.index[0], ["A", "C"]] = True
    start.loc[close.index[2], "B"] = True
    score = pd.DataFrame({"A": 3.0, "B": 2.0, "C": 1.0}, index=close.index)
    features = _features(close, mask, score=score, bull_start=start)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(k=3),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["A", "C", "B"]
    assert result.selections["signal_date"].tolist() == [close.index[0], close.index[0], close.index[2]]
    assert result.selections["entry_date"].tolist() == [close.index[1], close.index[1], close.index[3]]
    assert result.selections[["dif", "dea", "macd_hist"]].eq([2.0, 1.0, 2.0]).all().all()
    first_stats = result.selection_stats.iloc[0]
    assert first_stats["v3_eligible_candidates"] == 3
    assert first_stats["macd_start_excluded"] == 1
    assert first_stats["macd_start_candidates"] == 2
    excluded_b = result.macd_exclusions.loc[result.macd_exclusions["code"].eq("B")]
    assert excluded_b["signal_date"].tolist() == [close.index[0], close.index[1]]
    assert excluded_b["reason"].tolist() == ["insufficient_macd_history", "no_macd_bull_start"]


def test_insufficient_macd_history_is_audited_and_not_a_start() -> None:
    close, op, pc, mask, suspension = _frames(["A"])
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    dif = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    dea = dif.copy()
    features = _features(close, mask, bull_start=start, dif=dif, dea=dea)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert result.positions.empty and result.selections.empty
    assert result.macd_exclusions["reason"].eq("insufficient_macd_history").all()
    assert result.selection_stats["macd_start_candidates"].eq(0).all()


def test_daily_entry_limit_builds_ten_positions_over_at_least_five_days() -> None:
    codes = [f"C{i:02d}" for i in range(12)]
    close, op, pc, mask, suspension = _frames(codes)
    score = pd.DataFrame({code: float(i) for i, code in enumerate(codes)}, index=close.index)
    features = _features(close, mask, score=score)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(k=10, cash=1_000_000),
                          suspension=suspension, features=features)
    assert result.selections.groupby("signal_date").size().max() <= 2
    assert result.selections.groupby("entry_date").size().max() <= 2
    assert result.daily["n"].tolist()[:6] == [0, 2, 4, 6, 8, 10]
    assert len(result.positions) == 10
    first = result.selections.loc[result.selections["signal_date"].eq(close.index[0])]
    assert first["code"].tolist() == ["C11", "C10"]
    assert result.selection_stats["daily_entry_limit"].eq(2).all()


def test_v5_does_not_enable_v4_stop_loss() -> None:
    close, op, pc, mask, suspension = _frames(["A"], prices={"A": [100, 100, 94] + [93] * 6})
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    start.loc[close.index[0], "A"] = True
    features = _features(close, mask, bull_start=start)
    params = _params()
    result = run_backtest(close, op, pc, mask, _industry(close), params,
                          suspension=suspension, features=features)
    assert not hasattr(params, "stop_loss_pct")
    assert result.exit_signals.empty and result.reductions.empty
    assert result.positions.iloc[0]["status"] == "open"


def test_v5_keeps_v3_staged_exits() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 9)
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    start.loc[close.index[0], "A"] = True
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns)
               for window in (20, 60, 120)}
    for window, day in ((20, 2), (60, 4), (120, 6)):
        crosses[window].loc[close.index[day], "A"] = True
    features = _features(close, mask, bull_start=start, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close, ), _params(),
                          suspension=suspension, features=features)
    np.testing.assert_allclose(result.reductions["exit_fraction"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
    assert result.reductions["exit_stage"].tolist() == [1, 2, 3]
    assert not result.exit_signals["stage"].eq(0).any()
    assert result.positions.iloc[0]["status"] == "closed"


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="每日建仓上限"):
        RuleParams(max_daily_entries=0)
    with pytest.raises(ValueError, match="MACD 窗口"):
        RuleParams(macd_fast=26, macd_slow=12)


def test_report_contains_macd_audit_and_no_stop_loss(tmp_path) -> None:
    from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
    from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3
    from strategies.cn_a_uptrend_v5.reporting import build_detail_sections, write_report_assets

    close, op, pc, mask, suspension = _frames(["A", "B"])
    start = pd.DataFrame(False, index=close.index, columns=close.columns)
    start.loc[close.index[0], "A"] = True
    features = _features(close, mask, bull_start=start)
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(), suspension=suspension, features=features)
    baseline = run_v3(close, op, pc, mask, industry, V3RuleParams(k=1, max_per_industry=1, initial_cash=300_000),
                      suspension=suspension, features=features)
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 300_000, baseline=baseline)
    text = build_detail_sections(result, assets, 300_000)
    assert "MACD 起点排除 CSV" in text and "<summary>MACD 起点排除明细" not in text
    assert "stage=0" not in text and "stop_loss" not in text
    assert len(assets["charts"]) == 7
    selections = pd.read_csv(tmp_path / "selections_v5.csv")
    excluded = pd.read_csv(tmp_path / "macd_exclusions_v5.csv")
    assert {"dif", "dea", "macd_hist"}.issubset(selections.columns)
    assert excluded["code"].eq("B").all()
    assert (tmp_path / "daily_v5.csv").exists() and (tmp_path / "daily_v3.csv").exists()
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_cli_end_to_end_with_macd_and_daily_limit(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v5 import main
    from strategies.cn_a_uptrend_v3.data import CACHE_NAME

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
    assert summary["rules"]["max_daily_entries"] == 2
    assert summary["rules"]["require_macd_bull_start"] is True
    assert "stop_loss_pct" not in summary["rules"]
    assert summary["max_entries_per_day"] <= 2 and len(summary["first_selections"]) <= 2
    assert summary["macd_start_candidates"] >= summary["entry_signals"]
    assert "MACD 起点与渐进建仓" in text and "不启用 v4 的 5% 止损" in text
    selections = pd.read_csv(tmp_path / "report" / "selections_v5.csv")
    assert (selections["dif"] > selections["dea"]).all()
    monthly = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")
    assert {"v5", "v3", "BM"}.issubset(monthly.columns)
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000
    for filename in ("daily_v5", "daily_v3", "reductions_v5", "positions_v5", "open_positions_v5",
                     "selections_v5", "exit_signals_v5", "overheated_exclusions_v5", "smooth_exclusions_v5",
                     "macd_exclusions_v5", "industry_exclusions_v5", "selection_stats_v5", "stock_stats_v5",
                     "exit_stats_v5", "industry_stats_v5", "industry_weights_v5", "industry_counts_v5", "daily_BM",
                     "monthly_returns", "yearly_returns"):
        assert (tmp_path / "report" / f"{filename}.csv").exists()

    from strategies.cn_a_uptrend_v5.position_analysis import write_position_analysis

    analysis_output = tmp_path / "position_analysis.md"
    analysis = write_position_analysis(tmp_path / "report", close, analysis_output)
    assert len(analysis.positions) == summary["v5"]["closed_positions"] + summary["open_positions"]
    assert len(analysis.reductions) == summary["reduction_events"]
    assert (analysis.positions["previous_dif"] <= analysis.positions["previous_dea"]).all()
    assert (analysis.positions["dif"] > analysis.positions["dea"]).all()
    assert (analysis.positions["entry_signal_close"] > analysis.positions["entry_sma120"]).all()
    assert analysis.positions["entry_sma120_slope20"].gt(0).all()
    assert analysis.positions["volatility"].le(0.5).all()
    assert analysis.positions["trend_r2"].ge(0.5).all()
    assert analysis.positions["bias"].le(0.6).all()
    assert analysis.positions["entry_basis"].str.contains("MACD").all()
    assert analysis.positions["exit_timeline"].str.len().gt(0).all()
    if not analysis.reductions.empty:
        assert analysis.reductions["exit_basis"].str.contains("前日 SMA5").all()
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "每笔持仓的买入依据与卖出时间线" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v5.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v5.csv").exists()
