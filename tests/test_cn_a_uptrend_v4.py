"""A 股上升趋势 v4：5% 收盘止损与每日最多两只新股。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.features import FeaturePanel
from strategies.cn_a_uptrend_v4.backtest import RuleParams, run_backtest


def _frames(codes: list[str], n: int = 8, prices: dict[str, list[float]] | None = None):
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


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, timing_candidates=None,
              score=None, crosses=None):
    if timing_candidates is None:
        timing_candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    trend_candidates = timing_candidates.copy()
    momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    score = momentum.copy() if score is None else score
    volatility = pd.DataFrame(0.2, index=close.index, columns=close.columns)
    trend_r2 = pd.DataFrame(0.8, index=close.index, columns=close.columns)
    smooth = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates = timing_candidates & smooth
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
    return FeaturePanel(base, candidates, volatility, trend_r2, smooth, score)


def _params(k: int = 1, cash: float = 300_000.0) -> RuleParams:
    return RuleParams(k=k, initial_cash=cash, max_per_industry=min(2, k), max_daily_entries=min(2, k))


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i}" for i, code in enumerate(close.columns)}, name="industry")


def _single_candidate(close: pd.DataFrame) -> pd.DataFrame:
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], :] = True
    return candidates


def test_stop_loss_uses_close_signal_and_clears_next_open() -> None:
    close, op, pc, mask, suspension = _frames(["A"], prices={"A": [100, 100, 94, 93, 93, 93, 93, 93]})
    features = _features(close, mask, timing_candidates=_single_candidate(close))
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    signal = result.exit_signals.iloc[0]
    reduction = result.reductions.iloc[0]
    assert signal["stage"] == 0 and signal["signal_type"] == "stop_loss"
    assert signal["signal_date"] == close.index[2]
    assert signal["reference_price"] == 100 and signal["trigger_price"] == 95
    assert signal["execution_date"] == close.index[3]
    assert reduction["exit_date"] == close.index[3] and reduction["exit_open"] == 93
    assert reduction["exit_fraction"] == 1 and reduction["remaining_fraction"] == 0
    assert reduction["exit_reason"] == "stop_loss_5pct" and reduction["exit_stage"] == 0
    assert result.positions.iloc[0]["status"] == "closed"


@pytest.mark.parametrize("close_price,should_stop", [(95.0, True), (95.01, False)])
def test_stop_loss_threshold_is_inclusive(close_price: float, should_stop: bool) -> None:
    close, op, pc, mask, suspension = _frames(
        ["A"], prices={"A": [100, 100, close_price, close_price, 100, 100, 100, 100]})
    features = _features(close, mask, timing_candidates=_single_candidate(close))
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert bool(result.exit_signals["stage"].eq(0).any()) is should_stop
    assert result.positions.iloc[0]["status"] == ("closed" if should_stop else "open")


def test_stop_loss_references_actual_entry_open_not_previous_close() -> None:
    close, op, pc, mask, suspension = _frames(["A"], prices={"A": [100, 96, 94, 94, 94, 94, 94, 94]})
    op.loc[close.index[1], "A"] = 95.0
    features = _features(close, mask, timing_candidates=_single_candidate(close))
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert result.positions.iloc[0]["entry_open"] == 95
    assert result.exit_signals.empty
    assert result.positions.iloc[0]["status"] == "open"


def test_blocked_stop_loss_stays_pending_and_releases_slot_only_after_fill() -> None:
    close, op, pc, mask, suspension = _frames(
        ["600000"], prices={"600000": [100, 100, 94, 84.6, 84.6, 84.6, 84.6, 84.6]})
    features = _features(close, mask, timing_candidates=_single_candidate(close))
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    reduction = result.reductions.iloc[0]
    assert reduction["exit_signal_date"] == close.index[2]
    assert reduction["exit_date"] == close.index[4]
    assert reduction["exit_delay_days"] == 1
    assert result.exit_signals.iloc[0]["delay_days"] == 1
    assert result.positions.iloc[0]["holding_days"] == 3
    assert result.daily.loc[close.index[3], "n"] == 1
    assert result.daily.loc[close.index[4], "n"] == 0


def test_stop_loss_and_sma_cross_merge_reasons_and_clear_once() -> None:
    close, op, pc, mask, suspension = _frames(["A"], prices={"A": [100, 100, 94, 93, 93, 93, 93, 93]})
    crosses = {20: pd.DataFrame(False, index=close.index, columns=close.columns)}
    crosses[20].loc[close.index[2], "A"] = True
    features = _features(close, mask, timing_candidates=_single_candidate(close), crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert len(result.reductions) == 1 and len(result.exit_signals) == 2
    reduction = result.reductions.iloc[0]
    assert reduction["exit_stages"] == "0|1" and reduction["exit_stage"] == 0
    assert reduction["exit_reason"] == "stop_loss_5pct|sma5_x_sma20"
    assert reduction["exit_fraction"] == 1


def test_daily_entry_limit_builds_ten_positions_over_at_least_five_days() -> None:
    codes = [f"C{i:02d}" for i in range(12)]
    close, op, pc, mask, suspension = _frames(codes, 9)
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
    assert result.selection_stats["slot_capacity_before_daily_limit"].iloc[0] == 10


def test_v3_defaults_do_not_enable_v4_stop_or_daily_cap() -> None:
    from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
    from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3

    close, op, pc, mask, suspension = _frames(["A", "B", "C"], prices={"A": [100, 100, 94] + [93] * 5})
    features = _features(close, mask)
    result = run_v3(close, op, pc, mask, _industry(close), V3RuleParams(k=3, initial_cash=300_000),
                    suspension=suspension, features=features)
    assert len(result.positions) == 3
    assert result.exit_signals.empty
    assert result.positions["status"].eq("open").all()
    assert "daily_entry_limit" not in result.selection_stats.columns



def test_report_distinguishes_stop_loss_and_uses_v4_files(tmp_path) -> None:
    from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
    from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3
    from strategies.cn_a_uptrend_v4.reporting import build_detail_sections, write_report_assets

    close, op, pc, mask, suspension = _frames(["A"], prices={"A": [100, 100, 94, 93, 93, 93, 93, 93]})
    features = _features(close, mask, timing_candidates=_single_candidate(close))
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(), suspension=suspension, features=features)
    baseline = run_v3(close, op, pc, mask, industry, V3RuleParams(k=1, max_per_industry=1, initial_cash=300_000),
                      suspension=suspension, features=features)
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 300_000, baseline=baseline)
    text = build_detail_sections(result, assets, 300_000)
    assert "stage=0" in text and "stop_loss" in text
    assert len(assets["charts"]) == 7
    exit_stats = pd.read_csv(tmp_path / "exit_stats_v4.csv").set_index("exit_stage")
    signals = pd.read_csv(tmp_path / "exit_signals_v4.csv")
    assert exit_stats.loc[0, "reductions"] == 1
    assert signals.iloc[0]["signal_type"] == "stop_loss"
    assert signals.iloc[0]["reference_price"] == 100 and signals.iloc[0]["trigger_price"] == 95
    assert (tmp_path / "daily_v4.csv").exists() and (tmp_path / "daily_v3.csv").exists()
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_cli_end_to_end_with_daily_entry_limit(tmp_path) -> None:
    import json

    from scripts.cn_backtest_uptrend_v4 import main
    from strategies.cn_a_uptrend_v3.data import CACHE_NAME

    dates = pd.bdate_range("2023-01-02", periods=240)
    codes = ["600000", "600001", "000001", "000002", "300001", "300002"]
    close = pd.DataFrame({code: np.arange(len(dates), dtype=float) + 100 + i
                          for i, code in enumerate(codes)}, index=dates)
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
                 "--end", str(dates[220].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["trading_days"] == 71 and summary["rules"]["stop_loss_pct"] == 0.05
    assert summary["rules"]["max_daily_entries"] == 2 and summary["max_entries_per_day"] <= 2
    assert len(summary["first_selections"]) == 2
    assert summary["first_full_position_date"] is None
    assert pd.read_csv(tmp_path / "report" / "daily_v4.csv")["n"].max() == len(codes)
    assert summary["v4"]["total_return"] > 0 and summary["v3"]["total_return"] > 0
    assert summary["stop_loss_signals"] == 0
    assert "5% 止损与渐进建仓" in text and "全部减仓成交" in text
    monthly = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")
    assert {"v4", "v3", "BM"}.issubset(monthly.columns)
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000
    for filename in ("daily_v4", "daily_v3", "reductions_v4", "positions_v4", "open_positions_v4",
                     "selections_v4", "exit_signals_v4", "overheated_exclusions_v4", "smooth_exclusions_v4",
                     "industry_exclusions_v4", "selection_stats_v4", "stock_stats_v4", "exit_stats_v4",
                     "industry_stats_v4", "industry_weights_v4", "industry_counts_v4", "daily_BM",
                     "monthly_returns", "yearly_returns"):
        assert (tmp_path / "report" / f"{filename}.csv").exists()
