"""A 股上升趋势 v7：累计涨幅、短期位置、回调企稳与原三级退出。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from strategies.cn_a_uptrend_v3.data import CACHE_NAME
from strategies.cn_a_uptrend_v7.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v7.features import FeaturePanel, build_features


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


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, entries: dict[str, int] | None = None,
              crosses=None, values: dict[str, dict[str, float]] | None = None) -> FeaturePanel:
    codes = close.columns
    truth = pd.DataFrame(True, index=close.index, columns=codes)
    momentum = pd.DataFrame(0.20, index=close.index, columns=codes)
    score = pd.DataFrame({code: float(len(codes) - i) for i, code in enumerate(codes)}, index=close.index)
    volatility = pd.DataFrame(0.20, index=close.index, columns=codes)
    trend_r2 = pd.DataFrame(0.80, index=close.index, columns=codes)
    smooth = pd.DataFrame(True, index=close.index, columns=codes)
    pullback_entry = pd.DataFrame(False, index=close.index, columns=codes)
    for code, day in (entries or {}).items():
        pullback_entry.loc[close.index[day], code] = True
    metrics = {
        "previous_close": 99.0, "previous_sma10": 100.0, "sma10": 99.0, "sma20": 100.0,
        "bias20": 0.01, "drawdown20": -0.05, "sma20_slope5": 0.01,
    }
    frames = {}
    for name, default in metrics.items():
        data = {code: (values or {}).get(code, {}).get(name, default) for code in codes}
        frames[name] = pd.DataFrame(data, index=close.index)
        if name == "bias20":
            frames[name] = frames[name].astype(float)
    momentum = pd.DataFrame({
        code: (values or {}).get(code, {}).get("momentum", 0.20) for code in codes
    }, index=close.index)
    candidates = truth & pullback_entry
    cross_frames = {
        window: (crosses or {}).get(window, pd.DataFrame(False, index=close.index, columns=codes))
        for window in (20, 60, 120)
    }
    short = pd.DataFrame(100.0, index=close.index, columns=codes)
    long_mas = {window: pd.DataFrame(100.0, index=close.index, columns=codes) for window in (20, 60, 120)}
    base = V2FeaturePanel(truth, truth, momentum, pd.DataFrame(0.1, index=close.index, columns=codes),
                          pd.DataFrame(False, index=close.index, columns=codes), cross_frames, short, long_mas)
    reclaim = frames["previous_close"].le(frames["previous_sma10"]) & close.gt(frames["sma10"])
    return FeaturePanel(base, candidates, volatility, trend_r2, smooth, score, *frames.values(), reclaim,
                        pullback_entry)


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i}" for i, code in enumerate(close.columns)}, name="industry")


def _params(k: int = 1) -> RuleParams:
    return RuleParams(k=k, initial_cash=1_000_000, max_per_industry=min(2, k))


def _prices(n: int = 180, daily_trend: float = 0.0025) -> np.ndarray:
    values = 100 * np.exp(daily_trend * np.arange(n, dtype=float))
    peak = values[-16]
    pattern = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.93, 0.96, 0.98, 1.0] + [0.92] * 14 + [0.965]
    values[-25:] = peak * np.asarray(pattern)
    return values


def test_real_features_require_all_location_rules_and_fresh_reclaim() -> None:
    dates = pd.bdate_range("2023-01-02", periods=180)
    close = pd.DataFrame({"slow": _prices(), "fast": _prices(daily_trend=0.005)}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    features = build_features(close, mask)
    assert bool(features.pullback_entry["slow"].iloc[-1])
    assert not bool(features.pullback_entry["fast"].iloc[-1])
    assert features.base.momentum["slow"].iloc[-1] <= 0.40
    assert features.base.momentum["fast"].iloc[-1] > 0.40
    assert 0 <= features.bias20["slow"].iloc[-1] <= 0.08
    assert -0.12 <= features.drawdown20["slow"].iloc[-1] <= -0.03
    assert features.sma20_slope5["slow"].iloc[-1] > 0
    assert features.previous_close["slow"].iloc[-1] <= features.previous_sma10["slow"].iloc[-1]
    assert close["slow"].iloc[-1] > features.sma10["slow"].iloc[-1]
    assert not bool(features.pullback_entry["slow"].iloc[-2])


def test_pullback_features_do_not_use_future_data() -> None:
    dates = pd.bdate_range("2023-01-02", periods=180)
    close = pd.DataFrame({"A": _prices()}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    original = build_features(close, mask)
    cutoff = 150
    changed = close.copy()
    changed.iloc[cutoff + 1:] *= np.linspace(2.0, 4.0, len(changed) - cutoff - 1)[:, None]
    updated = build_features(changed, mask)
    for name in ("previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20",
                 "sma20_slope5", "reclaim_sma10", "pullback_entry"):
        pd.testing.assert_frame_equal(getattr(original, name).iloc[:cutoff + 1],
                                      getattr(updated, name).iloc[:cutoff + 1])


def test_every_entry_exclusion_reason_is_audited() -> None:
    codes = ["good", "high", "extended", "below", "shallow", "deep", "flat", "no_cross"]
    close, op, pc, mask, suspension = _frames(codes)
    values = {
        "high": {"momentum": 0.50}, "extended": {"bias20": 0.09},
        "below": {"bias20": -0.01}, "shallow": {"drawdown20": -0.02},
        "deep": {"drawdown20": -0.13}, "flat": {"sma20_slope5": 0.0},
        "no_cross": {"previous_close": 101.0},
    }
    features = _features(close, mask, entries={"good": 0}, values=values)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["good"]
    first = result.pullback_exclusions.loc[result.pullback_exclusions["signal_date"].eq(close.index[0])]
    reasons = first.set_index("code")["reason"].to_dict()
    assert reasons == {
        "high": "high_momentum120", "extended": "extended_above_sma20", "below": "below_sma20",
        "shallow": "pullback_too_shallow", "deep": "pullback_too_deep", "flat": "sma20_not_rising",
        "no_cross": "no_sma10_reclaim",
    }
    stats = result.selection_stats.iloc[0]
    assert stats["v3_eligible_candidates"] == len(codes)
    assert stats["pullback_excluded"] == len(codes) - 1
    assert stats["pullback_candidates"] == 1
    assert {"previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20",
            "sma20_slope5"}.issubset(result.selections.columns)


def test_only_signal_day_generates_t_plus_one_order_and_v3_baseline_ignores_hook() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"], 8)
    entries = pd.DataFrame(False, index=close.index, columns=close.columns)
    entries.loc[close.index[0], "A"] = True
    entries.loc[close.index[3], "B"] = True
    features = _features(close, mask)
    features.pullback_entry = entries
    features.candidates = entries
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(k=2), suspension=suspension, features=features)
    assert result.selections["signal_date"].tolist() == [close.index[0], close.index[3]]
    assert result.selections["entry_date"].tolist() == [close.index[1], close.index[4]]
    assert result.daily["n"].tolist()[:5] == [0, 1, 1, 1, 2]
    assert not hasattr(_params(), "max_daily_entries")
    assert not hasattr(_params(), "stop_loss_pct")
    from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
    baseline = run_v3_backtest(close, op, pc, mask, industry,
                               V3RuleParams(k=2, initial_cash=1_000_000, max_per_industry=2),
                               suspension=suspension, features=features)
    assert baseline.positions["code"].tolist() == ["A", "B"]
    assert baseline.selections["signal_date"].nunique() == 1


def test_v7_keeps_v3_staged_exits_without_stop_loss() -> None:
    close, op, pc, mask, suspension = _frames(["A"], 9)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns)
               for window in (20, 60, 120)}
    for window, day in ((20, 2), (60, 4), (120, 6)):
        crosses[window].loc[close.index[day], "A"] = True
    features = _features(close, mask, entries={"A": 0}, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(),
                          suspension=suspension, features=features)
    np.testing.assert_allclose(result.reductions["exit_fraction"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
    assert result.reductions["exit_stage"].tolist() == [1, 2, 3]
    assert not result.exit_signals["stage"].eq(0).any()
    assert result.positions.iloc[0]["status"] == "closed"


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="动量上限"):
        RuleParams(max_momentum120=0)
    with pytest.raises(ValueError, match="回调幅度"):
        RuleParams(min_pullback=0.15, max_pullback=0.12)
    with pytest.raises(ValueError, match="窗口无效"):
        RuleParams(reclaim_window=1)


def test_report_contains_pullback_audit_without_huge_exclusion_table(tmp_path) -> None:
    from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams
    from strategies.cn_a_uptrend_v7.reporting import build_detail_sections, write_report_assets

    close, op, pc, mask, suspension = _frames(["A", "B"])
    features = _features(close, mask, entries={"A": 0})
    industry = _industry(close)
    result = run_backtest(close, op, pc, mask, industry, _params(), suspension=suspension, features=features)
    baseline = run_v3_backtest(close, op, pc, mask, industry,
                               V3RuleParams(k=1, max_per_industry=1, initial_cash=1_000_000),
                               suspension=suspension, features=features)
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 1_000_000, baseline=baseline)
    text = build_detail_sections(result, assets, 1_000_000)
    assert "回调入场排除 CSV" in text and "<summary>回调入场排除明细" not in text
    assert len(assets["charts"]) == 7
    assert (tmp_path / "pullback_exclusions_v7.csv").exists()
    selections = pd.read_csv(tmp_path / "selections_v7.csv")
    assert {"previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20",
            "sma20_slope5"}.issubset(selections.columns)
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_cli_report_and_position_analysis_end_to_end(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v7 import main

    dates = pd.bdate_range("2023-01-02", periods=181)
    codes = ["600000", "600001", "000001", "000002", "300001", "300002"]
    base_prices = _prices()
    prices = np.append(base_prices, base_prices[-1])
    close = pd.DataFrame({code: prices + 3 * i for i, code in enumerate(codes)}, index=dates)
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
                 "--end", str(dates[-1].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["entry_signals"] == 6 and summary["open_positions"] == 6
    assert summary["rules"]["require_pullback_entry"] is True
    assert "require_macd_bull_start" not in summary["rules"]
    assert "max_daily_entries" not in summary["rules"] and "stop_loss_pct" not in summary["rules"]
    assert summary["v3"]["closed_positions"] > 0
    assert "限制涨幅与回调企稳" in text and "回调入场排除 CSV" in text
    assert "<summary>回调入场排除明细" not in text
    monthly = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")
    assert {"v7", "v3", "BM"}.issubset(monthly.columns)
    assert len(list((tmp_path / "report").glob("*.csv"))) == 20
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000

    from strategies.cn_a_uptrend_v7.position_analysis import write_position_analysis

    analysis_output = tmp_path / "position_analysis.md"
    analysis = write_position_analysis(tmp_path / "report", close, analysis_output)
    assert len(analysis.positions) == 6 and analysis.reductions.empty
    assert analysis.positions["momentum"].le(0.40).all()
    assert analysis.positions["bias20"].between(0, 0.08).all()
    assert analysis.positions["drawdown20"].between(-0.12, -0.03).all()
    assert analysis.positions["sma20_slope5"].gt(0).all()
    assert (analysis.positions["previous_close"] <= analysis.positions["previous_sma10"]).all()
    assert (analysis.positions["entry_signal_close"] > analysis.positions["sma10"]).all()
    assert analysis.positions["entry_basis"].str.contains("位置：").all()
    assert analysis.positions["entry_basis"].str.contains("企稳：").all()
    assert analysis.positions[["mfe_price", "mae_price", "end_price_return", "peak_to_end"]].notna().all().all()
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "v7 入场位置核验" in analysis_text and "每笔持仓的买入依据与卖出时间线" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v7.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v7.csv").exists()
