"""A 股上升趋势 v3：合成数据验证平稳趋势、行业约束、退出与报表。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v3.data import CACHE_NAME, industry_series, load_industry
from strategies.cn_a_uptrend_v3.features import (
    FeaturePanel,
    build_features,
    log_trend_r2,
    realized_volatility,
)
from strategies.cn_a_uptrend_v3.reporting import build_detail_sections, write_report_assets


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


def _metric_frame(close: pd.DataFrame, value) -> pd.DataFrame:
    if isinstance(value, dict):
        return pd.DataFrame({code: float(value.get(code, 0.0)) for code in close.columns}, index=close.index)
    return pd.DataFrame(float(value), index=close.index, columns=close.columns)


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, timing_candidates=None, trend_candidates=None,
              momentum=None, score=None, volatility=0.2, trend_r2=0.8, crosses=None, bias=0.1):
    if timing_candidates is None:
        timing_candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    if trend_candidates is None:
        trend_candidates = timing_candidates.copy()
    if momentum is None:
        momentum = pd.DataFrame({code: float(i + 1) for i, code in enumerate(close.columns)}, index=close.index)
    if score is None:
        score = momentum.copy()
    volatility = _metric_frame(close, volatility)
    trend_r2 = _metric_frame(close, trend_r2)
    smooth = volatility.le(0.5) & trend_r2.ge(0.5)
    candidates = timing_candidates & smooth
    bias_frame = _metric_frame(close, bias)
    overheated = trend_candidates & ~timing_candidates
    if crosses is None:
        crosses = {}
    cross_frames = {
        window: crosses.get(window, pd.DataFrame(False, index=close.index, columns=close.columns))
        for window in (20, 60, 120)
    }
    short = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    long_mas = {window: pd.DataFrame(100.0, index=close.index, columns=close.columns)
                for window in (20, 60, 120)}
    base = V2FeaturePanel(timing_candidates, trend_candidates, momentum, bias_frame, overheated,
                          cross_frames, short, long_mas)
    return FeaturePanel(base, candidates, volatility, trend_r2, smooth, score)


def _params(k: int = 1, cash: float = 300_000.0, max_per_industry: int | None = None) -> RuleParams:
    return RuleParams(k=k, initial_cash=cash, max_per_industry=max_per_industry or min(2, k))


def _industry(close: pd.DataFrame, mapping: dict[str, str] | None = None) -> pd.Series:
    if mapping is None:
        mapping = {code: f"行业{i}" for i, code in enumerate(close.columns)}
    return pd.Series(mapping, name="industry")


def _cross(close: pd.DataFrame, crosses: dict[int, pd.DataFrame], window: int, day: int, code: str) -> None:
    crosses[window].loc[close.index[day], code] = True


def _staged_result():
    close, op, pc, mask, suspension = _frames(["A"], 12)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    for window, day in ((20, 2), (60, 4), (120, 6)):
        _cross(close, crosses, window, day, "A")
    features = _features(close, mask, crosses=crosses)
    result = run_backtest(close, op, pc, mask, _industry(close, {"A": "电子"}), _params(),
                          suspension=suspension, features=features)
    return result, features, (close, op, pc, mask, suspension)


def test_volatility_and_r2_match_direct_math_and_do_not_use_future_data() -> None:
    dates = pd.bdate_range("2024-01-01", periods=80)
    x = np.arange(len(dates), dtype=float)
    close = pd.DataFrame({
        "smooth": 100 * np.exp(0.003 * x),
        "wave": 100 * np.exp(0.003 * x + 0.08 * np.sin(x / 3)),
    }, index=dates)
    r2 = log_trend_r2(close, 20)
    volatility = realized_volatility(close, 20)
    expected_x = np.arange(20, dtype=float)
    for code in close.columns:
        y = np.log(close[code].iloc[-20:].to_numpy())
        expected_r2 = np.corrcoef(expected_x, y)[0, 1] ** 2
        expected_vol = close[code].pct_change().iloc[-20:].std() * np.sqrt(252)
        assert r2[code].iloc[-1] == pytest.approx(expected_r2, abs=1e-12)
        assert volatility[code].iloc[-1] == pytest.approx(expected_vol, abs=1e-12)
    assert r2["smooth"].iloc[-1] == pytest.approx(1.0, abs=1e-12)
    cutoff = 50
    before = r2.iloc[cutoff].copy()
    changed = close.copy()
    changed.iloc[cutoff + 1:, :] *= 3.0
    pd.testing.assert_series_equal(log_trend_r2(changed, 20).iloc[cutoff], before)


def test_real_smooth_thresholds_are_inclusive() -> None:
    dates = pd.bdate_range("2023-01-02", periods=160)
    close = pd.DataFrame({"A": 100 * np.exp(np.linspace(0, 1.2, len(dates)))}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    baseline = build_features(close, mask, max_bias=10.0)
    vol = float(baseline.volatility["A"].iloc[-1])
    r2 = float(baseline.trend_r2["A"].iloc[-1])
    assert bool(baseline.base.candidates["A"].iloc[-1])
    inclusive = build_features(close, mask, max_bias=10.0, max_volatility=vol, min_trend_r2=r2)
    too_volatile = build_features(close, mask, max_bias=10.0, max_volatility=vol - 1e-12, min_trend_r2=r2)
    too_jagged = build_features(close, mask, max_bias=10.0, max_volatility=vol, min_trend_r2=r2 + 1e-12)
    assert bool(inclusive.candidates["A"].iloc[-1])
    assert not bool(too_volatile.candidates["A"].iloc[-1])
    assert not bool(too_jagged.candidates["A"].iloc[-1])


def test_risk_adjusted_score_replaces_raw_momentum_ranking() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B", "C"], 6)
    momentum = pd.DataFrame({"A": 5.0, "B": 3.0, "C": 1.0}, index=close.index)
    score = pd.DataFrame({"A": 1.0, "B": 3.0, "C": 2.0}, index=close.index)
    features = _features(close, mask, momentum=momentum, score=score)
    result = run_backtest(close, op, pc, mask, _industry(close), _params(k=2),
                          suspension=suspension, features=features)
    first = result.selections.loc[result.selections["signal_date"].eq(close.index[0])]
    assert first["code"].tolist() == ["B", "C"]
    assert first["rank"].tolist() == [1, 2]
    assert result.positions["code"].tolist() == ["B", "C"]


def test_smooth_exclusions_record_each_reason() -> None:
    close, op, pc, mask, suspension = _frames(["high_vol", "low_r2", "both", "good"], 6)
    features = _features(
        close, mask,
        volatility={"high_vol": 0.6, "low_r2": 0.2, "both": 0.7, "good": 0.2},
        trend_r2={"high_vol": 0.8, "low_r2": 0.3, "both": 0.2, "good": 0.9},
        score=pd.DataFrame({"high_vol": 4.0, "low_r2": 3.0, "both": 2.0, "good": 1.0}, index=close.index),
    )
    result = run_backtest(close, op, pc, mask, _industry(close), _params(k=4),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["good"]
    reasons = result.smooth_exclusions.groupby("code")["reason"].first().to_dict()
    assert reasons == {"high_vol": "high_volatility", "low_r2": "low_trend_r2",
                       "both": "high_volatility|low_trend_r2"}
    assert result.selection_stats.iloc[0]["smooth_excluded"] == 3


def test_industry_cap_skips_third_stock_and_takes_next_industry() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B", "C", "D"], 6)
    score = pd.DataFrame({"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, index=close.index)
    features = _features(close, mask, score=score)
    mapping = {"A": "电子", "B": "电子", "C": "电子", "D": "银行"}
    result = run_backtest(close, op, pc, mask, _industry(close, mapping), _params(k=4),
                          suspension=suspension, features=features)
    first = result.selections.loc[result.selections["signal_date"].eq(close.index[0])]
    assert first["code"].tolist() == ["A", "B", "D"]
    excluded = result.industry_exclusions.iloc[0]
    assert excluded["code"] == "C" and excluded["reason"] == "industry_cap"
    assert result.selection_stats.iloc[0]["industry_cap_excluded"] == 1
    assert result.industry_counts["电子"].max() == 2
    assert result.industry_counts.to_numpy().max() == 2


def test_missing_industry_is_explicitly_excluded() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B"], 6)
    score = pd.DataFrame({"A": 2.0, "B": 1.0}, index=close.index)
    features = _features(close, mask, score=score)
    result = run_backtest(close, op, pc, mask, _industry(close, {"A": "电子"}), _params(k=2),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["A"]
    excluded = result.industry_exclusions.iloc[0]
    assert excluded["code"] == "B" and excluded["reason"] == "missing_industry"
    assert result.selection_stats.iloc[0]["missing_industry_excluded"] == 1


def test_blocked_full_exit_cannot_release_industry_slot() -> None:
    close, op, pc, mask, suspension = _frames(["A", "B", "D", "C", "E"], 8)
    score = pd.DataFrame({"A": 5.0, "B": 4.0, "D": 3.0, "C": 2.0, "E": 1.0}, index=close.index)
    crosses = {window: pd.DataFrame(False, index=close.index, columns=close.columns) for window in (20, 60, 120)}
    _cross(close, crosses, 120, 4, "A")
    _cross(close, crosses, 120, 4, "D")
    op.loc[close.index[5], "A"] = 90.0
    timing = pd.DataFrame(True, index=close.index, columns=close.columns)
    timing.loc[close.index[4]:, "D"] = False
    features = _features(close, mask, timing_candidates=timing, score=score, crosses=crosses)
    mapping = {"A": "电子", "B": "电子", "D": "银行", "C": "电子", "E": "医药生物"}
    result = run_backtest(close, op, pc, mask, _industry(close, mapping), _params(k=3),
                          suspension=suspension, features=features)
    c_entries = result.selections.loc[result.selections["code"].eq("C")]
    assert c_entries.iloc[0]["status"] == "skipped"
    assert c_entries.iloc[0]["note"] == "industry_cap_exit_blocked"
    assert c_entries.iloc[1]["entry_date"] == close.index[6]
    assert result.selections.loc[result.selections["code"].eq("E"), "entry_date"].iloc[0] == close.index[5]
    assert result.positions.set_index("code").loc["A", "status"] == "closed"
    assert result.industry_counts["电子"].max() == 2
    assert result.daily["n"].max() == 3


def test_staged_exits_and_accounting_remain_unchanged() -> None:
    result, _, _ = _staged_result()
    np.testing.assert_allclose(result.reductions["exit_fraction"], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(result.reductions["remaining_fraction"], [2 / 3, 1 / 3, 0], atol=1e-12)
    assert result.reductions["industry"].eq("电子").all()
    assert result.positions["industry"].eq("电子").all()
    assert result.positions.iloc[0]["status"] == "closed"
    np.testing.assert_allclose(result.daily["ret_net"], result.daily["ret_gross"] - result.daily["cost"])
    np.testing.assert_allclose(result.weights.sum(axis=1) + result.daily["cash"], 1.0)
    np.testing.assert_allclose(result.daily["daily_pnl"].sum(), result.daily["equity"].iloc[-1] - 300_000)
    assert result.industry_counts["电子"].max() == 1


def test_industry_cache_roundtrip_and_duplicate_validation(tmp_path) -> None:
    frame = pd.DataFrame({
        "code": ["1", "600000"], "industry_code": ["801010", "801780"],
        "industry_name": ["农林牧渔", "银行"], "snapshot_date": [pd.Timestamp("2026-09-23")] * 2,
    })
    frame.to_parquet(tmp_path / CACHE_NAME, index=False)
    loaded = load_industry(tmp_path)
    assert loaded["code"].tolist() == ["000001", "600000"]
    assert industry_series(loaded).loc["000001"] == "农林牧渔"
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicated.to_parquet(tmp_path / CACHE_NAME, index=False)
    with pytest.raises(ValueError, match="重复一级行业"):
        load_industry(tmp_path)


def test_detailed_report_contains_industry_and_filter_audit(tmp_path) -> None:
    from strategies.cn_a_uptrend_v2.backtest import run_backtest as run_v2

    result, features, frames = _staged_result()
    close, op, pc, mask, suspension = frames
    baseline = run_v2(close, op, pc, mask, _params(), suspension=suspension, features=features.base)
    bm = pd.DataFrame({"ret_net": 0.0, "ret_gross": 0.0, "turnover": 0.0, "cost": 0.0,
                       "n": 1, "cash": 0.0}, index=result.daily.index)
    assets = write_report_assets(result, bm, tmp_path, 300_000, baseline=baseline)
    text = build_detail_sections(result, assets, 300_000)
    assert "平稳性排除 CSV" in text and "行业排除明细" in text
    assert "<summary>过热排除明细" not in text
    assert "<summary>平稳性排除明细" not in text
    assert "按申万一级行业统计" in text and "全部减仓成交（3 条）" in text
    assert len(assets["charts"]) == 7
    reductions = pd.read_csv(tmp_path / "reductions_v3.csv")
    positions = pd.read_csv(tmp_path / "positions_v3.csv")
    counts = pd.read_csv(tmp_path / "industry_counts_v3.csv")
    assert reductions["industry"].eq("电子").all() and positions["industry"].eq("电子").all()
    assert reductions["net_pnl"].sum() == pytest.approx(positions["net_pnl"].iloc[0])
    assert counts["电子"].max() == 1
    for chart in assets["charts"]:
        assert (tmp_path / chart).stat().st_size > 1000


def test_cli_end_to_end_with_industry_cache(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v3 import main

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
                 "--end", str(dates[220].date()), "--report", str(report),
                 "--forward-from", str(dates[180].date())]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert "开发期对照回测" in text and "全部减仓成交" in text and "行业排除明细" in text
    assert "新增向前区间" in text and summary["forward"]["trading_days"] == 41
    assert summary["forward"]["start"] == str(dates[180].date())
    assert summary["trading_days"] == 71 and summary["rules"]["k"] == 10
    assert summary["rules"]["max_per_industry"] == 2
    assert summary["industry_max_count"] <= 2 and summary["first_selections"]
    assert summary["v3"]["total_return"] > 0 and summary["v2"]["total_return"] > 0
    assert summary["closed_net_pnl"] + summary["open_net_pnl"] == pytest.approx(summary["net_profit"])
    assert "已清仓净盈亏" in text and "盈利贡献最高的两个行业" in text
    monthly = pd.read_csv(tmp_path / "report" / "monthly_returns.csv")
    assert {"v3", "v2", "BM"}.issubset(monthly.columns)
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000
    for filename in ("daily_v3", "daily_v2", "reductions_v3", "positions_v3", "open_positions_v3",
                     "selections_v3", "exit_signals_v3", "overheated_exclusions_v3", "smooth_exclusions_v3",
                     "industry_exclusions_v3", "selection_stats_v3", "stock_stats_v3", "exit_stats_v3",
                     "industry_stats_v3", "industry_weights_v3", "industry_counts_v3", "daily_BM",
                     "monthly_returns", "yearly_returns"):
        assert (tmp_path / "report" / f"{filename}.csv").exists()

    from strategies.cn_a_uptrend_v3.position_analysis import write_position_analysis

    signals_path = tmp_path / "report" / "exit_signals_v3.csv"
    signals = pd.read_csv(signals_path)
    signals.drop(columns=["signal_type"], errors="ignore").to_csv(signals_path, index=False)
    analysis_output = tmp_path / "position_analysis.md"
    analysis = write_position_analysis(tmp_path / "report", close, analysis_output)
    assert len(analysis.positions) == summary["v3"]["closed_positions"] + summary["open_positions"]
    assert len(analysis.reductions) == summary["reduction_events"]
    assert analysis.positions["entry_basis"].str.contains("v3 不使用 MACD").all()
    assert analysis.positions["entry_signal_close"].gt(analysis.positions["entry_sma120"]).all()
    assert analysis.positions["entry_sma120_slope20"].gt(0).all()
    assert analysis.positions["mfe_price"].ge(analysis.positions["mae_price"]).all()
    assert analysis.positions[["mfe_price", "mae_price", "end_price_return", "peak_to_end"]].notna().all().all()
    assert analysis.metrics["positions"]["closed"] == summary["v3"]["closed_positions"]
    assert analysis.metrics["portfolio"]["net_profit"] == pytest.approx(summary["net_profit"])
    assert analysis.metrics["portfolio"]["net_return"] == pytest.approx(summary["v3"]["total_return"])
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "深度归因：收益不好的原因" in analysis_text
    assert "持有期价格路径" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v3.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v3.csv").exists()
    assert (tmp_path / "position_analysis" / "deep_analysis_v3.json").exists()


def test_v3_price_path_uses_actual_entry_and_final_exit_open() -> None:
    from strategies.cn_a_uptrend.position_analysis import PositionAnalysis
    from strategies.cn_a_uptrend_v3.position_analysis import add_price_paths

    dates = pd.bdate_range("2024-01-01", periods=6)
    close = pd.DataFrame({"A": [100.0, 110.0, 120.0, 80.0, 100.0, 100.0]}, index=dates)
    positions = pd.DataFrame({
        "position_id": ["P1"], "code": ["A"], "status": ["closed"],
        "entry_date": [dates[1]], "entry_open": [100.0], "mark_date": [pd.NaT],
    })
    reductions = pd.DataFrame({
        "position_id": ["P1"], "exit_date": [dates[4]], "exit_open": [70.0], "net_ret": [-0.30],
    })
    result = add_price_paths(PositionAnalysis(positions, reductions), close).positions.iloc[0]
    assert result["mfe_price"] == pytest.approx(0.20)
    assert result["mae_price"] == pytest.approx(-0.30)
    assert result["end_price"] == 70.0
    assert result["end_price_return"] == pytest.approx(-0.30)
    assert result["peak_to_end"] == pytest.approx(70.0 / 120.0 - 1.0)
    assert result["first_reduction_days"] == 3
    assert result["mfe_date"] == dates[2]
