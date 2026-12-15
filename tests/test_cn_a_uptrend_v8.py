"""A 股脉冲突破 v8：首次突破、短相对强度、快速退出与时间退出。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_uptrend_v3.data import CACHE_NAME
from strategies.cn_a_uptrend_v8.backtest import RuleParams, run_backtest
from strategies.cn_a_uptrend_v8.features import build_features


def _frames(codes: list[str], n: int = 9):
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame(100.0, index=dates, columns=codes)
    open_px = close.copy()
    pre_close = close.shift(1).fillna(close.iloc[0])
    amount = pd.DataFrame(100.0, index=dates, columns=codes)
    mask = pd.DataFrame(True, index=dates, columns=codes)
    suspension = pd.DataFrame(0, index=dates, columns=codes)
    return close, open_px, pre_close, amount, mask, suspension


def _industry(close: pd.DataFrame) -> pd.Series:
    return pd.Series({code: f"行业{i // 2}" for i, code in enumerate(close.columns)}, name="industry")


def _params(k: int = 1) -> RuleParams:
    return RuleParams(k=k, max_per_industry=min(2, k), initial_cash=1_000_000)


def _manual_features(close, mask, amount, industry, *, entries=None, ema_exits=None,
                     structure_exits=None, overrides=None):
    features = build_features(close, mask, amount, industry)

    def frame(value):
        return pd.DataFrame(float(value), index=close.index, columns=close.columns)

    def events(values):
        output = pd.DataFrame(False, index=close.index, columns=close.columns)
        for code, day in (values or {}).items():
            output.loc[close.index[day], code] = True
        return output

    entries = events(entries)
    features.sma20 = frame(90)
    features.previous_high20 = frame(99)
    features.breakout = pd.DataFrame(True, index=close.index, columns=close.columns)
    features.prior_breakouts5 = frame(0)
    features.first_breakout = entries
    features.r5 = frame(0.10)
    features.industry_r5 = frame(0.02)
    features.excess5 = frame(0.08)
    features.amount_ma20 = frame(100)
    features.amount_ratio = frame(2)
    features.candidates = entries
    features.ema3 = frame(101)
    features.ema8 = frame(100)
    features.ema_cross = events(ema_exits)
    features.previous_low3 = frame(99)
    features.structure_exit = events(structure_exits)
    for code, values in (overrides or {}).items():
        for name, value in values.items():
            getattr(features, name)[code] = value
    return features


def test_real_breakout_excludes_current_day_and_computes_industry_excess_and_amount() -> None:
    dates = pd.bdate_range("2023-01-02", periods=80)
    close = pd.DataFrame(100.0, index=dates, columns=["A", "B", "C", "D"])
    close.loc[dates[-1], "A"] = 112.0
    close.loc[dates[-3]:, "C"] = [105.0, 106.0, 110.0]
    amount = pd.DataFrame(100.0, index=dates, columns=close.columns)
    amount.loc[dates[-1], ["A", "C"]] = 250.0
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    industry = pd.Series({"A": "X", "B": "X", "C": "Y", "D": "Y"})
    features = build_features(close, mask, amount, industry)
    assert features.previous_high20["A"].iloc[-1] == 100
    assert features.r5["A"].iloc[-1] == pytest.approx(0.12)
    assert features.industry_r5["A"].iloc[-1] == pytest.approx(0.06)
    assert features.excess5["A"].iloc[-1] == pytest.approx(0.06)
    assert features.amount_ratio["A"].iloc[-1] == pytest.approx(2.5)
    assert bool(features.first_breakout["A"].iloc[-1])
    assert bool(features.candidates["A"].iloc[-1])
    assert bool(features.breakout["C"].iloc[-1])
    assert features.prior_breakouts5["C"].iloc[-1] > 0
    assert not bool(features.first_breakout["C"].iloc[-1])
    assert not bool(features.candidates["C"].iloc[-1])


def test_features_do_not_use_future_prices_or_amounts() -> None:
    dates = pd.bdate_range("2023-01-02", periods=100)
    close = pd.DataFrame({"A": 100 + np.arange(100) * 0.1, "B": 100.0}, index=dates)
    amount = pd.DataFrame({"A": np.arange(100) + 100.0, "B": 100.0}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    industry = pd.Series({"A": "X", "B": "X"})
    original = build_features(close, mask, amount, industry)
    cutoff = 70
    changed_close = close.copy()
    changed_amount = amount.copy()
    changed_close.iloc[cutoff + 1:] *= 3.0
    changed_amount.iloc[cutoff + 1:] *= 20.0
    updated = build_features(changed_close, mask, changed_amount, industry)
    for name in ("sma20", "previous_high20", "breakout", "prior_breakouts5", "first_breakout", "r5",
                 "industry_r5", "excess5", "amount_ma20", "amount_ratio", "candidates", "ema3", "ema8",
                 "ema_cross", "previous_low3", "structure_exit"):
        pd.testing.assert_frame_equal(getattr(original, name).iloc[:cutoff + 1],
                                      getattr(updated, name).iloc[:cutoff + 1])


def test_all_pulse_exclusion_reasons_are_audited() -> None:
    codes = ["good", "repeat", "below", "negative", "weak", "low_amount", "missing"]
    close, op, pc, amount, mask, suspension = _frames(codes)
    industry = _industry(close)
    overrides = {
        "repeat": {"prior_breakouts5": 1.0}, "below": {"sma20": 100.0},
        "negative": {"r5": -0.01}, "weak": {"excess5": 0.04},
        "low_amount": {"amount_ratio": 1.4},
        "missing": {"industry_r5": np.nan, "excess5": np.nan},
    }
    features = _manual_features(close, mask, amount, industry, entries={"good": 0}, overrides=overrides)
    result = run_backtest(close, op, pc, mask, amount, industry, _params(),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["good"]
    first = result.pulse_exclusions.loc[result.pulse_exclusions["signal_date"].eq(close.index[0])]
    assert first.set_index("code")["reason"].to_dict() == {
        "repeat": "repeat_breakout", "below": "below_sma20", "negative": "nonpositive_r5",
        "weak": "weak_relative_strength", "low_amount": "low_amount_ratio",
        "missing": "missing_industry_r5",
    }
    stats = result.selection_stats.iloc[0]
    assert stats["breakout_candidates"] == len(codes)
    assert stats["pulse_excluded"] == len(codes) - 1
    assert stats["eligible_candidates"] == 1


def test_t_plus_one_gap_above_three_percent_is_skipped_not_retried() -> None:
    close, op, pc, amount, mask, suspension = _frames(["A", "B"])
    industry = _industry(close)
    features = _manual_features(close, mask, amount, industry, entries={"A": 0, "B": 0})
    op.loc[close.index[1], "A"] = 104.0
    op.loc[close.index[1], "B"] = 102.0
    result = run_backtest(close, op, pc, mask, amount, industry, _params(k=2),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["B"]
    orders = result.selections.set_index("code")
    assert orders.loc["A", "status"] == "skipped" and orders.loc["A", "note"] == "gap_up"
    assert orders.loc["A", "entry_gap"] == pytest.approx(0.04)
    assert orders.loc["B", "status"] == "filled" and orders.loc["B", "entry_gap"] == pytest.approx(0.02)
    assert len(result.selections) == 2


def test_fast_exit_reasons_combine_and_time_exit_is_fifth_holding_day() -> None:
    close, op, pc, amount, mask, suspension = _frames(["A", "B", "C", "D"], 10)
    industry = _industry(close)
    features = _manual_features(
        close, mask, amount, industry, entries={"A": 0, "B": 0, "C": 0},
        ema_exits={"A": 2}, structure_exits={"A": 2, "B": 3},
    )
    result = run_backtest(close, op, pc, mask, amount, industry, _params(k=3),
                          suspension=suspension, features=features)
    reductions = result.reductions.set_index("code")
    assert reductions.loc["A", "exit_reason"] == "ema3_x_ema8|close_below_prev3_low"
    assert reductions.loc["A", "exit_date"] == close.index[3]
    assert reductions.loc["B", "exit_reason"] == "close_below_prev3_low"
    assert reductions.loc["B", "exit_date"] == close.index[4]
    assert reductions.loc["C", "exit_reason"] == "time_exit_5d"
    time_signal = result.exit_signals.set_index("code").loc["C"]
    assert time_signal["signal_date"] == close.index[5]
    assert time_signal["holding_days"] == 4
    assert reductions.loc["C", "exit_date"] == close.index[6]
    assert result.reductions["exit_fraction"].eq(1).all()
    assert result.reductions["remaining_fraction"].eq(0).all()
    assert result.positions.set_index("code")["holding_days"].to_dict() == {"A": 2, "B": 3, "C": 5}


def test_blocked_full_exit_retries_and_does_not_release_slot() -> None:
    close, op, pc, amount, mask, suspension = _frames(["A", "B"], 8)
    industry = _industry(close)
    features = _manual_features(
        close, mask, amount, industry, entries={"A": 0, "B": 2}, structure_exits={"A": 2},
    )
    op.loc[close.index[3], "A"] = 90.0
    op.loc[close.index[4], "A"] = 90.0
    pc.loc[close.index[4], "A"] = 90.0
    result = run_backtest(close, op, pc, mask, amount, industry, _params(),
                          suspension=suspension, features=features)
    assert result.positions["code"].tolist() == ["A"]
    reduction = result.reductions.iloc[0]
    assert reduction["exit_signal_date"] == close.index[2]
    assert reduction["exit_date"] == close.index[4]
    assert reduction["exit_delay_days"] == 1
    order_b = result.selections.loc[result.selections["code"].eq("B")].iloc[0]
    assert order_b["status"] == "skipped" and order_b["note"] == "no_slot_exit_blocked"
    assert result.daily.loc[close.index[3], "n"] == 1


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="EMA 窗口"):
        RuleParams(ema_fast=8, ema_slow=3)
    with pytest.raises(ValueError, match="最长持仓"):
        RuleParams(max_holding_days=0)
    with pytest.raises(ValueError, match="跳空上限"):
        RuleParams(max_entry_gap=-0.01)


def test_cli_report_and_position_analysis_end_to_end(tmp_path) -> None:
    from scripts.cn_backtest_uptrend_v8 import main

    dates = pd.bdate_range("2023-01-02", periods=140)
    codes = ["600000", "600001", "000001", "000002", "300001", "300002"]
    close = pd.DataFrame({code: np.full(len(dates), 100.0 + 3 * i) for i, code in enumerate(codes)}, index=dates)
    amount = pd.DataFrame(100.0, index=dates, columns=codes)
    for code, day in zip(codes[::2], (50, 70, 90)):
        base = close[code].iloc[0]
        close.loc[dates[day]:, code] = base * 1.12
        close.loc[dates[day + 2], code] = base * 1.11
        close.loc[dates[day + 3], code] = base * 1.10
        close.loc[dates[day + 4]:, code] = base * 1.08
        amount.loc[dates[day], code] = 250.0
    close.loc[dates[27], codes[0]] = np.nan
    close.loc[dates[47], codes[0]] = close[codes[0]].iloc[0] * 1.05
    panels = {
        "close": close, "open": close.copy(), "pre_close": close.shift(1).fillna(close.iloc[0]),
        "amount": amount, "suspension": pd.DataFrame(0, index=dates, columns=codes),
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
    assert main(["--cache", str(tmp_path), "--start", str(dates[30].date()),
                 "--end", str(dates[-1].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["filled_entries"] == 3 and summary["v8"]["closed_positions"] == 3
    assert summary["gap_up_skips"] == 0 and summary["pending_exit_signals"] == 0
    assert summary["rules"]["min_excess5"] == 0.05 and summary["rules"]["max_holding_days"] == 5
    assert "短动量与快进快出" in text and "成交额代理" in text
    assert "买入后的描述性远期收益" in text and "脉冲排除 CSV" in text
    assert "<summary>脉冲排除明细" not in text
    assert len(list((tmp_path / "report").glob("*.csv"))) == 18
    assert len(summary["artifacts"]["charts"]) == 7
    for chart in summary["artifacts"]["charts"]:
        assert (tmp_path / "report" / chart).stat().st_size > 1000
    selections = pd.read_csv(tmp_path / "report" / "selections_v8.csv", dtype={"code": str})
    filled = selections.loc[selections["status"].eq("filled")]
    assert (filled["r5"] > 0).all() and filled["excess5"].ge(0.05).all()
    assert filled["amount_ratio"].ge(1.5).all() and filled["entry_gap"].le(0.03).all()
    reductions = pd.read_csv(tmp_path / "report" / "reductions_v8.csv")
    assert reductions["exit_fraction"].eq(1).all() and reductions["holding_days"].le(5).all()

    from strategies.cn_a_uptrend_v8.position_analysis import write_position_analysis

    analysis_output = tmp_path / "position_analysis.md"
    mask = panels["universe"]
    analysis = write_position_analysis(
        tmp_path / "report", close, amount, mask, industry.set_index("code")["industry_name"], analysis_output,
    )
    assert len(analysis.positions) == 3 and len(analysis.reductions) == 3
    assert analysis.positions["entry_basis"].str.contains("首次").all()
    assert analysis.positions["entry_basis"].str.contains("量能代理").all()
    assert analysis.positions[["fwd_1d", "fwd_3d", "fwd_5d"]].notna().all().all()
    assert analysis.reductions["exit_basis"].str.len().gt(0).all()
    analysis_text = analysis_output.read_text(encoding="utf-8")
    assert "每笔持仓的买入依据与快速卖出时间线" in analysis_text
    assert all(position_id in analysis_text for position_id in analysis.positions["position_id"])
    assert (tmp_path / "position_analysis" / "position_details_v8.csv").exists()
    assert (tmp_path / "position_analysis" / "position_reductions_v8.csv").exists()
