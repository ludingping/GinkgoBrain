"""A 股上升趋势选股与退出对照；全部使用合成行情。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategies.cn_a_trend_base.costs import buy_cost, sell_cost
from strategies.cn_a_uptrend.backtest import EXIT_ARMS, RuleParams, run_backtest
from strategies.cn_a_uptrend.features import atr, build_features, in_trend, strength, true_range
from strategies.cn_a_uptrend.metrics import exit_acceptance, trade_stats


def _frames(codes: list[str], n: int = 30, prices: dict[str, list[float]] | None = None):
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame(100.0, index=dates, columns=codes)
    if prices:
        for code, values in prices.items():
            close[code] = values
    open_px = close.copy()
    pre_close = close.shift(1).fillna(close.iloc[0])
    high = close + 1.0
    low = close - 1.0
    mask = pd.DataFrame(True, index=dates, columns=codes)
    suspension = pd.DataFrame(0, index=dates, columns=codes)
    return close, open_px, pre_close, high, low, mask, suspension


def _features(close: pd.DataFrame, mask: pd.DataFrame, *, candidates=None, momentum=None,
              trend_exit=None, atr_values=None):
    from strategies.cn_a_uptrend.features import FeaturePanel

    cand = pd.DataFrame(True, index=close.index, columns=close.columns) if candidates is None else candidates
    mom = pd.DataFrame({c: float(i) for i, c in enumerate(close.columns)}, index=close.index) if momentum is None else momentum
    tx = pd.DataFrame(False, index=close.index, columns=close.columns) if trend_exit is None else trend_exit
    av = pd.DataFrame(np.nan, index=close.index, columns=close.columns) if atr_values is None else atr_values
    return FeaturePanel(cand, mom, tx, av)


def _run(close, open_px, pre_close, mask, p, features, suspension=None):
    return run_backtest(close, open_px, pre_close, mask, p, suspension=suspension, features=features)


def _held(res, day: int) -> set[str]:
    row = res.weights.iloc[day]
    return set(row[row > 0].index)


def test_trend_momentum_and_atr_math() -> None:
    dates = pd.bdate_range("2024-01-01", periods=30)
    up = pd.Series(np.arange(30, dtype=float) + 100, index=dates)
    down = pd.Series(130.0 - np.arange(30, dtype=float), index=dates)
    close = pd.DataFrame({"UP": up, "DN": down})
    trend = in_trend(close, n=5, slope_lookback=3)
    assert trend["UP"].iloc[:7].isna().all()
    assert bool(trend["UP"].iloc[7]) and not bool(trend["DN"].iloc[-1])
    mom = strength(close, 10)
    assert mom["UP"].iloc[10] == pytest.approx(0.10)

    high = pd.DataFrame({"A": [11.0, 13.0, 12.0]})
    low = pd.DataFrame({"A": [9.0, 10.0, 11.0]})
    pre_close = pd.DataFrame({"A": [10.0, 12.0, 20.0]})
    tr = true_range(high, low, pre_close)
    assert tr["A"].tolist() == [2.0, 3.0, 9.0]
    values = pd.DataFrame({"A": np.arange(1.0, 16.0)})
    calculated = atr(values, values - 1.0, values - 1.0, 14)
    assert calculated["A"].iloc[13] == pytest.approx(1.0)


def test_candidates_require_trend_mask_and_momentum() -> None:
    close, _, pre_close, high, low, mask, _ = _frames(["A", "B"], 160)
    close["A"] = np.arange(160) + 100.0
    close["B"] = 260.0 - np.arange(160)
    high, low = close + 1, close - 1
    mask.loc[:, "B"] = False
    features = build_features(close, mask, high=high, low=low, pre_close=pre_close,
                              trend_n=5, slope_lookback=2, momentum_n=5, atr_n=3)
    assert bool(features.candidates["A"].iloc[-1])
    assert not bool(features.candidates["B"].iloc[-1])
    assert not features.candidates.iloc[:6].any().any()
    with pytest.raises(ValueError, match="不能用 close"):
        build_features(close, mask, need_atr=True)


def test_stable_top_k_and_full_slots_do_not_rotate() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A", "B", "C"])
    candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates.loc[:, "C"] = False
    candidates.loc[close.index[10]:, "C"] = True
    momentum = pd.DataFrame({"A": 0.8, "B": 0.8, "C": 1.0}, index=close.index)
    features = _features(close, mask, candidates=candidates, momentum=momentum)
    res = _run(close, op, pc, mask, RuleParams(k=2), features)
    assert list(res.selections.iloc[:2]["code"]) == ["A", "B"]
    assert _held(res, 1) == {"A", "B"}
    assert all(_held(res, d) == {"A", "B"} for d in range(11, 30))
    assert "C" not in set(res.trades["code"])


def test_t_plus_1_open_execution_and_cost() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A"], 12, {"A": [100.0, 110] + [110.0] * 10})
    op["A"] = [100.0, 105] + [110.0] * 10
    features = _features(close, mask)
    res = _run(close, op, pc, mask, RuleParams(k=1), features)
    assert res.daily["n"].iloc[0] == 0 and res.daily["n"].iloc[1] == 1
    assert res.trades.iloc[0]["signal_date"] == close.index[0]
    assert res.trades.iloc[0]["entry_date"] == close.index[1]
    assert res.daily["ret_gross"].iloc[1] == pytest.approx(110 / 105 - 1)
    assert res.daily["cost"].iloc[1] == pytest.approx(buy_cost())


@pytest.mark.parametrize("block", ["limit_up", "suspension", "missing_open"])
def test_unbuyable_entry_stays_cash(block: str) -> None:
    close, op, pc, _, _, mask, suspension = _frames(["A"], 8)
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    if block == "limit_up":
        op.loc[close.index[1], "A"] = 110.0
    elif block == "suspension":
        suspension.loc[close.index[1], "A"] = 1
    else:
        op.loc[close.index[1], "A"] = np.nan
    features = _features(close, mask, candidates=candidates)
    res = _run(close, op, pc, mask, RuleParams(k=1), features, suspension)
    assert res.trades.empty
    assert res.daily["cash"].eq(1.0).all()
    assert res.daily["turnover"].eq(0.0).all()


@pytest.mark.parametrize("arm,days", [("fixed20", 20), ("fixed60", 60)])
def test_fixed_holding_exits_next_open(arm: str, days: int) -> None:
    close, op, pc, _, _, mask, _ = _frames(["A"], days + 5)
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    features = _features(close, mask, candidates=candidates)
    res = _run(close, op, pc, mask, RuleParams(k=1, exit_arm=arm), features)
    trade = res.trades.iloc[0]
    assert trade["entry_date"] == close.index[1]
    assert trade["exit_date"] == close.index[days + 1]
    assert trade["holding_days"] == days
    assert trade["exit_reason"] == arm


def test_trend_exit_and_persistent_blocked_sell() -> None:
    prices = [100.0] * 6 + [90.0] * 6
    close, op, pc, _, _, mask, _ = _frames(["600000"], 12, {"600000": prices})
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "600000"] = True
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[5], "600000"] = True
    features = _features(close, mask, candidates=candidates, trend_exit=tx)
    res = _run(close, op, pc, mask, RuleParams(k=1, exit_arm="trend60"), features)
    trade = res.trades.iloc[0]
    assert trade["exit_date"] == close.index[7]
    assert trade["exit_reason"] == "trend"
    assert res.daily["n"].iloc[6] == 1 and res.daily["n"].iloc[7] == 0


def test_atr_exit_exact_threshold_and_entry_high_watermark() -> None:
    def run(last: float):
        prices = [100.0, 100, 120, 119, 110, last, last, last]
        close, op, pc, _, _, mask, _ = _frames(["A"], 8, {"A": prices})
        candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
        candidates.loc[close.index[0], "A"] = True
        av = pd.DataFrame(5.0, index=close.index, columns=close.columns)
        features = _features(close, mask, candidates=candidates, atr_values=av)
        return _run(close, op, pc, mask, RuleParams(k=1, exit_arm="atr3"), features)

    hit = run(105.0)
    assert hit.trades.iloc[0]["exit_date"] == hit.daily.index[6]
    assert hit.trades.iloc[0]["exit_reason"] == "atr"
    miss = run(105.1)
    assert miss.trades.iloc[0]["exit_reason"] == "open"


def test_combined_exit_has_deterministic_reason_priority() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A"], 10)
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[4], "A"] = True
    av = pd.DataFrame(100.0, index=close.index, columns=close.columns)
    features = _features(close, mask, candidates=candidates, trend_exit=tx, atr_values=av)
    res = _run(close, op, pc, mask, RuleParams(k=1, exit_arm="trend60_atr3"), features)
    assert res.trades.iloc[0]["exit_reason"] == "trend"


def test_weekly_refill_after_exit() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A", "B", "C"], 12)
    momentum = pd.DataFrame({"A": 0.9, "B": 0.8, "C": 0.7}, index=close.index)
    candidates = pd.DataFrame(True, index=close.index, columns=close.columns)
    candidates.loc[close.index[3]:, "B"] = False
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[3], "B"] = True
    features = _features(close, mask, candidates=candidates, momentum=momentum, trend_exit=tx)
    res = _run(close, op, pc, mask, RuleParams(k=2, exit_arm="trend60", entry_every=5), features)
    assert _held(res, 4) == {"A"}
    assert _held(res, 5) == {"A"}
    assert _held(res, 6) == {"A", "C"}


def test_portfolio_accounting_and_trade_net_return() -> None:
    prices = [100.0] * 5 + [90.0] + [90.0] * 20
    close, op, pc, _, _, mask, _ = _frames(["A"], 26, {"A": prices})
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[4], "A"] = True
    features = _features(close, mask, candidates=candidates, trend_exit=tx)
    res = _run(close, op, pc, mask, RuleParams(k=1, exit_arm="trend60"), features)
    np.testing.assert_allclose(res.daily["ret_net"], res.daily["ret_gross"] - res.daily["cost"])
    np.testing.assert_allclose(res.weights.sum(axis=1) + res.daily["cash"], 1.0)
    trade = res.trades.iloc[0]
    assert trade["gross_ret"] == pytest.approx(-0.1)
    assert trade["net_ret"] == pytest.approx(90 * (1 - sell_cost(close.index[5])) / (100 * (1 + buy_cost())) - 1)
    assert trade_stats(res.trades)["closed_trades"] == 1


def test_open_trades_excluded_and_exit_acceptance() -> None:
    trades = pd.DataFrame({
        "exit_date": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.NaT],
        "net_ret": [0.1, -0.05, np.nan], "holding_days": [10, 20, np.nan],
    })
    stats = trade_stats(trades)
    assert stats["closed_trades"] == 2 and stats["win_rate"] == 0.5
    assert stats["profit_factor"] == pytest.approx(2.0) and stats["avg_holding_days"] == 15
    base = {"total_return": 0.2, "max_drawdown": -0.2, "calmar": 0.5, "turnover_yr": 3.0}
    good = {"total_return": 0.18, "max_drawdown": -0.15, "calmar": 0.7, "turnover_yr": 8.0}
    assert exit_acceptance(good, base) == "PASS"
    assert exit_acceptance({**good, "turnover_yr": 12.1}, base) == "FAIL(turnover)"
    assert exit_acceptance({**good, "calmar": 0.4}, base) == "FAIL(calmar)"


def test_all_arms_share_first_selection() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A", "B"], 25)
    features = _features(close, mask, atr_values=pd.DataFrame(1.0, index=close.index, columns=close.columns))
    results = [_run(close, op, pc, mask, RuleParams(k=2, exit_arm=arm), features) for arm in EXIT_ARMS]
    first = [res.selections.loc[res.selections["signal_date"] == close.index[0], "code"].tolist() for res in results]
    assert all(codes == ["B", "A"] for codes in first)


def test_cli_end_to_end_on_synthetic_cache(tmp_path: Path) -> None:
    from scripts.cn_backtest_uptrend import main

    dates = pd.bdate_range("2023-01-02", periods=240)
    codes = ["600000", "600001", "000001", "000002"]
    close = pd.DataFrame({c: np.arange(len(dates), dtype=float) + 100 + i for i, c in enumerate(codes)}, index=dates)
    panels = {
        "close": close,
        "open": close.copy(),
        "pre_close": close.shift(1).fillna(close.iloc[0]),
        "high": close + 1.0,
        "low": close - 1.0,
        "suspension": pd.DataFrame(0, index=dates, columns=codes),
        "universe": pd.DataFrame(True, index=dates, columns=codes),
    }
    for name, frame in panels.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    report = tmp_path / "report.md"
    assert main(["--cache", str(tmp_path), "--start", str(dates[150].date()),
                 "--end", str(dates[220].date()), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert all(arm in text for arm in EXIT_ARMS)
    assert str(dates[150].date()) in text
    summary = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert set(summary["arms"]) == set(EXIT_ARMS)
    assert summary["trading_days"] == 71
    assert summary["first_selections"]
    assert summary["initial_capital"] == 1_000_000
    assert "完整交易与收益明细" in text and "全部模拟交易" in text and "每日组合与收益" in text
    asset_dir = tmp_path / "report"
    for chart in summary["artifacts"]["charts"]:
        assert (asset_dir / chart).stat().st_size > 1000
    for arm in EXIT_ARMS:
        daily = pd.read_csv(asset_dir / f"daily_{arm}.csv")
        assert len(daily) == 71
        assert {"equity", "daily_pnl", "cum_return", "drawdown", "cost_value"} <= set(daily.columns)
        for prefix in ("trades", "selections", "open_positions", "stock_stats", "exit_stats"):
            assert (asset_dir / f"{prefix}_{arm}.csv").exists()
    trades = pd.read_csv(asset_dir / "trades_fixed20.csv")
    assert not trades.empty
    assert {"entry_open", "entry_value", "exit_open", "exit_value", "net_pnl", "net_ret"} <= set(trades.columns)
    assert (asset_dir / "monthly_returns.csv").exists() and (asset_dir / "yearly_returns.csv").exists()



def _closed_detailed_result(initial_cash: float = 100_000.0):
    prices = [100.0] * 5 + [90.0] + [90.0] * 20
    close, op, pc, _, _, mask, _ = _frames(["300000"], 26, {"300000": prices})
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "300000"] = True
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[4], "300000"] = True
    features = _features(close, mask, candidates=candidates, trend_exit=tx)
    return _run(close, op, pc, mask, RuleParams(k=1, exit_arm="trend60", initial_cash=initial_cash), features)


def test_detailed_trade_accounting_matches_cash_and_costs() -> None:
    res = _closed_detailed_result()
    trade = res.trades.iloc[0]
    assert trade["entry_open"] == 100 and trade["entry_value"] == 100_000
    assert trade["entry_cost"] == pytest.approx(125.0)
    assert trade["exit_open"] == 90 and trade["exit_value"] == 90_000
    assert trade["exit_cost"] == pytest.approx(157.5)
    assert trade["gross_pnl"] == -10_000 and trade["net_pnl"] == pytest.approx(-10_282.5)
    assert trade["net_ret"] == pytest.approx(-10_282.5 / 100_125)
    assert trade["exit_signal_date"] == res.daily.index[4] and trade["exit_delay_days"] == 0
    assert res.daily["equity"].iloc[-1] == pytest.approx(89_717.5)
    assert res.daily["cost_value"].sum() == pytest.approx(282.5)
    assert res.daily["daily_pnl"].sum() == pytest.approx(89_717.5 - 100_000)
    selection = res.selections.iloc[0]
    assert selection["status"] == "filled" and selection["entry_value"] == 100_000


def test_delayed_exit_preserves_signal_date_and_counts_extra_days() -> None:
    prices = [100.0] * 6 + [90.0] * 6
    close, op, pc, _, _, mask, _ = _frames(["600000"], 12, {"600000": prices})
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "600000"] = True
    tx = pd.DataFrame(False, index=close.index, columns=close.columns)
    tx.loc[close.index[5], "600000"] = True
    features = _features(close, mask, candidates=candidates, trend_exit=tx)
    res = _run(close, op, pc, mask, RuleParams(k=1, exit_arm="trend60", initial_cash=100_000), features)
    trade = res.trades.iloc[0]
    assert trade["exit_signal_date"] == close.index[5]
    assert trade["exit_date"] == close.index[7] and trade["exit_delay_days"] == 1


@pytest.mark.parametrize("block,note", [("limit_up", "limit_up"), ("suspension", "suspension"),
                                        ("missing_open", "missing_open")])
def test_selection_records_unfilled_reason(block: str, note: str) -> None:
    close, op, pc, _, _, mask, suspension = _frames(["A"], 8)
    candidates = pd.DataFrame(False, index=close.index, columns=close.columns)
    candidates.loc[close.index[0], "A"] = True
    if block == "limit_up":
        op.loc[close.index[1], "A"] = 110.0
    elif block == "suspension":
        suspension.loc[close.index[1], "A"] = 1
    else:
        op.loc[close.index[1], "A"] = np.nan
    features = _features(close, mask, candidates=candidates)
    res = _run(close, op, pc, mask, RuleParams(k=1), features, suspension)
    assert res.selections.iloc[0]["status"] == "skipped"
    assert res.selections.iloc[0]["note"] == note


def test_open_position_marks_reconcile_to_final_equity() -> None:
    close, op, pc, _, _, mask, _ = _frames(["A"], 6, {"A": [100, 100, 100, 100, 100, 110]})
    features = _features(close, mask)
    res = _run(close, op, pc, mask, RuleParams(k=1, initial_cash=100_000), features)
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "open" and trade["mark_date"] == close.index[-1]
    assert trade["mark_close"] == 110 and trade["market_value"] == pytest.approx(110_000)
    assert trade["mark_pnl"] == pytest.approx(10_000) and trade["mark_ret"] == pytest.approx(0.10)
    assert trade["market_value"] == pytest.approx(res.weights["A"].iloc[-1] * res.daily["equity"].iloc[-1])
    assert res.daily["equity"].iloc[-1] == pytest.approx(109_875)
    assert trade_stats(res.trades)["closed_trades"] == 0


def test_period_returns_and_group_stats_use_actual_values() -> None:
    from strategies.cn_a_uptrend.reporting import enrich_daily, period_returns, trade_group_stats

    res = _closed_detailed_result()
    daily = enrich_daily(res.daily, 100_000)
    monthly = period_returns({"arm": daily}, "M")
    compounded = (1.0 + monthly["arm"]).prod() - 1.0
    assert compounded == pytest.approx(daily["equity"].iloc[-1] / 100_000 - 1.0)
    assert daily["cum_return"].iloc[-1] == pytest.approx(compounded)
    assert daily["drawdown"].min() <= 0
    stats = trade_group_stats(res.trades, "code")
    assert stats.iloc[0]["code"] == "300000" and stats.iloc[0]["net_pnl"] == pytest.approx(-10_282.5)
