"""Unit tests for the 90-day Kronos + LightGBM causal walk-forward simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.simulate_kronos_lgbm_90d import (
    build_asymmetric_hysteresis_targets,
    build_stance_hysteresis_targets,
    build_threshold_targets,
    classify_stance,
    compute_causal_ema,
    run_causal_walkforward_predictions,
    simulate_execution,
    summarize_simulation,
)
from web.kronos_lgbm_service import KRONOS_FEATURE_META, TRAD_FEATURE_META


def _make_synthetic_dataset(n_rows: int = 90, seed: int = 7) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    cols = list(KRONOS_FEATURE_META.keys()) + list(TRAD_FEATURE_META.keys())
    data = rng.normal(0.0, 1.0, size=(n_rows, len(cols)))
    df = pd.DataFrame(data, columns=cols)
    rets = rng.normal(0.0005, 0.018, size=n_rows)
    closes = 100.0 * np.cumprod(1.0 + rets)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=n_rows)]
    return df, closes, dates


def test_strict_zero_lookahead_invariance() -> None:
    """Mutating future prices and features strictly after decision bar `t` must not alter `t`'s forecast."""
    df_a, closes_a, dates = _make_synthetic_dataset(n_rows=85, seed=42)
    horizon = 5
    target_t = 55

    steps_a, _ = run_causal_walkforward_predictions(
        df_a,
        closes_a,
        dates,
        decision_indices=[target_t],
        horizon=horizon,
    )

    # Corrupt everything strictly in the future (indices > target_t) with extreme shocks
    df_b = df_a.copy()
    closes_b = closes_a.copy()
    closes_b[target_t + 1 :] *= 5.0
    df_b.iloc[target_t + 1 :, :] = 999.0

    steps_b, _ = run_causal_walkforward_predictions(
        df_b,
        closes_b,
        dates,
        decision_indices=[target_t],
        horizon=horizon,
    )

    assert steps_a[0].hybrid_ret_pct == pytest.approx(steps_b[0].hybrid_ret_pct, abs=1e-12)
    assert steps_a[0].hybrid_bull_prob_pct == pytest.approx(steps_b[0].hybrid_bull_prob_pct, abs=1e-12)
    assert steps_a[0].trad_ret_pct == pytest.approx(steps_b[0].trad_ret_pct, abs=1e-12)
    assert steps_a[0].hybrid_stance == steps_b[0].hybrid_stance


def test_stance_hysteresis_and_threshold_rules() -> None:
    assert classify_stance(0.85, 60.0) == "bullish"
    assert classify_stance(-0.75, 40.0) == "bearish"
    assert classify_stance(0.85, 51.0) == "neutral"

    stances = ["neutral", "bullish", "neutral", "neutral", "bearish", "neutral", "bullish"]
    pos = build_stance_hysteresis_targets(stances, initial_pos=0.0)
    np.testing.assert_array_equal(pos, np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]))

    th_pos = build_threshold_targets(np.array([-0.2, 0.0, 0.15, 0.45]), threshold_pct=0.30)
    np.testing.assert_array_equal(th_pos, np.array([0.0, 0.0, 0.0, 1.0]))


def test_next_open_execution_accounting_and_limit_up_block() -> None:
    dates = list(pd.bdate_range("2026-10-12", periods=3))
    # Day 0: gap up +4% at open (100 -> 104), closes at 109.2 (+5% intraday from open).
    # Since initial_pos=0 and we buy at Day 0 open, we must NOT capture the +4% overnight gap,
    # only the +5% intraday move minus buy cost.
    # Day 1: holds continuously (open 108, close 114.66 -> +5% close-to-close).
    # Day 2: exits at open (open 112.3668, -2% overnight gap from 114.66), must bear overnight gap & sell cost.
    opens = np.array([104.0, 108.0, 112.3668])
    closes = np.array([109.2, 114.66, 120.0])
    targets = np.array([1.0, 1.0, 0.0])

    sim_gross = simulate_execution(
        dates=dates,
        opens=opens,
        closes=closes,
        prev_close_anchor=100.0,
        target_positions=targets,
        market="cnstock",
        symbol="002594",
        exec_mode="next_open",
        apply_costs=False,
        initial_pos=0.0,
    )
    # Gross Day 0: 109.2 / 104.0 = 1.05
    # Gross Day 1: 114.66 / 109.2 = 1.05 -> eq = 1.1025
    # Gross Day 2: 112.3668 / 114.66 = 0.98 -> eq = 1.1025 * 0.98 = 1.08045
    assert sim_gross["equity_gross"].iloc[0] == pytest.approx(1.05, rel=1e-9)
    assert sim_gross["equity_gross"].iloc[1] == pytest.approx(1.1025, rel=1e-9)
    assert sim_gross["equity_gross"].iloc[2] == pytest.approx(1.08045, rel=1e-9)

    # Limit-up at open (+10% for main-board 002594 >= 9.8% threshold) blocks buy order
    sim_blocked = simulate_execution(
        dates=[dates[0]],
        opens=np.array([110.0]),
        closes=np.array([110.0]),
        prev_close_anchor=100.0,
        target_positions=np.array([1.0]),
        market="cnstock",
        symbol="002594",
        exec_mode="next_open",
        apply_costs=True,
        initial_pos=0.0,
    )
    assert sim_blocked["pos"].iloc[0] == 0.0
    assert sim_blocked["trade_blocked"].iloc[0] == 1
    assert sim_blocked["equity_net"].iloc[0] == pytest.approx(1.0)

    stats = summarize_simulation(sim_gross)
    assert stats["days"] == 3
    assert stats["roundtrips"] == 1


def test_causal_ema_and_asymmetric_hysteresis_whipsaw_reduction() -> None:
    """Verify causal EMA has zero lookahead and asymmetric deadband suppresses 1-day MC sampling whipsaws."""
    raw_sig = np.array([0.0, 1.2, -0.65, 0.9, -0.70, 1.1, -1.8, -0.2])
    ema_a = compute_causal_ema(raw_sig, span=2)

    # Corrupt future entries > 4 and confirm indices <= 4 are bit-identical
    corrupted = raw_sig.copy()
    corrupted[5:] = 999.0
    ema_b = compute_causal_ema(corrupted, span=2)
    np.testing.assert_allclose(ema_a[:5], ema_b[:5], rtol=0.0, atol=1e-15)

    # Symmetric ±0.6 on raw_sig flip-flops on -0.65 and -0.70, whereas EMA2 + (+0.5 / -0.8) holds smoothly until -1.8
    raw_sym_pos = build_asymmetric_hysteresis_targets(raw_sig, entry_thr=0.6, exit_thr=-0.6)
    low_turn_pos = build_asymmetric_hysteresis_targets(ema_a, entry_thr=0.5, exit_thr=-0.8)

    raw_switches = int(np.sum(np.abs(np.diff(raw_sym_pos, prepend=0.0)) > 0.5))
    low_switches = int(np.sum(np.abs(np.diff(low_turn_pos, prepend=0.0)) > 0.5))
    assert low_switches < raw_switches
    # Enters at index 1 (ema=0.8 >= 0.5), stays long across noisy dips 2..5, exits at index 6 (-1.8 crash)
    np.testing.assert_array_equal(low_turn_pos, np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]))

