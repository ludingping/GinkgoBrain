"""Unit tests for the zero-lookahead Kronos-base A-share dataset exporter & finetuning Dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.export_kronos_ashare_dataset import (
    format_kronos_kline_frame,
    split_stock_frame_temporally,
)
from scripts.finetune_kronos_ashare import (
    AShareKronosWindowDataset,
    normalize_window_causal,
)


def _make_clean_daily_frame(start: str = "2024-01-02", periods: int = 560) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range(start, periods=periods)
    closes = 50.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.018, size=periods))
    opens = closes * (1.0 + rng.normal(0.0, 0.004, size=periods))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=periods)))
    vols = rng.uniform(1e5, 5e5, size=periods)
    amts = closes * vols
    susp = np.zeros(periods, dtype=int)
    susp[15] = 1  # Inject a suspended bar to verify suspension filtering
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amts,
            "suspension": susp,
        },
        index=dates,
    )


def test_format_and_temporal_split_zero_lookahead() -> None:
    clean_df = _make_clean_daily_frame("2024-06-03", periods=460)
    kdf = format_kronos_kline_frame(clean_df)

    # Suspended bar must be filtered out and daily timestamps anchored to 15:00
    assert len(kdf) == 459
    assert int(kdf["hour"].iloc[0]) == 15
    assert int(kdf["minute"].iloc[0]) == 0

    tr_df, va_df, stats = split_stock_frame_temporally(
        kdf,
        train_start="2024-06-03",
        train_end="2025-12-31",
        val_end="2026-02-15",
        lookback=120,
        pred_len=5,
    )
    assert tr_df is not None and va_df is not None
    assert stats["train_windows"] > 100
    assert stats["val_windows"] > 10

    # Strict date isolation checks
    assert tr_df.index.max() <= pd.Timestamp("2025-12-31 23:59:59")
    assert va_df.index.max() <= pd.Timestamp("2026-02-15 23:59:59")

    # Every eligible validation target bar in va_df must be strictly AFTER 2025-12-31
    elig_dates = va_df.index[va_df["_is_target_eligible"] == 1]
    assert elig_dates.min() > pd.Timestamp("2025-12-31 23:59:59")

    # Dataset must yield exact (lookback + pred_len, 6) and (lookback + pred_len, 5) shapes
    val_ds = AShareKronosWindowDataset({"002594": va_df}, lookback=120, pred_len=5, stride=1)
    assert len(val_ds) == stats["val_windows"]
    x_win, s_win = val_ds[0]
    assert x_win.shape == (125, 6)
    assert s_win.shape == (125, 5)
    assert x_win.dtype == np.float32


def test_normalize_window_causal_ignores_future_horizon_spikes() -> None:
    """Verify Issue #227/#228 fix: future horizon spikes must never alter lookback normalization stats."""
    rng = np.random.default_rng(99)
    base_win = rng.normal(100.0, 2.0, size=(245, 6))
    base_win[:, 5] *= 1e8  # Large A-share turnover scale (~1e10 CNY)

    shocked_win = base_win.copy()
    shocked_win[240:, :] *= 50.0  # Extreme future shock in the 5-bar target horizon

    norm_a = normalize_window_causal(base_win, lookback=240, clip=5.0)
    norm_b = normalize_window_causal(shocked_win, lookback=240, clip=5.0)

    # First 240 lookback steps MUST be bit-for-bit identical regardless of future horizon values
    np.testing.assert_array_equal(norm_a[:240], norm_b[:240])
    assert np.all(np.isfinite(norm_b))
    assert float(np.max(np.abs(norm_b))) <= 5.0 + 1e-6
