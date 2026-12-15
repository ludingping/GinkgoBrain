"""v6 保留 v5 入场特征，增加早期 SMA10/SMA50 退出特征。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v2.features import crossed_below, sma
from strategies.cn_a_uptrend_v5.features import FeaturePanel as V5FeaturePanel
from strategies.cn_a_uptrend_v5.features import build_features as build_v5_features
from strategies.cn_a_uptrend_v5.features import log_trend_r2, macd_features, realized_volatility


@dataclass
class FeaturePanel(V5FeaturePanel):
    early_short_ma: pd.DataFrame
    early_long_ma: pd.DataFrame
    early_cross: pd.DataFrame


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, trend_n: int = 120,
                   slope_lookback: int = 20, momentum_n: int = 120, short_window: int = 5,
                   exit_windows: tuple[int, int, int] = (20, 60, 120), max_bias: float = 0.60,
                   smooth_n: int = 120, max_volatility: float = 0.50, min_trend_r2: float = 0.50,
                   macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
                   early_short_window: int = 10, early_long_window: int = 50) -> FeaturePanel:
    v5 = build_v5_features(
        close, mask, trend_n=trend_n, slope_lookback=slope_lookback, momentum_n=momentum_n,
        short_window=short_window, exit_windows=exit_windows, max_bias=max_bias, smooth_n=smooth_n,
        max_volatility=max_volatility, min_trend_r2=min_trend_r2,
        macd_fast=macd_fast, macd_slow=macd_slow, macd_signal=macd_signal,
    )
    early_short = sma(close, early_short_window)
    early_long = sma(close, early_long_window)
    early_cross = crossed_below(early_short, early_long)
    return FeaturePanel(
        v5.base, v5.candidates, v5.volatility, v5.trend_r2, v5.smooth, v5.score,
        v5.dif, v5.dea, v5.macd_hist, v5.macd_bull_start,
        early_short, early_long, early_cross,
    )


__all__ = ["FeaturePanel", "build_features", "crossed_below", "log_trend_r2", "macd_features",
           "realized_volatility", "sma"]
