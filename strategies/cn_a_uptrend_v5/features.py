"""v5 在 v3 平稳趋势特征上增加 MACD 牛市参考起点。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.features import FeaturePanel as V3FeaturePanel
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features
from strategies.cn_a_uptrend_v3.features import log_trend_r2, realized_volatility


@dataclass
class FeaturePanel(V3FeaturePanel):
    dif: pd.DataFrame
    dea: pd.DataFrame
    macd_hist: pd.DataFrame
    macd_bull_start: pd.DataFrame


def macd_features(close: pd.DataFrame, fast: int = 12, slow: int = 26,
                  signal: int = 9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < fast < slow or signal < 1:
        raise ValueError("MACD 窗口必须满足 0 < fast < slow 且 signal >= 1")
    ema_fast = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, min_periods=signal, adjust=False).mean()
    macd_hist = 2.0 * (dif - dea)
    previous_valid = dif.shift(1).notna() & dea.shift(1).notna()
    current_valid = dif.notna() & dea.notna()
    bull_start = dif.shift(1).le(dea.shift(1)) & dif.gt(dea)
    bull_start = bull_start.astype("boolean").where(previous_valid & current_valid)
    return dif, dea, macd_hist, bull_start


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, trend_n: int = 120,
                   slope_lookback: int = 20, momentum_n: int = 120, short_window: int = 5,
                   exit_windows: tuple[int, int, int] = (20, 60, 120), max_bias: float = 0.60,
                   smooth_n: int = 120, max_volatility: float = 0.50, min_trend_r2: float = 0.50,
                   macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9) -> FeaturePanel:
    v3 = build_v3_features(
        close, mask, trend_n=trend_n, slope_lookback=slope_lookback, momentum_n=momentum_n,
        short_window=short_window, exit_windows=exit_windows, max_bias=max_bias, smooth_n=smooth_n,
        max_volatility=max_volatility, min_trend_r2=min_trend_r2,
    )
    dif, dea, macd_hist, bull_start = macd_features(close, macd_fast, macd_slow, macd_signal)
    candidates = v3.candidates & bull_start.eq(True).fillna(False)
    return FeaturePanel(
        v3.base, candidates, v3.volatility, v3.trend_r2, v3.smooth, v3.score,
        dif, dea, macd_hist, bull_start,
    )


__all__ = ["FeaturePanel", "build_features", "macd_features", "log_trend_r2", "realized_volatility"]
