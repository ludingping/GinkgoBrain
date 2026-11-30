"""v7 在 v3 趋势池上限制累计涨幅，并等待回调后重新站上 SMA10。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.features import FeaturePanel as V3FeaturePanel
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features
from strategies.cn_a_uptrend_v3.features import log_trend_r2, realized_volatility
from strategies.cn_a_uptrend_v2.features import sma


@dataclass
class FeaturePanel(V3FeaturePanel):
    previous_close: pd.DataFrame
    previous_sma10: pd.DataFrame
    sma10: pd.DataFrame
    sma20: pd.DataFrame
    bias20: pd.DataFrame
    drawdown20: pd.DataFrame
    sma20_slope5: pd.DataFrame
    reclaim_sma10: pd.DataFrame
    pullback_entry: pd.DataFrame


def pullback_features(close: pd.DataFrame, *, max_momentum120: float = 0.40,
                      max_sma20_bias: float = 0.08, min_pullback: float = 0.03,
                      max_pullback: float = 0.12, pullback_window: int = 20,
                      reclaim_window: int = 10, sma20_slope_lookback: int = 5) -> tuple[pd.DataFrame, ...]:
    if max_momentum120 <= 0 or max_sma20_bias < 0:
        raise ValueError("120 日动量上限必须为正，SMA20 乖离上限不能为负")
    if not 0 < min_pullback <= max_pullback < 1:
        raise ValueError("回调幅度必须满足 0 < 最小值 <= 最大值 < 1")
    if pullback_window < 2 or reclaim_window < 2 or sma20_slope_lookback < 1:
        raise ValueError("回调、重新站上和 SMA20 斜率窗口无效")
    sma10 = sma(close, reclaim_window)
    sma20 = sma(close, 20)
    previous_close = close.shift(1)
    previous_sma10 = sma10.shift(1)
    previous_valid = previous_close.notna() & previous_sma10.notna()
    current_valid = close.notna() & sma10.notna()
    reclaim = previous_close.le(previous_sma10) & close.gt(sma10)
    reclaim = reclaim.astype("boolean").where(previous_valid & current_valid)
    bias20 = close / sma20 - 1.0
    high20 = close.rolling(pullback_window, min_periods=pullback_window).max()
    drawdown20 = close / high20 - 1.0
    sma20_previous = sma20.shift(sma20_slope_lookback)
    sma20_slope5 = sma20 / sma20_previous - 1.0
    valid = (bias20.notna() & drawdown20.notna() & sma20_slope5.notna()
             & sma20_previous.gt(0) & reclaim.notna())
    location = (bias20.ge(0.0) & bias20.le(max_sma20_bias)
                & drawdown20.ge(-max_pullback) & drawdown20.le(-min_pullback)
                & sma20_slope5.gt(0))
    entry = (location & reclaim.eq(True)).astype("boolean").where(valid).fillna(False)
    return previous_close, previous_sma10, sma10, sma20, bias20, drawdown20, sma20_slope5, reclaim, entry


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, trend_n: int = 120,
                   slope_lookback: int = 20, momentum_n: int = 120, short_window: int = 5,
                   exit_windows: tuple[int, int, int] = (20, 60, 120), max_bias: float = 0.60,
                   smooth_n: int = 120, max_volatility: float = 0.50, min_trend_r2: float = 0.50,
                   max_momentum120: float = 0.40, max_sma20_bias: float = 0.08,
                   min_pullback: float = 0.03, max_pullback: float = 0.12,
                   pullback_window: int = 20, reclaim_window: int = 10,
                   sma20_slope_lookback: int = 5) -> FeaturePanel:
    v3 = build_v3_features(
        close, mask, trend_n=trend_n, slope_lookback=slope_lookback, momentum_n=momentum_n,
        short_window=short_window, exit_windows=exit_windows, max_bias=max_bias, smooth_n=smooth_n,
        max_volatility=max_volatility, min_trend_r2=min_trend_r2,
    )
    (previous_close, previous_sma10, sma10, sma20, bias20, drawdown20, sma20_slope5,
     reclaim, entry) = pullback_features(
        close, max_momentum120=max_momentum120, max_sma20_bias=max_sma20_bias,
        min_pullback=min_pullback, max_pullback=max_pullback, pullback_window=pullback_window,
        reclaim_window=reclaim_window, sma20_slope_lookback=sma20_slope_lookback,
    )
    momentum_cap = v3.base.momentum.le(max_momentum120)
    pullback_entry = (entry & momentum_cap).astype("boolean").where(v3.base.momentum.notna()).fillna(False)
    candidates = v3.candidates & pullback_entry.eq(True)
    return FeaturePanel(
        v3.base, candidates, v3.volatility, v3.trend_r2, v3.smooth, v3.score,
        previous_close, previous_sma10, sma10, sma20, bias20, drawdown20, sma20_slope5,
        reclaim, pullback_entry,
    )


__all__ = ["FeaturePanel", "build_features", "pullback_features", "log_trend_r2", "realized_volatility"]
