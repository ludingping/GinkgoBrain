"""v3 的平稳趋势过滤与风险调整动量特征。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v2.features import build_features as build_v2_features


@dataclass
class FeaturePanel:
    base: V2FeaturePanel
    candidates: pd.DataFrame
    volatility: pd.DataFrame
    trend_r2: pd.DataFrame
    smooth: pd.DataFrame
    score: pd.DataFrame


def realized_volatility(close: pd.DataFrame, window: int = 120) -> pd.DataFrame:
    if window < 2:
        raise ValueError("波动率窗口至少为 2")
    returns = close.pct_change(fill_method=None)
    return returns.rolling(window, min_periods=window).std() * np.sqrt(252.0)


def log_trend_r2(close: pd.DataFrame, window: int = 120) -> pd.DataFrame:
    """滚动窗口内 log(close) 对 0..N-1 线性回归的 R²，全部使用当时及历史数据。"""
    if window < 2:
        raise ValueError("趋势拟合窗口至少为 2")
    y = np.log(close.where(close > 0))
    time = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    rolling_y = y.rolling(window, min_periods=window).sum()
    rolling_yy = y.pow(2).rolling(window, min_periods=window).sum()
    rolling_ty = y.mul(time, axis=0).rolling(window, min_periods=window).sum()
    window_start = time - window + 1
    local_xy = rolling_ty - rolling_y.mul(window_start, axis=0)
    sum_x = window * (window - 1) / 2.0
    var_x = window * (window * window - 1) / 12.0
    covariance = local_xy - sum_x * rolling_y / window
    var_y = rolling_yy - rolling_y.pow(2) / window
    denominator = var_x * var_y
    r2 = covariance.pow(2).div(denominator.where(denominator > 1e-20))
    return r2.clip(lower=0.0, upper=1.0).where(y.notna())


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, trend_n: int = 120,
                   slope_lookback: int = 20, momentum_n: int = 120, short_window: int = 5,
                   exit_windows: tuple[int, int, int] = (20, 60, 120), max_bias: float = 0.60,
                   smooth_n: int = 120, max_volatility: float = 0.50,
                   min_trend_r2: float = 0.50) -> FeaturePanel:
    base = build_v2_features(
        close, mask, trend_n=trend_n, slope_lookback=slope_lookback, momentum_n=momentum_n,
        short_window=short_window, exit_windows=exit_windows, max_bias=max_bias,
    )
    volatility = realized_volatility(close, smooth_n)
    trend_r2 = log_trend_r2(close, smooth_n)
    valid = volatility.notna() & trend_r2.notna()
    smooth = (volatility.le(max_volatility) & trend_r2.ge(min_trend_r2)).astype("boolean").where(valid)
    candidates = base.candidates & smooth.eq(True).fillna(False)
    score = (base.momentum / volatility).where(volatility.gt(0))
    return FeaturePanel(base, candidates, volatility, trend_r2, smooth, score)


__all__ = ["FeaturePanel", "build_features", "realized_volatility", "log_trend_r2"]
