"""上升趋势选股与退出所需的时点特征。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.cn_a_sector_rotation.features import below_sma, in_trend, sma, strength


@dataclass
class FeaturePanel:
    candidates: pd.DataFrame
    momentum: pd.DataFrame
    trend_exit: pd.DataFrame
    atr: pd.DataFrame | None = None


def true_range(high: pd.DataFrame, low: pd.DataFrame, pre_close: pd.DataFrame) -> pd.DataFrame:
    values = np.maximum.reduce([
        (high - low).to_numpy(float),
        (high - pre_close).abs().to_numpy(float),
        (low - pre_close).abs().to_numpy(float),
    ])
    return pd.DataFrame(values, index=high.index, columns=high.columns)


def atr(high: pd.DataFrame, low: pd.DataFrame, pre_close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    return true_range(high, low, pre_close).rolling(n, min_periods=n).mean()


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, high: pd.DataFrame | None = None,
                   low: pd.DataFrame | None = None, pre_close: pd.DataFrame | None = None,
                   trend_n: int = 120, slope_lookback: int = 20, momentum_n: int = 120,
                   exit_trend_n: int = 60, atr_n: int = 14, need_atr: bool = True) -> FeaturePanel:
    momentum = strength(close, momentum_n)
    trend = in_trend(close, trend_n, slope_lookback)
    candidates = (trend.fillna(False).astype(bool) & mask & momentum.notna())
    atr_values = None
    if need_atr:
        if high is None or low is None or pre_close is None:
            raise ValueError("ATR 退出需要 high、low、pre_close，不能用 close 代替")
        atr_values = atr(high, low, pre_close, atr_n)
    return FeaturePanel(candidates, momentum, below_sma(close, exit_trend_n), atr_values)


__all__ = ["FeaturePanel", "true_range", "atr", "build_features", "sma", "in_trend", "strength", "below_sma"]
