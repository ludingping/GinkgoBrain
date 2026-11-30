"""v2 的建仓乖离过滤与 SMA 下穿特征。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_sector_rotation.features import sma
from strategies.cn_a_uptrend.features import build_features as build_v1_features


@dataclass
class FeaturePanel:
    candidates: pd.DataFrame
    trend_candidates: pd.DataFrame
    momentum: pd.DataFrame
    bias: pd.DataFrame
    overheated: pd.DataFrame
    crosses: dict[int, pd.DataFrame]
    short_ma: pd.DataFrame
    long_mas: dict[int, pd.DataFrame]


def crossed_below(short: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    previous_valid = short.shift(1).notna() & long.shift(1).notna()
    current_valid = short.notna() & long.notna()
    cross = short.shift(1).ge(long.shift(1)) & short.lt(long)
    return cross.astype("boolean").where(previous_valid & current_valid)


def build_features(close: pd.DataFrame, mask: pd.DataFrame, *, trend_n: int = 120,
                   slope_lookback: int = 20, momentum_n: int = 120, short_window: int = 5,
                   exit_windows: tuple[int, int, int] = (20, 60, 120),
                   max_bias: float = 0.60) -> FeaturePanel:
    base = build_v1_features(
        close, mask, trend_n=trend_n, slope_lookback=slope_lookback,
        momentum_n=momentum_n, exit_trend_n=exit_windows[-1], need_atr=False,
    )
    trend_candidates = base.candidates.fillna(False).astype(bool)
    short_ma = sma(close, short_window)
    long_mas = {window: sma(close, window) for window in exit_windows}
    anchor = long_mas[exit_windows[-1]]
    bias = short_ma / anchor - 1.0
    valid_bias = short_ma.notna() & anchor.notna() & anchor.gt(0)
    overheated = bias.gt(max_bias).astype("boolean").where(valid_bias)
    candidates = trend_candidates & overheated.eq(False).fillna(False)
    crosses = {window: crossed_below(short_ma, long_mas[window]) for window in exit_windows}
    return FeaturePanel(candidates, trend_candidates, base.momentum, bias, overheated, crosses, short_ma, long_mas)


__all__ = ["FeaturePanel", "build_features", "crossed_below", "sma"]
