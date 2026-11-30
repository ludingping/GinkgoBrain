"""v8 首次 20 日突破、5 日行业相对强度、成交额确认和快速退出特征。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class FeaturePanel:
    sma20: pd.DataFrame
    previous_high20: pd.DataFrame
    breakout: pd.DataFrame
    prior_breakouts5: pd.DataFrame
    first_breakout: pd.DataFrame
    r5: pd.DataFrame
    industry_r5: pd.DataFrame
    excess5: pd.DataFrame
    amount_ma20: pd.DataFrame
    amount_ratio: pd.DataFrame
    candidates: pd.DataFrame
    ema3: pd.DataFrame
    ema8: pd.DataFrame
    ema_cross: pd.DataFrame
    previous_low3: pd.DataFrame
    structure_exit: pd.DataFrame


def industry_return_5(r5: pd.DataFrame, mask: pd.DataFrame, industry: pd.Series) -> pd.DataFrame:
    if industry.index.duplicated().any():
        raise ValueError("行业映射的股票代码必须唯一")
    names = industry.reindex(r5.columns).fillna("").astype(str)
    valid = r5.where(mask.fillna(False).astype(bool) & names.ne(""))
    benchmarks = valid.T.groupby(names).mean().T
    expanded = benchmarks.reindex(columns=names.to_numpy())
    expanded.columns = r5.columns
    return expanded


def build_features(close: pd.DataFrame, mask: pd.DataFrame, amount: pd.DataFrame, industry: pd.Series, *,
                   breakout_window: int = 20, first_breakout_lookback: int = 5,
                   momentum_window: int = 5, min_excess5: float = 0.05,
                   amount_window: int = 20, min_amount_ratio: float = 1.5,
                   entry_sma_window: int = 20, ema_fast: int = 3, ema_slow: int = 8,
                   structure_window: int = 3) -> FeaturePanel:
    if min(breakout_window, momentum_window, amount_window, entry_sma_window, structure_window) < 2:
        raise ValueError("突破、动量、成交额、SMA 和价格结构窗口必须至少为 2")
    if first_breakout_lookback < 1 or not 0 < ema_fast < ema_slow:
        raise ValueError("首次突破回看或 EMA 窗口无效")
    if min_excess5 < 0 or min_amount_ratio <= 0:
        raise ValueError("相对强度下限不能为负，成交额放大倍数必须为正")
    sma20 = close.rolling(entry_sma_window, min_periods=entry_sma_window).mean()
    previous_high20 = close.shift(1).rolling(breakout_window, min_periods=breakout_window).max()
    breakout = close.gt(previous_high20) & previous_high20.notna()
    prior_breakouts5 = breakout.shift(1).rolling(first_breakout_lookback, min_periods=1).sum()
    first_breakout = breakout & prior_breakouts5.eq(0)
    r5 = close / close.shift(momentum_window) - 1.0
    industry_r5 = industry_return_5(r5, mask, industry)
    excess5 = r5 - industry_r5
    amount_ma20 = amount.shift(1).rolling(amount_window, min_periods=amount_window).mean()
    amount_ratio = (amount / amount_ma20).where(amount_ma20.gt(0))
    candidates = (
        mask.fillna(False).astype(bool) & first_breakout & close.gt(sma20)
        & r5.gt(0) & excess5.ge(min_excess5) & amount_ratio.ge(min_amount_ratio)
    ).fillna(False)
    ema3 = close.ewm(span=ema_fast, min_periods=ema_fast, adjust=False).mean()
    ema8 = close.ewm(span=ema_slow, min_periods=ema_slow, adjust=False).mean()
    previous_valid = ema3.shift(1).notna() & ema8.shift(1).notna()
    current_valid = ema3.notna() & ema8.notna()
    ema_cross = ema3.shift(1).ge(ema8.shift(1)) & ema3.lt(ema8)
    ema_cross = ema_cross.astype("boolean").where(previous_valid & current_valid).fillna(False)
    previous_low3 = close.shift(1).rolling(structure_window, min_periods=structure_window).min()
    structure_exit = close.lt(previous_low3) & previous_low3.notna()
    return FeaturePanel(
        sma20, previous_high20, breakout, prior_breakouts5, first_breakout, r5, industry_r5, excess5,
        amount_ma20, amount_ratio, candidates, ema3, ema8, ema_cross, previous_low3, structure_exit,
    )


__all__ = ["FeaturePanel", "build_features", "industry_return_5"]
