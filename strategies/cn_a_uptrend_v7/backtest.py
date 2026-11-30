"""v7 固定累计涨幅、短期位置和回调企稳入场，保持 v3 退出与仓位规则。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import (
    BacktestResult,
    PULLBACK_SELECTION_COLS,
    SELECTION_COLS as V3_SELECTION_COLS,
    RuleParams as V3RuleParams,
)
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from .features import FeaturePanel, build_features

SELECTION_COLS = [*V3_SELECTION_COLS[:9], *PULLBACK_SELECTION_COLS, *V3_SELECTION_COLS[9:]]


@dataclass(frozen=True)
class RuleParams(V3RuleParams):
    max_momentum120: float = 0.40
    max_sma20_bias: float = 0.08
    min_pullback: float = 0.03
    max_pullback: float = 0.12
    pullback_window: int = 20
    reclaim_window: int = 10
    sma20_slope_lookback: int = 5
    require_pullback_entry: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_momentum120 <= 0 or self.max_sma20_bias < 0:
            raise ValueError("120 日动量上限必须为正，SMA20 乖离上限不能为负")
        if not 0 < self.min_pullback <= self.max_pullback < 1:
            raise ValueError("回调幅度必须满足 0 < 最小值 <= 最大值 < 1")
        if self.pullback_window < 2 or self.reclaim_window < 2 or self.sma20_slope_lookback < 1:
            raise ValueError("回调、重新站上和 SMA20 斜率窗口无效")


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, industry: pd.Series, params: RuleParams = RuleParams(), *,
                 suspension: pd.DataFrame | None = None, features: FeaturePanel | None = None,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    if features is None:
        features = build_features(
            close, mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
            momentum_n=params.momentum_n, short_window=params.short_window,
            exit_windows=params.exit_windows, max_bias=params.max_bias, smooth_n=params.smooth_n,
            max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
            max_momentum120=params.max_momentum120, max_sma20_bias=params.max_sma20_bias,
            min_pullback=params.min_pullback, max_pullback=params.max_pullback,
            pullback_window=params.pullback_window, reclaim_window=params.reclaim_window,
            sma20_slope_lookback=params.sma20_slope_lookback,
        )
    return run_v3_backtest(
        close, open_px, pre_close, mask, industry, params,
        suspension=suspension, features=features, start=start,
    )


__all__ = ["BacktestResult", "RuleParams", "SELECTION_COLS", "run_backtest"]
