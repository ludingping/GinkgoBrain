"""v5 在共享回测引擎上启用每日建仓上限和 MACD 牛市起点，不启用止损。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams as V3RuleParams
from strategies.cn_a_uptrend_v3.backtest import SELECTION_COLS as V3_SELECTION_COLS
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from .features import FeaturePanel, build_features

SELECTION_COLS = [*V3_SELECTION_COLS[:9], "dif", "dea", "macd_hist", *V3_SELECTION_COLS[9:]]


@dataclass(frozen=True)
class RuleParams(V3RuleParams):
    max_daily_entries: int = 2
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    require_macd_bull_start: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_daily_entries < 1 or self.max_daily_entries > self.k:
            raise ValueError("每日建仓上限必须在 1 与总槽位之间")
        if not 0 < self.macd_fast < self.macd_slow or self.macd_signal < 1:
            raise ValueError("MACD 窗口必须满足 0 < fast < slow 且 signal >= 1")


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
            macd_fast=params.macd_fast, macd_slow=params.macd_slow, macd_signal=params.macd_signal,
        )
    return run_v3_backtest(
        close, open_px, pre_close, mask, industry, params,
        suspension=suspension, features=features, start=start,
    )


__all__ = ["BacktestResult", "RuleParams", "SELECTION_COLS", "run_backtest"]
