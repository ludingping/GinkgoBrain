"""v9 固定浮盈激活和峰值回撤参数，复用 v3 全部其他规则。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams as V3RuleParams
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from .features import FeaturePanel, build_features


@dataclass(frozen=True)
class RuleParams(V3RuleParams):
    profit_trailing_activation: float = 0.10
    profit_trailing_drawdown: float = 0.08

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.profit_trailing_activation <= 0 or not 0 < self.profit_trailing_drawdown < 1:
            raise ValueError("浮盈激活比例必须为正，峰值回撤比例必须在 0 与 1 之间")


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
        )
    return run_v3_backtest(
        close, open_px, pre_close, mask, industry, params,
        suspension=suspension, features=features, start=start,
    )


__all__ = ["BacktestResult", "RuleParams", "run_backtest"]
