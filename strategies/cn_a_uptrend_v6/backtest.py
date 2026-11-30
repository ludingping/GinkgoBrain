"""v6 保留 v5 入场，启用前 20 日减半、之后 SMA5/SMA20 清仓。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import BacktestResult
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from strategies.cn_a_uptrend_v5.backtest import RuleParams as V5RuleParams
from strategies.cn_a_uptrend_v5.backtest import SELECTION_COLS
from .features import FeaturePanel, build_features


@dataclass(frozen=True)
class RuleParams(V5RuleParams):
    early_holding_days: int = 20
    early_short_window: int = 10
    early_long_window: int = 50
    late_window: int = 20
    exit_mode: str = "early_half_late_full"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.early_holding_days < 1:
            raise ValueError("早期持仓窗口至少为 1 个交易日")
        if not 0 < self.early_short_window < self.early_long_window:
            raise ValueError("早期退出均线必须满足短窗口小于长窗口")
        if self.late_window <= self.short_window or self.late_window not in self.exit_windows:
            raise ValueError("后期退出均线必须大于短均线且包含在共享均线特征中")
        if self.exit_mode != "early_half_late_full":
            raise ValueError("v6 仅支持 early_half_late_full 退出模式")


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
            early_short_window=params.early_short_window, early_long_window=params.early_long_window,
        )
    return run_v3_backtest(
        close, open_px, pre_close, mask, industry, params,
        suspension=suspension, features=features, start=start,
    )


__all__ = ["BacktestResult", "RuleParams", "SELECTION_COLS", "run_backtest"]
