"""v4 在共享回测引擎上启用收盘止损和每日建仓上限。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams as V3RuleParams
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest
from strategies.cn_a_uptrend_v3.features import FeaturePanel


@dataclass(frozen=True)
class RuleParams(V3RuleParams):
    stop_loss_pct: float = 0.05
    max_daily_entries: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 < self.stop_loss_pct < 1:
            raise ValueError("止损比例必须在 0 与 1 之间")
        if self.max_daily_entries < 1 or self.max_daily_entries > self.k:
            raise ValueError("每日建仓上限必须在 1 与总槽位之间")


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, industry: pd.Series, params: RuleParams = RuleParams(), *,
                 suspension: pd.DataFrame | None = None, features: FeaturePanel | None = None,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    return run_v3_backtest(
        close, open_px, pre_close, mask, industry, params,
        suspension=suspension, features=features, start=start,
    )


__all__ = ["BacktestResult", "RuleParams", "run_backtest"]
