"""A 股上升趋势选股 v4：5% 止损与每日最多两只新股。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features",
           "position_stats", "run_backtest", "summarize_result"]
