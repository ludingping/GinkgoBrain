"""A 股上升趋势选股 v7：限制累计涨幅并等待回调企稳。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features, pullback_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features", "pullback_features",
           "position_stats", "run_backtest", "summarize_result"]
