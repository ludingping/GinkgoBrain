"""A 股上升趋势选股 v2：过热过滤与三级均线退出。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features, crossed_below
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features", "crossed_below",
           "position_stats", "run_backtest", "summarize_result"]
