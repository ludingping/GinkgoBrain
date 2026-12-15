"""A 股上升趋势选股 v6：MACD 起点入场与前 20 日/之后分段退出。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features, macd_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features", "macd_features",
           "position_stats", "run_backtest", "summarize_result"]
