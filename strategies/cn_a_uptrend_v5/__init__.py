"""A 股上升趋势选股 v5：每日最多两只新股与 MACD 牛市参考起点。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features, macd_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features", "macd_features",
           "position_stats", "run_backtest", "summarize_result"]
