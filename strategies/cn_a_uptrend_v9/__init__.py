"""A 股上升趋势 v9：v3 入场与三级退出，加浮盈峰值回撤保护。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features",
           "position_stats", "run_backtest", "summarize_result"]
