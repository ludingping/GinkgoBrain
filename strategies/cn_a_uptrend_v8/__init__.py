"""A 股脉冲突破 v8：短动量、首次放量突破和快速全清退出。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features",
           "position_stats", "run_backtest", "summarize_result"]
