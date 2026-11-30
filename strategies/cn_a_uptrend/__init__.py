"""A 股个股上升趋势选股与退出对照。"""

from .backtest import EXIT_ARMS, BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features
from .metrics import exit_acceptance, summarize_result, trade_stats

__all__ = ["EXIT_ARMS", "BacktestResult", "RuleParams", "FeaturePanel", "build_features",
           "run_backtest", "exit_acceptance", "summarize_result", "trade_stats"]
