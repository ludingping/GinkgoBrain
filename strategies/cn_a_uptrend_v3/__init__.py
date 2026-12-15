"""A 股上升趋势选股 v3：行业分散与平稳趋势动量。"""

from .backtest import BacktestResult, RuleParams, run_backtest
from .features import FeaturePanel, build_features, log_trend_r2, realized_volatility
from .metrics import position_stats, summarize_result

__all__ = ["BacktestResult", "RuleParams", "FeaturePanel", "build_features", "log_trend_r2",
           "realized_volatility", "position_stats", "run_backtest", "summarize_result"]
