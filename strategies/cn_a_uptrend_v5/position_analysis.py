"""v5 逐持仓分析兼容入口；通用实现位于基础策略包。"""

from strategies.cn_a_uptrend.position_analysis import (
    PositionAnalysis,
    build_position_analysis,
    build_position_analysis_report,
    write_position_analysis,
)

__all__ = ["PositionAnalysis", "build_position_analysis", "build_position_analysis_report",
           "write_position_analysis"]
