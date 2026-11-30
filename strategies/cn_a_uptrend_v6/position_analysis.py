"""v6 逐持仓分析，复用 v5 买入审计并解释分段退出原因。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from strategies.cn_a_uptrend_v5.position_analysis import PositionAnalysis
from strategies.cn_a_uptrend_v5.position_analysis import build_position_analysis as build_v5_position_analysis
from strategies.cn_a_uptrend_v5.position_analysis import build_position_analysis_report as build_v5_report
from strategies.cn_a_uptrend_v5.position_analysis import write_position_analysis as write_v5_analysis

EXIT_REASON_LABELS = {
    "sma10_x_sma50_half": "早期（前 20 日）：SMA10 下穿 SMA50，卖出初始仓位 1/2",
    "sma5_below_sma20_after20": "后期切换：满 20 日时 SMA5 已低于 SMA20，立即清空剩余",
    "sma5_x_sma20_after20": "后期：满 20 日后等待到 SMA5 下穿 SMA20，清空剩余",
}


def build_position_analysis(report_dir: Path, close: pd.DataFrame) -> PositionAnalysis:
    return build_v5_position_analysis(
        report_dir, close, version="v6", exit_reason_labels=EXIT_REASON_LABELS,
    )


def build_position_analysis_report(analysis: PositionAnalysis, summary: dict, report_dir: Path,
                                   asset_dir: Path) -> str:
    return build_v5_report(analysis, summary, report_dir, asset_dir, version="v6")


def write_position_analysis(report_dir: Path, close: pd.DataFrame, output: Path) -> PositionAnalysis:
    return write_v5_analysis(
        report_dir, close, output, version="v6", exit_reason_labels=EXIT_REASON_LABELS,
    )


__all__ = ["PositionAnalysis", "EXIT_REASON_LABELS", "build_position_analysis",
           "build_position_analysis_report", "write_position_analysis"]
