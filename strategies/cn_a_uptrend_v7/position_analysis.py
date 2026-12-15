"""v7 逐持仓回调入场依据、卖出时间线和持有期价格路径。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from strategies.cn_a_uptrend.position_analysis import PositionAnalysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis as build_base_analysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis_report as build_base_report
from strategies.cn_a_uptrend_v3.position_analysis import add_price_paths


def build_position_analysis(report_dir: Path, close: pd.DataFrame, pullback_rules: dict) -> PositionAnalysis:
    analysis = build_base_analysis(
        report_dir, close, version="v7", require_macd=False, pullback_rules=pullback_rules,
    )
    return add_price_paths(analysis, close)


def write_position_analysis(report_dir: Path, close: pd.DataFrame, output: Path) -> PositionAnalysis:
    summary = json.loads(report_dir.with_suffix(".json").read_text(encoding="utf-8"))
    analysis = build_position_analysis(report_dir, close, summary["rules"])
    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = output.with_suffix("")
    asset_dir.mkdir(parents=True, exist_ok=True)
    analysis.positions.to_csv(asset_dir / "position_details_v7.csv", index=False)
    analysis.reductions.to_csv(asset_dir / "position_reductions_v7.csv", index=False)
    report = build_base_report(analysis, summary, report_dir, asset_dir, version="v7")
    lines = [
        "## v7 入场位置核验", "",
        "| 实际持仓 | 120 日动量中位 | SMA20 乖离中位 | 20 日回撤中位 | 回调企稳候选 | 位置/企稳排除 |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {len(analysis.positions)} | {summary['entry_momentum120_median']:+.2%} | "
        f"{summary['entry_bias20_median']:+.2%} | {summary['entry_drawdown20_median']:+.2%} | "
        f"{summary['pullback_candidates']} | {summary['pullback_exclusions']} |", "",
        "- 以下每笔买入均由行情重新计算并核对上述条件；MFE/MAE 是持有期价格路径，"
        "不等于三级减仓和费用后的实际净收益。", "",
    ]
    marker = "\n## 全部持仓总览"
    if marker not in report:
        raise ValueError("基础持仓报告缺少总览章节")
    report = report.replace(marker, "\n" + "\n".join(lines) + "\n## 全部持仓总览", 1)
    output.write_text(report, encoding="utf-8")
    return analysis


__all__ = ["PositionAnalysis", "build_position_analysis", "write_position_analysis"]
