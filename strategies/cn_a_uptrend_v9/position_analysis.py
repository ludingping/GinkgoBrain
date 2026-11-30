"""v9 逐持仓 v3 入场、三级退出和浮盈回撤保护审计。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.position_analysis import EXIT_REASON_LABELS, PositionAnalysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis as build_base_analysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis_report as build_base_report
from strategies.cn_a_uptrend_v3.position_analysis import add_price_paths


def build_position_analysis(report_dir: Path, close: pd.DataFrame, *, activation: float = 0.10,
                            drawdown: float = 0.08) -> PositionAnalysis:
    reason = f"profit_trailing_{activation * 100:g}pct_{drawdown * 100:g}pct"
    labels = {
        **EXIT_REASON_LABELS,
        reason: f"浮盈曾达到 {activation:.0%}，随后收盘较最高收盘回撤 {drawdown:.0%}，清空全部剩余仓位",
    }
    analysis = build_base_analysis(
        report_dir, close, version="v9", require_macd=False, exit_reason_labels=labels,
    )
    positions = analysis.positions.copy()
    positions["entry_basis"] = positions["entry_basis"].str.replace(
        "v3 不使用 MACD", "v9 沿用 v3 入场，不使用 MACD", regex=False)
    signals = pd.read_csv(report_dir / "exit_signals_v9.csv", dtype={"code": str})
    signals["signal_date"] = pd.to_datetime(signals["signal_date"])
    trailing = signals.loc[signals["signal_type"].eq("profit_trailing")]
    positions["trailing_signal_date"] = pd.NaT
    positions["trailing_peak_close"] = np.nan
    positions["trailing_trigger_price"] = np.nan
    close = close.copy(deep=False).sort_index()
    close.columns = close.columns.astype(str)
    for signal in trailing.itertuples():
        matches = positions.index[positions["position_id"].eq(signal.position_id)]
        if len(matches) != 1:
            raise ValueError(f"{signal.position_id} 的浮盈保护信号无法匹配唯一持仓")
        position_index = matches[0]
        position = positions.loc[position_index]
        path = close[position["code"]].loc[position["entry_date"]:signal.signal_date].ffill()
        peak = float(position["entry_open"])
        first_trigger = None
        for date, price in path.items():
            if not np.isfinite(price) or price <= 0:
                continue
            peak = max(peak, float(price))
            if (first_trigger is None and peak >= position["entry_open"] * (1.0 + activation) - 1e-12
                    and price <= peak * (1.0 - drawdown) + 1e-12):
                first_trigger = date
        if first_trigger is None or pd.Timestamp(first_trigger) != signal.signal_date:
            raise ValueError(f"{signal.position_id} 不是首次满足浮盈回撤保护的日期")
        if not np.isclose(signal.reference_price, peak, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{signal.position_id} 的最高收盘与行情重算不一致")
        if not np.isclose(signal.trigger_price, peak * (1.0 - drawdown), rtol=1e-10, atol=1e-12):
            raise ValueError(f"{signal.position_id} 的浮盈回撤触发价不一致")
        positions.loc[position_index, "trailing_signal_date"] = signal.signal_date
        positions.loc[position_index, "trailing_peak_close"] = peak
        positions.loc[position_index, "trailing_trigger_price"] = signal.trigger_price
    analysis = PositionAnalysis(positions, analysis.reductions)
    return add_price_paths(analysis, close)


def write_position_analysis(report_dir: Path, close: pd.DataFrame, output: Path) -> PositionAnalysis:
    summary = json.loads(report_dir.with_suffix(".json").read_text(encoding="utf-8"))
    rules = summary["rules"]
    analysis = build_position_analysis(
        report_dir, close, activation=rules["profit_trailing_activation"],
        drawdown=rules["profit_trailing_drawdown"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = output.with_suffix("")
    asset_dir.mkdir(parents=True, exist_ok=True)
    analysis.positions.to_csv(asset_dir / "position_details_v9.csv", index=False)
    analysis.reductions.to_csv(asset_dir / "position_reductions_v9.csv", index=False)
    report = build_base_report(analysis, summary, report_dir, asset_dir, version="v9")
    section = [
        "## 浮盈回撤保护核验", "",
        "| 保护信号 | 含保护原因的实际减仓 | 其中与均线信号合并 | 相关成交净盈亏 |",
        "|---:|---:|---:|---:|",
        f"| {summary['trailing_signals']} | {summary['trailing_reductions']} | "
        f"{summary['trailing_merged_reductions']} | {summary['trailing_net_pnl']:+,.2f} |", "",
        "- 每个保护信号均从实际买入开盘价重新递推最高收盘，并核对首次触发日期、峰值和触发价。"
        "含保护原因的成交可能同时包含原均线减仓原因，其净盈亏不能视为保护条件的独立因果效果。", "",
    ]
    marker = "\n## 全部持仓总览"
    if marker not in report:
        raise ValueError("基础持仓报告缺少总览章节")
    report = report.replace(marker, "\n" + "\n".join(section) + "\n## 全部持仓总览", 1)
    output.write_text(report, encoding="utf-8")
    return analysis


__all__ = ["PositionAnalysis", "build_position_analysis", "write_position_analysis"]
