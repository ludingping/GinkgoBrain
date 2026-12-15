"""v8/v3/BM 对照、脉冲排除、快速退出原因和完整交易图表。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.reporting import enrich_daily, period_returns
from strategies.cn_a_uptrend_v2.reporting import _collapsed, _daily_table, _format_value as _format_v2_value
from strategies.cn_a_uptrend_v2.reporting import _money, _number, _pct, _period_table
from strategies.cn_a_uptrend_v3.backtest import BacktestResult as V3BacktestResult
from strategies.cn_a_uptrend_v3.reporting import LABELS as V3_LABELS
from strategies.cn_a_uptrend_v3.reporting import _create_charts, industry_group_stats, stock_group_stats
from .backtest import BacktestResult

LABELS = {
    **V3_LABELS, "r5": "5日收益", "industry_r5": "行业成分5日等权收益",
    "excess5": "5日相对行业超额", "signal_close": "信号收盘", "previous_high20": "此前20日最高收盘",
    "sma20": "SMA20", "amount": "成交额", "amount_ma20": "此前20日均成交额",
    "amount_ratio": "成交额放大倍数", "entry_gap": "T+1开盘跳空", "prior_breakouts5": "此前5日突破次数",
    "breakout_candidates": "20日突破候选数", "pulse_excluded": "脉冲条件排除数",
    "close_price": "退出信号收盘", "previous_low3": "此前3日最低收盘", "holding_days": "内部持仓日",
    "exit_reason": "退出原因", "events": "退出事件",
}


def reason_group_stats(reductions: pd.DataFrame) -> pd.DataFrame:
    columns = ["exit_reason", "events", "net_pnl", "avg_net_ret", "avg_holding_days"]
    if reductions.empty:
        return pd.DataFrame(columns=columns)
    return reductions.groupby("exit_reason").agg(
        events=("position_id", "size"), net_pnl=("net_pnl", "sum"), avg_net_ret=("net_ret", "mean"),
        avg_holding_days=("holding_days", "mean"),
    ).reset_index()[columns].sort_values("net_pnl", kind="stable")


def _exit_reason_chart(result: BacktestResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = result.reductions["exit_reason"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(12, max(5, 0.65 * len(counts) + 2)))
    if counts.empty:
        ax.text(0.5, 0.5, "No executed exits", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.barh(counts.index, counts.to_numpy(), color="lightblue")
        for i, value in enumerate(counts.to_numpy()):
            ax.text(value, i, f" {value}", va="center")
    ax.set_title("v8 Executed Full-exit Reason Combinations")
    ax.set_xlabel("Position count")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report_assets(result: BacktestResult, bm: pd.DataFrame, asset_dir: Path,
                        initial_cash: float, baseline: V3BacktestResult | None = None) -> dict:
    asset_dir.mkdir(parents=True, exist_ok=True)
    start, end = result.daily.index[0], result.daily.index[-1]
    dailies = {"v8": enrich_daily(result.daily, initial_cash)}
    if baseline is not None:
        dailies["v3"] = enrich_daily(baseline.daily, initial_cash)
    dailies["BM"] = enrich_daily(bm.loc[start:end], initial_cash)
    monthly = period_returns(dailies, "M")
    yearly = period_returns(dailies, "Y")
    stock_stats = stock_group_stats(result.positions)
    exit_stats = reason_group_stats(result.reductions)
    industry_stats = industry_group_stats(result)
    frames = {
        "daily_v8.csv": dailies["v8"], "daily_BM.csv": dailies["BM"],
        "monthly_returns.csv": monthly, "yearly_returns.csv": yearly,
        "reductions_v8.csv": result.reductions.sort_values(["entry_date", "position_id", "exit_date"], kind="stable"),
        "positions_v8.csv": result.positions, "open_positions_v8.csv": result.open_positions,
        "selections_v8.csv": result.selections, "exit_signals_v8.csv": result.exit_signals,
        "pulse_exclusions_v8.csv": result.pulse_exclusions,
        "industry_exclusions_v8.csv": result.industry_exclusions,
        "selection_stats_v8.csv": result.selection_stats, "stock_stats_v8.csv": stock_stats,
        "exit_stats_v8.csv": exit_stats, "industry_stats_v8.csv": industry_stats,
        "industry_weights_v8.csv": result.industry_weights, "industry_counts_v8.csv": result.industry_counts,
    }
    if baseline is not None:
        frames["daily_v3.csv"] = dailies["v3"]
    for filename, frame in frames.items():
        label = "date" if filename.startswith("daily_") or filename.startswith(("industry_weights_", "industry_counts_")) else None
        if filename.startswith("monthly_"):
            label = "month"
        elif filename.startswith("yearly_"):
            label = "year"
        frame.to_csv(asset_dir / filename, index=label is not None, index_label=label)
    charts = _create_charts(result, dailies, monthly, asset_dir, "v8", "v3", (1,))
    _exit_reason_chart(result, asset_dir / "exit_stages.png")
    return {"dailies": dailies, "monthly": monthly, "yearly": yearly, "stock_stats": stock_stats,
            "exit_stats": exit_stats, "industry_stats": industry_stats, "charts": charts,
            "directory": asset_dir.name}


def _format_value(column: str, value) -> str:
    if pd.isna(value):
        return "—"
    if column in {"r5", "industry_r5", "excess5", "entry_gap", "avg_net_ret"}:
        return _pct(value)
    if column in {"amount", "amount_ma20"}:
        return _money(value)
    if column in {"amount_ratio", "previous_high20", "sma20", "signal_close", "close_price", "previous_low3",
                  "previous_short_ma", "previous_long_ma", "short_ma", "long_ma"}:
        return _number(value)
    return _format_v2_value(column, value)


def _table(frame: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    columns = list(frame.columns) if columns is None else columns
    if frame.empty:
        return ["无记录。"]
    headers = [LABELS.get(column, column) for column in columns]
    rows = [[_format_value(column, value) for column, value in zip(columns, values)]
            for values in frame.loc[:, columns].itertuples(index=False, name=None)]
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(row) + " |" for row in rows]]


def build_detail_sections(result: BacktestResult, assets: dict, initial_cash: float) -> str:
    directory = assets["directory"]
    lines = [
        "", "## 图表与收益汇总", "",
        f"- 初始模拟资金：**{initial_cash:,.2f}**；小数份额权重撮合，不含整手、最低佣金和部分成交。",
        "- v8 每次卖出都是全部剩余仓位；`reductions` 与完整清仓持仓一一对应，未平仓持仓没有卖出记录。",
        "- 退出图中的原因是同一收盘同时触发的条件组合；一个持仓只计一次。", "",
        f"![组合净值]({directory}/equity_curve.png)", "",
        f"![组合回撤]({directory}/drawdown_curve.png)", "",
        f"![月度收益]({directory}/monthly_returns.png)", "",
        f"![完整持仓收益分布]({directory}/position_returns.png)", "",
        f"![持仓与现金]({directory}/positions_and_cash.png)", "",
        f"![实际退出原因组合]({directory}/exit_stages.png)", "",
        f"![行业市值权重]({directory}/industry_weights.png)", "",
        "### 月度净收益", "", *_period_table(assets["monthly"]), "",
        "### 年度净收益", "", *_period_table(assets["yearly"]), "",
        "### 按申万一级行业统计（含期末未平仓估值）", "", *_table(assets["industry_stats"]), "",
        "### 按退出原因组合统计", "", *_table(assets["exit_stats"]), "",
        "### 按股票统计（含期末未平仓估值）", "", *_table(assets["stock_stats"]), "",
        "## 期末未平仓", "", *_table(result.open_positions), "",
        "## 明细文件", "",
        f"[每日]({directory}/daily_v8.csv) · [减仓/全清]({directory}/reductions_v8.csv) · "
        f"[完整持仓]({directory}/positions_v8.csv) · [进入信号]({directory}/selections_v8.csv) · "
        f"[退出信号]({directory}/exit_signals_v8.csv)", "",
        f"- 脉冲排除 {len(result.pulse_exclusions)} 条：只对当日突破此前 20 日最高收盘的未持仓股票逐条记录；"
        "非突破股票只统计数量。完整记录仅在 CSV，不在 Markdown 展开。",
        f"[脉冲排除 CSV]({directory}/pulse_exclusions_v8.csv) · "
        f"[行业排除 CSV]({directory}/industry_exclusions_v8.csv) · "
        f"[行业每日权重]({directory}/industry_weights_v8.csv) · "
        f"[行业每日数量]({directory}/industry_counts_v8.csv)", "",
    ]
    lines += _collapsed(f"全部实际全清成交（{len(result.reductions)} 条）", _table(result.reductions))
    lines += _collapsed(f"全部完整持仓（{len(result.positions)} 条，含未平仓）", _table(result.positions))
    lines += _collapsed(f"全部退出信号（{len(result.exit_signals)} 条）", _table(result.exit_signals))
    lines += _collapsed(f"全部进入信号及成交状态（{len(result.selections)} 条）", _table(result.selections))
    lines += _collapsed(f"行业排除明细（{len(result.industry_exclusions)} 条）", _table(result.industry_exclusions))
    lines += _collapsed(f"每日候选与空位统计（{len(result.selection_stats)} 条）", _table(result.selection_stats))
    for name, daily in assets["dailies"].items():
        lines += _collapsed(f"{name} 每日组合与收益（{len(daily)} 个交易日）", _daily_table(daily))
    return "\n".join(lines) + "\n"


__all__ = ["reason_group_stats", "stock_group_stats", "industry_group_stats",
           "write_report_assets", "build_detail_sections"]
