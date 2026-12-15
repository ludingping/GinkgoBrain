"""v2 分级减仓、完整持仓与组合报表。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.reporting import enrich_daily, period_returns
from .backtest import BacktestResult

LABELS = {
    "position_id": "持仓ID", "code": "代码", "signal_date": "入场信号日", "entry_date": "入场日",
    "entry_open": "买入价", "entry_units": "初始数量", "entry_value": "买入金额", "entry_weight": "入场权重",
    "entry_cost": "买入成本", "exit_signal_date": "最早退出信号日", "exit_signal_dates": "本次各级信号日",
    "exit_date": "退出日", "exit_open": "卖出价", "exit_units": "卖出数量", "exit_fraction": "卖初始仓比例",
    "remaining_fraction": "剩余比例", "exit_value": "卖出金额", "exit_cost": "卖出成本", "exit_reason": "退出原因",
    "exit_stages": "本次级别", "exit_stage": "本次最高级别", "exit_delay_days": "额外延迟交易日",
    "holding_days": "持有交易日", "allocated_entry_value": "分摊买入金额", "allocated_entry_cost": "分摊买入成本",
    "gross_pnl": "毛盈亏", "net_pnl": "净盈亏", "gross_ret": "毛收益率", "net_ret": "净收益率",
    "reductions": "减仓次数", "exit_reasons": "退出原因汇总", "remaining_units": "剩余数量",
    "total_exit_value": "累计卖出金额", "total_exit_cost": "累计卖出成本", "realized_net_pnl": "已实现净盈亏",
    "mark_date": "估值日", "mark_close": "最后收盘价", "market_value": "剩余市值", "unrealized_pnl": "浮动盈亏",
    "status": "状态", "rank": "排名", "momentum": "120日动量", "bias": "SMA5/120乖离", "note": "未成交说明",
    "stage": "级别", "short_window": "短均线", "long_window": "长期均线", "previous_short_ma": "前日短均线",
    "previous_long_ma": "前日长均线", "short_ma": "当日短均线", "long_ma": "当日长均线",
    "execution_date": "执行日", "delay_days": "额外延迟交易日", "base_rank": "基础池排名",
    "reason": "排除原因", "held_positions": "收盘持仓数", "planned_clearing": "预计清仓数", "free_slots": "预计空位",
    "base_candidates": "基础池数量", "overheated_excluded": "过热排除数", "eligible_candidates": "合格池数量",
    "selected": "计划买入数", "nav": "净值", "equity": "权益", "daily_pnl": "日盈亏", "ret_net": "日净收益",
    "ret_gross": "日毛收益", "cum_return": "累计收益", "drawdown": "回撤", "n": "持仓数", "cash": "现金比例",
    "cash_value": "现金", "turnover": "双边换手", "turnover_value": "成交额", "cost": "成本比例",
    "cost_value": "成本额", "positions": "持仓 episode 数", "closed": "已清仓数", "win_rate": "清仓胜率",
    "avg_net_ret": "平均净收益", "avg_net_pnl": "平均净盈亏", "avg_exit_fraction": "平均减仓比例",
}


def reduction_group_stats(reductions: pd.DataFrame, key: str = "exit_stage") -> pd.DataFrame:
    columns = [key, "reductions", "net_pnl", "avg_net_ret", "avg_exit_fraction"]
    if reductions.empty:
        return pd.DataFrame(columns=columns)
    out = reductions.groupby(key, dropna=False).agg(
        reductions=("code", "size"), net_pnl=("net_pnl", "sum"), avg_net_ret=("net_ret", "mean"),
        avg_exit_fraction=("exit_fraction", "mean"),
    ).reset_index()
    return out.sort_values(key, kind="stable")


def stock_group_stats(positions: pd.DataFrame) -> pd.DataFrame:
    columns = ["code", "positions", "closed", "win_rate", "net_pnl", "avg_net_pnl"]
    if positions.empty:
        return pd.DataFrame(columns=columns)
    out = positions.groupby("code").agg(
        positions=("position_id", "size"), closed=("status", lambda values: int(values.eq("closed").sum())),
        net_pnl=("net_pnl", "sum"), avg_net_pnl=("net_pnl", "mean"),
    ).reset_index()
    closed = positions.loc[positions["status"].eq("closed")]
    wins = closed.groupby("code")["net_ret"].apply(lambda values: float(values.gt(0).mean()))
    out["win_rate"] = out["code"].map(wins)
    return out[["code", "positions", "closed", "win_rate", "net_pnl", "avg_net_pnl"]].sort_values("net_pnl")


def _create_charts(result: BacktestResult, dailies: dict[str, pd.DataFrame],
                   monthly: pd.DataFrame, asset_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created = []
    colors = {"v2": "#1f77b4", "BM": "#7f7f7f"}
    for filename, column, title, ylabel, multiplier in (
        ("equity_curve.png", "nav", "Portfolio NAV", "NAV (initial = 1.0)", 1.0),
        ("drawdown_curve.png", "drawdown", "Portfolio Drawdown", "Drawdown (%)", 100.0),
    ):
        fig, ax = plt.subplots(figsize=(13, 7))
        for name, daily in dailies.items():
            ax.plot(daily.index, daily[column] * multiplier, label=name, color=colors[name], linewidth=1.4)
        if column == "nav":
            ax.axhline(1.0, color="black", linewidth=0.7, alpha=0.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(asset_dir / filename, dpi=160)
        plt.close(fig)
        created.append(filename)

    values = monthly.T.reindex(["v2", "BM"]).to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(12, len(monthly) * 1.1), 4.5))
    finite = np.abs(values[np.isfinite(values)])
    limit = max(float(np.percentile(finite, 95)) if finite.size else 0.05, 0.01)
    image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(monthly.index)), [str(value) for value in monthly.index], rotation=45, ha="right")
    ax.set_yticks(range(2), ["v2", "BM"])
    ax.set_title("Monthly Net Returns")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            if np.isfinite(values[row, col]):
                color = "white" if abs(values[row, col]) > 0.55 * limit else "black"
                ax.text(col, row, f"{values[row, col]:+.1%}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(image, ax=ax, format=lambda value, _: f"{value:.0%}")
    fig.tight_layout()
    fig.savefig(asset_dir / "monthly_returns.png", dpi=160)
    plt.close(fig)
    created.append("monthly_returns.png")

    closed = result.positions.loc[result.positions["status"].eq("closed")]
    fig, ax = plt.subplots(figsize=(11, 6))
    if closed.empty:
        ax.text(0.5, 0.5, "No closed positions", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.hist(closed["net_ret"] * 100, bins=min(30, max(5, len(closed) // 3)), color="lightblue", edgecolor="white")
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("Net return per complete position (%)")
        ax.set_ylabel("Position count")
    ax.set_title("Complete-position Net Return Distribution")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "position_returns.png", dpi=160)
    plt.close(fig)
    created.append("position_returns.png")

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(result.daily.index, result.daily["n"], color=colors["v2"], linewidth=1.1)
    axes[0].axhline(10, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    axes[0].set_title("Held Positions (maximum 10)")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(bottom=0, top=10.5)
    axes[1].plot(result.daily.index, result.daily["cash"] * 100, color=colors["v2"], linewidth=1.1)
    axes[1].set_title("Cash Ratio")
    axes[1].set_ylabel("Cash (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "positions_and_cash.png", dpi=160)
    plt.close(fig)
    created.append("positions_and_cash.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    stages = [1, 2, 3]
    signal_counts = result.exit_signals.groupby("stage").size().reindex(stages, fill_value=0)
    reduction_counts = result.reductions.groupby("exit_stage").size().reindex(stages, fill_value=0)
    x = np.arange(3)
    ax.bar(x - 0.18, signal_counts, width=0.36, label="Cross signals", color="lightblue")
    ax.bar(x + 0.18, reduction_counts, width=0.36, label="Reduction events (highest stage)", color="darkorange")
    ax.set_xticks(x, ["Stage 1", "Stage 2", "Stage 3"])
    ax.set_ylabel("Count")
    ax.set_title("Staged Exit Signals and Executions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "exit_stages.png", dpi=160)
    plt.close(fig)
    created.append("exit_stages.png")
    return created


def write_report_assets(result: BacktestResult, bm: pd.DataFrame, asset_dir: Path,
                        initial_cash: float) -> dict:
    asset_dir.mkdir(parents=True, exist_ok=True)
    start, end = result.daily.index[0], result.daily.index[-1]
    dailies = {"v2": enrich_daily(result.daily, initial_cash), "BM": enrich_daily(bm.loc[start:end], initial_cash)}
    monthly = period_returns(dailies, "M")
    yearly = period_returns(dailies, "Y")
    stock_stats = stock_group_stats(result.positions)
    exit_stats = reduction_group_stats(result.reductions)
    frames = {
        "daily_v2.csv": dailies["v2"], "daily_BM.csv": dailies["BM"],
        "monthly_returns.csv": monthly, "yearly_returns.csv": yearly,
        "reductions_v2.csv": result.reductions.sort_values(["entry_date", "position_id", "exit_date"], kind="stable"),
        "positions_v2.csv": result.positions, "open_positions_v2.csv": result.open_positions,
        "selections_v2.csv": result.selections, "exit_signals_v2.csv": result.exit_signals,
        "overheated_exclusions_v2.csv": result.overheated_exclusions,
        "selection_stats_v2.csv": result.selection_stats, "stock_stats_v2.csv": stock_stats,
        "exit_stats_v2.csv": exit_stats,
    }
    for filename, frame in frames.items():
        label = "date" if filename.startswith("daily_") else "month" if filename.startswith("monthly_") else "year" if filename.startswith("yearly_") else None
        frame.to_csv(asset_dir / filename, index=label is not None, index_label=label)
    charts = _create_charts(result, dailies, monthly, asset_dir)
    return {"dailies": dailies, "monthly": monthly, "yearly": yearly, "stock_stats": stock_stats,
            "exit_stats": exit_stats, "charts": charts, "directory": asset_dir.name}


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _money(value) -> str:
    return "—" if pd.isna(value) else f"{float(value):,.2f}"


def _pct(value) -> str:
    return "—" if pd.isna(value) else f"{float(value):+.2%}"


def _number(value, digits: int = 4) -> str:
    return "—" if pd.isna(value) else f"{float(value):.{digits}f}"


def _integer(value) -> str:
    return "—" if pd.isna(value) else str(int(value))


def _format_value(column: str, value) -> str:
    if pd.isna(value):
        return "—"
    if column == "date" or column.endswith("_date") or column == "mark_date":
        return _date(value)
    if column in {"momentum", "bias", "entry_weight", "exit_fraction", "remaining_fraction", "net_ret",
                  "gross_ret", "win_rate", "avg_net_ret", "avg_exit_fraction", "ret_net", "ret_gross",
                  "cum_return", "drawdown", "cash", "turnover", "cost"}:
        return _pct(value)
    if column in {"nav"}:
        return _number(value, 6)
    if column.endswith("_units"):
        return _number(value, 6)
    if any(token in column for token in ("value", "cost", "pnl", "equity")) and not column.endswith("ret"):
        return _money(value)
    if column in {"entry_open", "exit_open", "mark_close", "previous_short_ma", "previous_long_ma",
                  "short_ma", "long_ma"}:
        return _number(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and column not in {"reason"}:
        return _integer(value)
    return str(value) if value != "" else "—"


def _table(frame: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    columns = list(frame.columns) if columns is None else columns
    if frame.empty:
        return ["无记录。"]
    headers = [LABELS.get(column, column) for column in columns]
    rows = [[_format_value(column, value) for column, value in zip(columns, values)]
            for values in frame.loc[:, columns].itertuples(index=False, name=None)]
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(row) + " |" for row in rows]]


def _daily_table(daily: pd.DataFrame) -> list[str]:
    frame = daily.reset_index().rename(columns={daily.index.name or "index": "date"})
    columns = ["date", "nav", "equity", "daily_pnl", "ret_net", "ret_gross", "cum_return", "drawdown",
               "n", "cash_value", "cash", "turnover_value", "cost_value"]
    return _table(frame, columns)


def _collapsed(title: str, content: list[str]) -> list[str]:
    return ["<details>", f"<summary>{title}</summary>", "", *content, "", "</details>", ""]


def _period_table(frame: pd.DataFrame) -> list[str]:
    rows = [[str(period), *[_pct(row[name]) for name in frame.columns]] for period, row in frame.iterrows()]
    lines = ["| 期间 | " + " | ".join(frame.columns) + " |",
             "|" + "|".join(["---"] * (len(frame.columns) + 1)) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def build_detail_sections(result: BacktestResult, assets: dict, initial_cash: float) -> str:
    directory = assets["directory"]
    lines = ["", "## 图表与收益汇总", "",
             f"- 初始模拟资金：**{initial_cash:,.2f}**；小数份额权重撮合，不含整手、最低佣金和部分成交。",
             "- `reductions` 是实际减仓事件；`positions` 才是一次完整建仓到清仓的收益，二者不能混算胜率。",
             "- 前两次各卖初始数量的 1/3，第三次卖剩余全部；浮动收益不预扣未来卖出成本。", "",
             f"![组合净值]({directory}/equity_curve.png)", "",
             f"![组合回撤]({directory}/drawdown_curve.png)", "",
             f"![月度收益]({directory}/monthly_returns.png)", "",
             f"![完整持仓收益分布]({directory}/position_returns.png)", "",
             f"![持仓与现金]({directory}/positions_and_cash.png)", "",
             f"![分级退出]({directory}/exit_stages.png)", "",
             "### 月度净收益", "", *_period_table(assets["monthly"]), "",
             "### 年度净收益", "", *_period_table(assets["yearly"]), "",
             "### 按退出级别统计", "", *_table(assets["exit_stats"]), "",
             "### 按股票统计（含期末未平仓估值）", "", *_table(assets["stock_stats"]), "",
             "## 期末未平仓", "", *_table(result.open_positions), "",
             "## 明细文件", "",
             f"[每日]({directory}/daily_v2.csv) · [减仓]({directory}/reductions_v2.csv) · "
             f"[完整持仓]({directory}/positions_v2.csv) · [进入信号]({directory}/selections_v2.csv) · "
             f"[退出信号]({directory}/exit_signals_v2.csv) · [过热排除]({directory}/overheated_exclusions_v2.csv)", ""]
    lines += _collapsed(f"全部减仓成交（{len(result.reductions)} 条）", _table(result.reductions))
    lines += _collapsed(f"全部完整持仓（{len(result.positions)} 条，含未平仓）", _table(result.positions))
    lines += _collapsed(f"全部退出信号（{len(result.exit_signals)} 条）", _table(result.exit_signals))
    lines += _collapsed(f"全部进入信号及成交状态（{len(result.selections)} 条）", _table(result.selections))
    lines += _collapsed(f"过热排除明细（{len(result.overheated_exclusions)} 条）", _table(result.overheated_exclusions))
    lines += _collapsed(f"每日候选与空位统计（{len(result.selection_stats)} 条）", _table(result.selection_stats))
    lines += _collapsed(f"v2 每日组合与收益（{len(result.daily)} 个交易日）", _daily_table(assets["dailies"]["v2"]))
    lines += _collapsed("BM 每日参照", _daily_table(assets["dailies"]["BM"]))
    return "\n".join(lines) + "\n"


__all__ = ["reduction_group_stats", "stock_group_stats", "write_report_assets", "build_detail_sections"]
