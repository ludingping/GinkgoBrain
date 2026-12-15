"""v3–v7 对照绩效、行业集中度和完整交易明细报表。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.reporting import enrich_daily, period_returns
from strategies.cn_a_uptrend_v2.reporting import (
    LABELS as V2_LABELS,
    _collapsed,
    _date,
    _format_value as _format_v2_value,
    _integer,
    _money,
    _number,
    _pct,
    reduction_group_stats,
)
from .backtest import BacktestResult
from strategies.cn_a_uptrend_v2.backtest import BacktestResult as V2BacktestResult

LABELS = {
    **V2_LABELS,
    "industry": "申万一级行业", "score": "风险调整动量", "volatility": "120日年化波动率",
    "trend_r2": "120日趋势R²", "smooth_excluded": "平稳性排除数",
    "timing_candidates": "过热过滤后候选数", "high_volatility_excluded": "高波动排除数",
    "low_trend_r2_excluded": "低R²排除数", "industry_cap_excluded": "行业满额排除数",
    "missing_industry_excluded": "行业缺失排除数", "max_weight": "最大市值权重",
    "avg_weight": "平均市值权重", "max_positions": "最大同时持仓数",
    "signal_type": "信号类型", "reference_price": "实际买入参考价", "trigger_price": "止损触发价",
    "slot_capacity_before_daily_limit": "每日限制前空位", "daily_entry_limit": "每日建仓上限",
    "dif": "MACD DIF", "dea": "MACD DEA", "macd_hist": "MACD柱(2倍)",
    "v3_eligible_candidates": "附加入场过滤前合格数", "macd_start_excluded": "非MACD起点排除数",
    "macd_start_candidates": "MACD起点候选数", "pullback_excluded": "回调入场排除数",
    "pullback_candidates": "回调企稳候选数", "previous_close": "信号前收盘",
    "previous_sma10": "信号前SMA10", "sma10": "信号日SMA10", "sma20": "信号日SMA20",
    "bias20": "收盘/SMA20乖离", "drawdown20": "距20日最高收盘回撤", "sma20_slope5": "SMA20五日变化",
}


def stock_group_stats(positions: pd.DataFrame) -> pd.DataFrame:
    columns = ["code", "industry", "positions", "closed", "win_rate", "net_pnl", "avg_net_pnl"]
    if positions.empty:
        return pd.DataFrame(columns=columns)
    out = positions.groupby(["code", "industry"], dropna=False).agg(
        positions=("position_id", "size"), closed=("status", lambda values: int(values.eq("closed").sum())),
        net_pnl=("net_pnl", "sum"), avg_net_pnl=("net_pnl", "mean"),
    ).reset_index()
    closed = positions.loc[positions["status"].eq("closed")]
    wins = closed.groupby("code")["net_ret"].apply(lambda values: float(values.gt(0).mean()))
    out["win_rate"] = out["code"].map(wins)
    return out[columns].sort_values("net_pnl", kind="stable")


def industry_group_stats(result: BacktestResult) -> pd.DataFrame:
    columns = ["industry", "positions", "closed", "win_rate", "net_pnl", "avg_net_pnl",
               "avg_weight", "max_weight", "max_positions"]
    positions = result.positions
    if positions.empty:
        return pd.DataFrame(columns=columns)
    out = positions.groupby("industry", dropna=False).agg(
        positions=("position_id", "size"), closed=("status", lambda values: int(values.eq("closed").sum())),
        net_pnl=("net_pnl", "sum"), avg_net_pnl=("net_pnl", "mean"),
    ).reset_index()
    closed = positions.loc[positions["status"].eq("closed")]
    wins = closed.groupby("industry")["net_ret"].apply(lambda values: float(values.gt(0).mean()))
    out["win_rate"] = out["industry"].map(wins)
    out["avg_weight"] = out["industry"].map(result.industry_weights.mean())
    out["max_weight"] = out["industry"].map(result.industry_weights.max())
    out["max_positions"] = out["industry"].map(result.industry_counts.max())
    return out[columns].sort_values("net_pnl", kind="stable")


def _create_charts(result: BacktestResult, dailies: dict[str, pd.DataFrame],
                   monthly: pd.DataFrame, asset_dir: Path, version: str = "v3",
                   baseline_version: str = "v2", exit_stages: tuple[int, ...] = (1, 2, 3)) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"]
    plt.rcParams["axes.unicode_minus"] = False
    created = []
    colors = {version: "#1f77b4", baseline_version: "#ff7f0e", "BM": "#7f7f7f"}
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

    names = list(dailies)
    values = monthly.T.reindex(names).to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(12, len(monthly) * 1.1), 5.2))
    finite = np.abs(values[np.isfinite(values)])
    limit = max(float(np.percentile(finite, 95)) if finite.size else 0.05, 0.01)
    image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(monthly.index)), [str(value) for value in monthly.index], rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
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
    ax.set_title(f"{version} Complete-position Net Return Distribution")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "position_returns.png", dpi=160)
    plt.close(fig)
    created.append("position_returns.png")

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(result.daily.index, result.daily["n"], color=colors[version], linewidth=1.1)
    axes[0].axhline(10, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    axes[0].set_title(f"{version} Held Positions (maximum 10)")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(bottom=0, top=10.5)
    axes[1].plot(result.daily.index, result.daily["cash"] * 100, color=colors[version], linewidth=1.1)
    axes[1].set_title("Cash Ratio")
    axes[1].set_ylabel("Cash (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "positions_and_cash.png", dpi=160)
    plt.close(fig)
    created.append("positions_and_cash.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    stages = list(exit_stages)
    if result.exit_signals["stage"].eq(0).any() or result.reductions["exit_stage"].eq(0).any():
        stages = [0] + stages
    signal_counts = result.exit_signals.groupby("stage").size().reindex(stages, fill_value=0)
    reduction_counts = result.reductions.groupby("exit_stage").size().reindex(stages, fill_value=0)
    x = np.arange(len(stages))
    ax.bar(x - 0.18, signal_counts, width=0.36, label="Exit signals", color="lightblue")
    ax.bar(x + 0.18, reduction_counts, width=0.36, label="Reduction events", color="darkorange")
    ax.set_xticks(x, ["Stop loss" if stage == 0 else "Profit trail" if stage == 4 else f"Stage {stage}"
                      for stage in stages])
    ax.set_ylabel("Count")
    ax.set_title(f"{version} Exit Signals and Executions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(asset_dir / "exit_stages.png", dpi=160)
    plt.close(fig)
    created.append("exit_stages.png")

    fig, ax = plt.subplots(figsize=(14, 7))
    if result.industry_weights.empty:
        ax.text(0.5, 0.5, "No classified holdings", ha="center", va="center", transform=ax.transAxes)
    else:
        top = list(result.industry_weights.mean().nlargest(8).index)
        plot = result.industry_weights.loc[:, top].copy()
        other = result.industry_weights.drop(columns=top).sum(axis=1)
        if other.gt(0).any():
            plot["Other"] = other
        ax.stackplot(plot.index, *(plot[column] * 100 for column in plot.columns), labels=plot.columns)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  prop={"family": "Noto Sans CJK JP", "size": 8})
    ax.set_title(f"{version} Industry Market-value Weights (top 8 + other)")
    ax.set_ylabel("Portfolio weight (%)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(asset_dir / "industry_weights.png", dpi=160)
    plt.close(fig)
    created.append("industry_weights.png")
    return created


def write_report_assets(result: BacktestResult, bm: pd.DataFrame, asset_dir: Path,
                        initial_cash: float, baseline: V2BacktestResult | BacktestResult | None = None, *,
                        version: str = "v3", baseline_version: str = "v2",
                        exit_stages: tuple[int, ...] = (1, 2, 3)) -> dict:
    asset_dir.mkdir(parents=True, exist_ok=True)
    start, end = result.daily.index[0], result.daily.index[-1]
    dailies = {version: enrich_daily(result.daily, initial_cash)}
    if baseline is not None:
        dailies[baseline_version] = enrich_daily(baseline.daily, initial_cash)
    dailies["BM"] = enrich_daily(bm.loc[start:end], initial_cash)
    monthly = period_returns(dailies, "M")
    yearly = period_returns(dailies, "Y")
    stock_stats = stock_group_stats(result.positions)
    exit_stats = reduction_group_stats(result.reductions)
    industry_stats = industry_group_stats(result)
    frames = {
        f"daily_{version}.csv": dailies[version], "daily_BM.csv": dailies["BM"],
        "monthly_returns.csv": monthly, "yearly_returns.csv": yearly,
        f"reductions_{version}.csv": result.reductions.sort_values(["entry_date", "position_id", "exit_date"], kind="stable"),
        f"positions_{version}.csv": result.positions, f"open_positions_{version}.csv": result.open_positions,
        f"selections_{version}.csv": result.selections, f"exit_signals_{version}.csv": result.exit_signals,
        f"overheated_exclusions_{version}.csv": result.overheated_exclusions,
        f"smooth_exclusions_{version}.csv": result.smooth_exclusions,
        f"industry_exclusions_{version}.csv": result.industry_exclusions,
        f"selection_stats_{version}.csv": result.selection_stats, f"stock_stats_{version}.csv": stock_stats,
        f"exit_stats_{version}.csv": exit_stats, f"industry_stats_{version}.csv": industry_stats,
        f"industry_weights_{version}.csv": result.industry_weights, f"industry_counts_{version}.csv": result.industry_counts,
    }
    if baseline is not None:
        frames[f"daily_{baseline_version}.csv"] = dailies[baseline_version]
    if result.macd_exclusions is not None:
        frames[f"macd_exclusions_{version}.csv"] = result.macd_exclusions
    if result.pullback_exclusions is not None:
        frames[f"pullback_exclusions_{version}.csv"] = result.pullback_exclusions
    for filename, frame in frames.items():
        label = "date" if filename.startswith("daily_") or filename.startswith(("industry_weights_", "industry_counts_")) else None
        if filename.startswith("monthly_"):
            label = "month"
        elif filename.startswith("yearly_"):
            label = "year"
        frame.to_csv(asset_dir / filename, index=label is not None, index_label=label)
    charts = _create_charts(result, dailies, monthly, asset_dir, version, baseline_version, exit_stages)
    return {"dailies": dailies, "monthly": monthly, "yearly": yearly, "stock_stats": stock_stats,
            "exit_stats": exit_stats, "industry_stats": industry_stats, "charts": charts,
            "directory": asset_dir.name}


def _format_value(column: str, value) -> str:
    if pd.isna(value):
        return "—"
    if column in {"volatility", "bias20", "drawdown20", "sma20_slope5"}:
        return _pct(value)
    if column in {"score", "trend_r2", "reference_price", "trigger_price", "dif", "dea", "macd_hist",
                  "previous_close", "previous_sma10", "sma10", "sma20"}:
        return _number(value)
    if column in {"avg_weight", "max_weight"}:
        return _pct(value)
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


def _daily_table(daily: pd.DataFrame) -> list[str]:
    frame = daily.reset_index().rename(columns={daily.index.name or "index": "date"})
    columns = ["date", "nav", "equity", "daily_pnl", "ret_net", "ret_gross", "cum_return", "drawdown",
               "n", "cash_value", "cash", "turnover_value", "cost_value"]
    return _table(frame, columns)


def _period_table(frame: pd.DataFrame) -> list[str]:
    rows = [[str(period), *[_pct(row[name]) for name in frame.columns]] for period, row in frame.iterrows()]
    lines = ["| 期间 | " + " | ".join(frame.columns) + " |",
             "|" + "|".join(["---"] * (len(frame.columns) + 1)) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def build_detail_sections(result: BacktestResult, assets: dict, initial_cash: float, *,
                          version: str = "v3") -> str:
    directory = assets["directory"]
    lines = [
        "", "## 图表与收益汇总", "",
        f"- 初始模拟资金：**{initial_cash:,.2f}**；小数份额权重撮合，不含整手、最低佣金和部分成交。",
        "- `reductions` 是实际减仓事件；`positions` 才是一次完整建仓到清仓的收益，二者不能混算胜率。",
        "- 行业权重按每日实际市值计算；数量不超过 2 只并不保证权重不超过 20%。", "",
        f"![组合净值]({directory}/equity_curve.png)", "",
        f"![组合回撤]({directory}/drawdown_curve.png)", "",
        f"![月度收益]({directory}/monthly_returns.png)", "",
        f"![完整持仓收益分布]({directory}/position_returns.png)", "",
        f"![持仓与现金]({directory}/positions_and_cash.png)", "",
        f"![退出信号与执行]({directory}/exit_stages.png)", "",
        f"![行业市值权重]({directory}/industry_weights.png)", "",
        "### 月度净收益", "", *_period_table(assets["monthly"]), "",
        "### 年度净收益", "", *_period_table(assets["yearly"]), "",
        "### 按申万一级行业统计（含期末未平仓估值）", "", *_table(assets["industry_stats"]), "",
        "### 按退出级别统计", "", *_table(assets["exit_stats"]), "",
        "### 按股票统计（含期末未平仓估值）", "", *_table(assets["stock_stats"]), "",
        "## 期末未平仓", "", *_table(result.open_positions), "",
        "## 明细文件", "",
        f"[每日]({directory}/daily_{version}.csv) · [减仓]({directory}/reductions_{version}.csv) · "
        f"[完整持仓]({directory}/positions_{version}.csv) · [进入信号]({directory}/selections_{version}.csv) · "
        f"[退出信号]({directory}/exit_signals_{version}.csv)", "",
        f"- 过热排除 {len(result.overheated_exclusions)} 条、平稳性排除 {len(result.smooth_exclusions)} 条："
        "完整记录仅保留在 CSV，不在 Markdown 展开，避免预览文件过大。",
        f"[过热排除 CSV]({directory}/overheated_exclusions_{version}.csv) · "
        f"[平稳性排除 CSV]({directory}/smooth_exclusions_{version}.csv) · "
        f"[行业排除 CSV]({directory}/industry_exclusions_{version}.csv) · "
        f"[行业每日权重]({directory}/industry_weights_{version}.csv) · "
        f"[行业每日数量]({directory}/industry_counts_{version}.csv)", "",
    ]
    if result.macd_exclusions is not None:
        lines += [
            f"- MACD 起点过滤 {len(result.macd_exclusions)} 条：仅对已通过 v3 趋势、过热和平稳性过滤的未持仓股票统计；"
            "完整记录仅保留在 CSV，不在 Markdown 展开。",
            f"[MACD 起点排除 CSV]({directory}/macd_exclusions_{version}.csv)", "",
        ]
    if result.pullback_exclusions is not None:
        lines += [
            f"- 回调位置/企稳过滤 {len(result.pullback_exclusions)} 条：仅对已通过前置过滤的未持仓股票统计；"
            "完整指标与多项排除原因仅保留在 CSV，不在 Markdown 展开。",
            f"[回调入场排除 CSV]({directory}/pullback_exclusions_{version}.csv)", "",
        ]
    if result.exit_signals["stage"].eq(0).any():
        lines += ["- `stage=0` 表示止损清仓；`signal_type` 区分 `stop_loss` 与 `sma_cross`，"
                  "止损记录包含实际买入参考价和触发价。", ""]
    if result.exit_signals["signal_type"].eq("profit_trailing").any():
        lines += ["- `stage=4` 表示浮盈回撤保护并清空全部剩余仓位；此时 `reference_price` 是持仓最高收盘，"
                  "`trigger_price` 是峰值回撤触发价。若与原均线信号同日合并，成交记录保留全部原因。", ""]
    lines += _collapsed(f"全部减仓成交（{len(result.reductions)} 条）", _table(result.reductions))
    lines += _collapsed(f"全部完整持仓（{len(result.positions)} 条，含未平仓）", _table(result.positions))
    lines += _collapsed(f"全部退出信号（{len(result.exit_signals)} 条）", _table(result.exit_signals))
    lines += _collapsed(f"全部进入信号及成交状态（{len(result.selections)} 条）", _table(result.selections))
    lines += _collapsed(f"行业排除明细（{len(result.industry_exclusions)} 条）", _table(result.industry_exclusions))
    lines += _collapsed(f"每日候选与空位统计（{len(result.selection_stats)} 条）", _table(result.selection_stats))
    lines += _collapsed(f"{version} 每日组合与收益（{len(result.daily)} 个交易日）",
                        _daily_table(assets["dailies"][version]))
    for name, daily in assets["dailies"].items():
        if name not in {version, "BM"}:
            lines += _collapsed(f"{name} 每日组合与收益", _daily_table(daily))
    lines += _collapsed("BM 每日参照", _daily_table(assets["dailies"]["BM"]))
    return "\n".join(lines) + "\n"


__all__ = ["stock_group_stats", "industry_group_stats", "write_report_assets", "build_detail_sections"]
