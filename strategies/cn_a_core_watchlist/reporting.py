"""核心观察池研究的组合、事件、完整持仓和图表报表。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.reporting import enrich_daily, period_returns
from strategies.cn_a_uptrend_v3.metrics import perf, summarize_result

from .features import CoreFeaturePanel

ARM_ORDER = ("v3_k10", "v3_k5", "pool_k5", "setup_k5", "core_setup_k5")
EVENT_ORDER = ("v3", "pool", "setup", "core_setup")
LABELS = {
    "v3_k10": "v3原10只", "v3_k5": "v3集中5只", "pool_k5": "仅核心池",
    "setup_k5": "仅精选入场", "core_setup_k5": "核心池＋精选入场",
    "v3": "v3候选", "pool": "核心池", "setup": "精选入场", "core_setup": "核心池∩精选入场",
}


def _pct(value, signed=True) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _money(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:+,.2f}"


def _number(value, digits=4) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _pool_diagnostics(core: CoreFeaturePanel, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    members = core.monthly_members.loc[core.monthly_members["rebalance_date"].between(start, end)].copy()
    base = core.monthly_stats.loc[core.monthly_stats["rebalance_date"].between(start, end)].copy()
    dates = sorted(members["rebalance_date"].unique())
    date_i = {date: i for i, date in enumerate(dates)}
    turnover_rows = []
    previous = None
    for date in dates:
        current = set(members.loc[members["rebalance_date"].eq(date), "code"])
        intersection = len(current & previous) if previous is not None else 0
        turnover_rows.append({
            "rebalance_date": date,
            "replacement_turnover": (np.nan if previous is None else 1.0 - intersection / max(len(current), 1)),
            "jaccard_turnover": (np.nan if previous is None else 1.0 - intersection / max(len(current | previous), 1)),
        })
        previous = current
    turnover = pd.DataFrame(turnover_rows)
    if not base.empty:
        base = base.drop(columns="turnover", errors="ignore")
        if turnover.empty:
            base["replacement_turnover"] = np.nan
            base["jaccard_turnover"] = np.nan
        else:
            base = base.merge(turnover, on="rebalance_date", how="left", validate="one_to_one")
    stability_rows = []
    for code, frame in members.groupby("code"):
        sequence = sorted(date_i[date] for date in frame["rebalance_date"])
        run = longest = 1
        for left, right in zip(sequence, sequence[1:]):
            run = run + 1 if right == left + 1 else 1
            longest = max(longest, run)
        stability_rows.append({
            "code": code, "industry": frame["industry"].iloc[0], "appearances": len(sequence),
            "longest_consecutive_months": longest,
        })
    stability = pd.DataFrame(stability_rows)
    summary = {
        "replacement_turnover_mean": float(base["replacement_turnover"].mean()) if not base.empty else np.nan,
        "jaccard_turnover_mean": float(base["jaccard_turnover"].mean()) if not base.empty else np.nan,
        "single_appearance_share": float(stability["appearances"].eq(1).mean()) if not stability.empty else np.nan,
        "consecutive_months_median": float(stability["longest_consecutive_months"].median()) if not stability.empty else np.nan,
    }
    return members, base, stability, summary


def add_position_paths(positions: pd.DataFrame, reductions: pd.DataFrame,
                       close: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for position in positions.itertuples():
        entry_i = close.index.get_loc(position.entry_date)
        events = reductions.loc[reductions["position_id"].eq(position.position_id)].sort_values("exit_date")
        final_date = position.exit_date if position.status == "closed" else position.mark_date
        final_i = close.index.get_loc(final_date)
        dates = [position.entry_date]
        values = [float(position.entry_open)]
        daily = close[position.code].iloc[entry_i:final_i + 1]
        dates.extend(daily.index)
        values.extend(daily.to_numpy(float))
        if position.status == "closed":
            dates.append(position.exit_date)
            values.append(float(events.iloc[-1]["exit_open"]))
        valid_dates = pd.DatetimeIndex(dates)
        values = np.asarray(values, dtype=float)
        valid = np.isfinite(values) & (values > 0)
        values, valid_dates = values[valid], valid_dates[valid]
        peak = np.maximum.accumulate(values)
        rows.append({
            "position_id": position.position_id,
            "mfe_price": values.max() / position.entry_open - 1.0,
            "mae_price": values.min() / position.entry_open - 1.0,
            "price_max_drawdown": np.min(values / peak - 1.0),
            "peak_to_end": values[-1] / values.max() - 1.0,
        })
    if not rows:
        return positions.copy()
    return positions.merge(pd.DataFrame(rows), on="position_id", how="left", validate="one_to_one")


def _group_stats(result, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    positions = result.positions
    if positions.empty:
        return pd.DataFrame(), pd.DataFrame()
    stock = positions.groupby(["code", "industry"], dropna=False).agg(
        positions=("position_id", "size"), net_pnl=("net_pnl", "sum"),
        avg_net_ret=("net_ret", "mean")).reset_index()
    closed = positions.loc[positions["status"].eq("closed")]
    wins = closed.groupby("code")["net_pnl"].apply(lambda values: values.gt(0).mean())
    stock["closed_win_rate"] = stock["code"].map(wins)
    stock = stock.sort_values("net_pnl", kind="stable")
    industry = positions.groupby("industry", dropna=False).agg(
        positions=("position_id", "size"), net_pnl=("net_pnl", "sum"),
        avg_net_ret=("net_ret", "mean")).reset_index()
    industry["avg_weight"] = industry["industry"].map(result.industry_weights.mean())
    industry["max_weight"] = industry["industry"].map(result.industry_weights.max())
    industry["max_positions"] = industry["industry"].map(result.industry_counts.max())
    industry = industry.sort_values("net_pnl", kind="stable")
    return stock, industry


def _metrics(result) -> dict:
    values = summarize_result(result.daily, result.positions)
    positions = result.positions
    pnl = positions["net_pnl"] if not positions.empty else pd.Series(dtype=float)
    total = float(pnl.sum())
    values.update({
        "positions_total": int(len(positions)), "open_positions": int(positions["status"].eq("open").sum()),
        "total_cost": float(result.daily["cost_value"].sum()), "net_profit": total,
        "net_without_top1": total - float(pnl.nlargest(1).sum()),
        "net_without_top5": total - float(pnl.nlargest(5).sum()) if len(pnl) > 5 else np.nan,
        "max_industry_weight": float(result.industry_weights.max().max()) if not result.industry_weights.empty else 0.0,
        "max_industry_count": int(result.industry_counts.to_numpy().max()) if not result.industry_counts.empty else 0,
    })
    return values


def _write_charts(output: Path, dailies: dict[str, pd.DataFrame], events: dict[str, dict],
                  core: CoreFeaturePanel, result, start: str, end: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {
        "v3_k10": "#777777", "v3_k5": "#aa8800", "pool_k5": "#4878a8",
        "setup_k5": "#c8553d", "core_setup_k5": "#228866", "BM": "#222222",
    }
    created = []
    fig, ax = plt.subplots(figsize=(13, 7))
    for name, daily in dailies.items():
        ax.plot(daily.index, daily["nav"], label=LABELS.get(name, name), color=colors[name], linewidth=1.2)
    ax.axhline(1.0, color="black", linewidth=0.6, alpha=0.4)
    ax.set_title("Portfolio NAV (all arms start with cash)")
    ax.set_ylabel("NAV")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output / "equity_comparison.png", dpi=160)
    plt.close(fig)
    created.append("equity_comparison.png")

    fig, ax = plt.subplots(figsize=(13, 6))
    for name in ("core_setup_k5", "v3_k10", "BM"):
        daily = dailies[name]
        ax.plot(daily.index, daily["drawdown"] * 100, label=LABELS.get(name, name), color=colors[name])
    ax.set_title("Main Arm vs v3 and Equal-weight BM: Drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "drawdown_comparison.png", dpi=160)
    plt.close(fig)
    created.append("drawdown_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(result.daily.index, result.daily["n"], color=colors["core_setup_k5"])
    axes[0].axhline(5, color="black", linestyle="--", linewidth=0.7)
    axes[0].set_ylim(-0.1, 5.4)
    axes[0].set_ylabel("Held positions")
    axes[0].set_title("Core + Selective Entry: Positions and Cash")
    axes[1].plot(result.daily.index, result.daily["cash"] * 100, color=colors["core_setup_k5"])
    axes[1].set_ylabel("Cash (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "positions_and_cash.png", dpi=160)
    plt.close(fig)
    created.append("positions_and_cash.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = [name for name in EVENT_ORDER if name in events]
    x = np.arange(len(names))
    medians = [events[name]["summary"].get("excess20_median", np.nan) * 100 for name in names]
    continuation = [events[name]["summary"].get("continuation20_rate", np.nan) * 100 for name in names]
    axes[0].bar(x, medians, color=["#777777", "#4878a8", "#c8553d", "#228866"])
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_ylabel("Median 20-day excess return (pp)")
    axes[0].set_title("Candidate Forward Paths")
    axes[1].bar(x, continuation, color=["#777777", "#4878a8", "#c8553d", "#228866"])
    axes[1].set_ylabel("20-day continuation (%)")
    axes[1].set_title("Positive Excess and MFE >= 5%")
    for ax in axes:
        ax.set_xticks(x, [LABELS[name] for name in names], rotation=15, ha="right")
        ax.grid(axis="y", alpha=0.25)
        for i, name in enumerate(names):
            complete = events[name]["summary"].get("complete20", 0)
            ax.text(i, 0, f"n={complete}", ha="center", va="bottom", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(output / "event_outcomes.png", dpi=160)
    plt.close(fig)
    created.append("event_outcomes.png")

    members, stats, _, _ = _pool_diagnostics(core, start, end)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if members.empty:
        axes[0].text(0.5, 0.5, "No pool members", ha="center", va="center", transform=axes[0].transAxes)
    else:
        counts = members.groupby("industry").size().div(max(len(stats), 1)).sort_values()
        counts = counts.tail(12)
        axes[0].barh(counts.index, counts.values, color="#4878a8")
        axes[0].set_xlabel("Average names per monthly pool")
        axes[0].set_title("Core Pool Industry Composition (top 12)")
    axes[1].plot(stats["rebalance_date"], stats["replacement_turnover"] * 100,
                 marker="o", color="#228866", label="Replacement")
    axes[1].plot(stats["rebalance_date"], stats["jaccard_turnover"] * 100,
                 marker=".", color="#4878a8", label="Jaccard distance")
    axes[1].set_ylabel("Pool turnover (%)")
    axes[1].set_title("Monthly Watchlist Turnover")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "pool_composition.png", dpi=160)
    plt.close(fig)
    created.append("pool_composition.png")

    closed = result.positions.loc[result.positions["status"].eq("closed")]
    fig, ax = plt.subplots(figsize=(10, 5))
    if closed.empty:
        ax.text(0.5, 0.5, "No closed positions", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.hist(closed["net_ret"] * 100, bins=min(25, max(5, len(closed) // 2)), color="#228866", alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_xlabel("Net return per complete position (%)")
        ax.set_ylabel("Count")
    ax.set_title("Core + Selective Entry: Position Returns")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "position_returns.png", dpi=160)
    plt.close(fig)
    created.append("position_returns.png")
    return created


def _position_table(positions: pd.DataFrame) -> list[str]:
    headers = ["代码", "行业", "信号日", "买入日", "买价", "池形成日", "池排名", "稳定分",
               "20日涨幅", "SMA20乖离", "收缩比", "成交额比", "退出日", "退出理由", "持有日",
               "MFE/MAE", "净收益", "净盈亏", "状态"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in positions.itertuples():
        contraction = row.vol10_before / row.vol60_before if row.vol60_before and np.isfinite(row.vol60_before) else np.nan
        reasons = str(row.exit_reasons).replace("|", " / ") if pd.notna(row.exit_reasons) and row.exit_reasons else "—"
        lines.append(
            f"| {row.code} | {row.industry} | {_date(row.signal_date)} | {_date(row.entry_date)} | "
            f"{row.entry_open:.2f} | {_date(row.pool_asof)} | {_number(row.pool_rank, 0)} | "
            f"{_number(row.stable_score)} | {_pct(row.return20)} | {_pct(row.bias20)} | "
            f"{_number(contraction, 2)} | {_number(row.amount_ratio, 2)} | {_date(row.exit_date)} | "
            f"{reasons} | {row.holding_days} | {_pct(row.mfe_price)} / {_pct(row.mae_price)} | "
            f"{_pct(row.net_ret)} | {_money(row.net_pnl)} | {row.status} |"
        )
    if positions.empty:
        lines.append("| — | 无实际持仓 | " + " | ".join(["—"] * (len(headers) - 2)) + " |")
    return lines


def write_window(output: Path, *, label: str, start: str, end: str, results: dict,
                 bm: pd.DataFrame, close: pd.DataFrame, events: dict[str, dict],
                 core: CoreFeaturePanel) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    main = results["core_setup_k5"]
    main.positions = add_position_paths(main.positions, main.reductions, close)
    metrics = {name: _metrics(result) for name, result in results.items()}
    bm_daily = bm.loc[start:end].copy()
    bm_daily["cash"] = bm_daily["n"].eq(0).astype(float)
    bm_metrics = perf(bm_daily)
    initial_cash = 1_000_000.0
    dailies = {name: enrich_daily(result.daily, initial_cash) for name, result in results.items()}
    dailies["BM"] = enrich_daily(bm_daily, initial_cash)
    monthly = period_returns(dailies, "M")
    monthly.to_csv(output / "monthly_returns.csv", index_label="month")
    dailies["BM"].to_csv(output / "daily_BM.csv", index_label="date")

    for name, result in results.items():
        dailies[name].to_csv(output / f"daily_{name}.csv", index_label="date")
        for attribute, filename in (
            ("positions", "positions"), ("selections", "selections"), ("reductions", "reductions"),
            ("exit_signals", "exit_signals"), ("industry_exclusions", "industry_exclusions"),
            ("selection_stats", "selection_stats"), ("industry_weights", "industry_weights"),
            ("industry_counts", "industry_counts"),
        ):
            frame = getattr(result, attribute)
            index = attribute in {"industry_weights", "industry_counts"}
            frame.to_csv(output / f"{filename}_{name}.csv", index=index, index_label="date" if index else None)
    stock_stats, industry_stats = _group_stats(main, close)
    stock_stats.to_csv(output / "stock_stats_core_setup.csv", index=False)
    industry_stats.to_csv(output / "industry_stats_core_setup.csv", index=False)

    for name, data in events.items():
        data["events"].to_csv(output / f"events_{name}.csv", index=False, float_format="%.10f")
        data["daily"].reset_index().to_csv(output / f"candidate_days_{name}.csv", index=False, float_format="%.10f")
        data["market_groups"].to_csv(output / f"market_groups_{name}.csv", index=False, float_format="%.10f")
        data["industry_groups"].to_csv(output / f"industry_groups_{name}.csv", index=False, float_format="%.10f")
    charts = _write_charts(output, dailies, events, core, main, start, end)

    pool_members, pool_stats, pool_stability, pool_diagnostics = _pool_diagnostics(core, start, end)
    pool_stats.to_csv(output / "pool_turnover.csv", index=False, float_format="%.10f")
    pool_stability.to_csv(output / "pool_stock_stability.csv", index=False)
    main_metrics = metrics["core_setup_k5"]
    lines = [
        f"## {label}（{start} → {end}）", "",
        "### 组合对照", "",
        "所有组合均从空仓开始；新臂与 v3 集中对照统一使用原三级退出。收益包含成本，期末未平仓按最后有效收盘估值。", "",
        "| 组合 | 总收益 | MDD | Sharpe | 换手/年 | 平均持仓 | 平均现金 | 实际持仓 | 清仓胜率 | 清仓均收益 | 成本 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARM_ORDER:
        row = metrics[name]
        lines.append(
            f"| {LABELS[name]} | {_pct(row['total_return'])} | {_pct(row['max_drawdown'])} | "
            f"{_number(row['sharpe'], 2)} | {_number(row['turnover_yr'], 2)} | {_number(row['n_mean'], 2)} | "
            f"{_pct(row['cash_mean'], False)} | {row['positions_total']} | {_pct(row['win_rate'], False)} | "
            f"{_pct(row['avg_net_ret'])} | {row['total_cost']:,.2f} |"
        )
    lines.append(
        f"| 全A等权BM | {_pct(bm_metrics['total_return'])} | {_pct(bm_metrics['max_drawdown'])} | "
        f"{_number(bm_metrics['sharpe'], 2)} | {_number(bm_metrics['turnover_yr'], 2)} | — | — | — | — | — | — |"
    )
    lines += [
        "",
        f"- 主组合相对仅核心池的收益差：**{main_metrics['total_return'] - metrics['pool_k5']['total_return']:+.2%}**；"
        f"相对仅精选入场：**{main_metrics['total_return'] - metrics['setup_k5']['total_return']:+.2%}**。"
        "这些是整体规则差，不是统计显著性或单因子因果贡献。",
        f"- 主组合净盈亏 **{_money(main_metrics['net_profit'])}**；去掉盈利最高 1 笔后为 "
        f"**{_money(main_metrics['net_without_top1'])}**，去掉最高 5 笔后为 **{_money(main_metrics['net_without_top5'])}**。"
        f"单行业实际数量峰值 {main_metrics['max_industry_count']}，市值权重峰值 {_pct(main_metrics['max_industry_weight'], False)}。",
        "", "### 全量候选事件对照", "",
        "| 候选 | 去重事件 | 股票数 | 完整20日 | 20日收益中位 | 超额中位 | 按日超额均值 | 延续率 | 先去+5% | 先去-5% | 去右尾均值 | 实际成交覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in EVENT_ORDER:
        row = events[name]["summary"]
        total_positions = len(results[{"v3": "v3_k10", "pool": "pool_k5", "setup": "setup_k5",
                                      "core_setup": "core_setup_k5"}[name]].positions)
        lines.append(
            f"| {LABELS[name]} | {row.get('events', 0)} | {row.get('unique_codes', 0)} | {row.get('complete20', 0)} | "
            f"{_pct(row.get('ret20_median'))} | {_pct(row.get('excess20_median'))} | "
            f"{_pct(row.get('daily_excess20'))} | {_pct(row.get('continuation20_rate'), False)} | "
            f"{_pct(row.get('path_up_first_rate'), False)} | {_pct(row.get('path_down_first_rate'), False)} | "
            f"{_pct(row.get('excess20_mean_without_top5pct'))} | {row.get('actual_entries', 0)} / {total_positions} |"
        )
    lines += [
        "",
        "先去 +5%/-5% 的分母是完整 20 日路径，未触及任一屏障的 `neither` 也在分母中；它不是实际止损/止盈成交率。"
        "实际成交覆盖的分子会受到同股 20 日去重影响，不是遗漏交易。", "",
        f"- 月度形成 {len(pool_stats)} 次，平均入选 {_number(pool_stats['selected'].mean(), 1)} 只，"
        f"平均每月替换 {_pct(pool_diagnostics['replacement_turnover_mean'], False)}；"
        f"窗口内累计出现 {pool_members['code'].nunique()} 只股票，仅出现一个月的股票占 "
        f"{_pct(pool_diagnostics['single_appearance_share'], False)}，单股连续留存月数中位数为 "
        f"{_number(pool_diagnostics['consecutive_months_median'], 1)}。替换率按当月 20 只中的新代码比例计算。",
        f"- 核心池∩精选入场相对仅核心池的 20 日超额中位差："
        f"{events['core_setup']['summary'].get('excess20_median', np.nan) - events['pool']['summary'].get('excess20_median', np.nan):+.2%}；"
        f"相对仅精选入场：{events['core_setup']['summary'].get('excess20_median', np.nan) - events['setup']['summary'].get('excess20_median', np.nan):+.2%}。",
        "", "### 图表", "",
        "![五臂净值](equity_comparison.png)" if output == Path(".") else f"![五臂净值]({output.name}/equity_comparison.png)", "",
        f"![回撤]({output.name}/drawdown_comparison.png)", "",
        f"![持仓与现金]({output.name}/positions_and_cash.png)", "",
        f"![事件结果]({output.name}/event_outcomes.png)", "",
        f"![观察池构成]({output.name}/pool_composition.png)", "",
        f"![主组合持仓收益]({output.name}/position_returns.png)", "",
        "### 主组合全部实际持仓", "",
        "收缩比=`vol10_before/vol60_before`；MFE/MAE 是实际买入开盘、持有期有效收盘和最终卖出开盘形成的价格路径，"
        "不是分级减仓后的组合收益。每笔全部减仓价格、日期与理由见 `reductions_core_setup_k5.csv`。", "",
        *_position_table(main.positions.sort_values(["entry_date", "position_id"], kind="stable")), "",
        "### 明细文件", "",
        f"[主组合持仓]({output.name}/positions_core_setup_k5.csv) · "
        f"[进入信号与全部入场指标]({output.name}/selections_core_setup_k5.csv) · "
        f"[全部减仓]({output.name}/reductions_core_setup_k5.csv) · "
        f"[退出信号]({output.name}/exit_signals_core_setup_k5.csv) · "
        f"[每日权益]({output.name}/daily_core_setup_k5.csv)", "",
        f"[按股票统计]({output.name}/stock_stats_core_setup.csv) · "
        f"[按行业统计]({output.name}/industry_stats_core_setup.csv) · "
        f"[主候选事件]({output.name}/events_core_setup.csv) · "
        f"[市场分组]({output.name}/market_groups_core_setup.csv) · "
        f"[行业分组]({output.name}/industry_groups_core_setup.csv) · "
        f"[观察池替换率]({output.name}/pool_turnover.csv) · "
        f"[逐股入池留存]({output.name}/pool_stock_stability.csv)", "",
        "其他四臂同名 CSV 均保存在本窗口目录；大规模候选和排除原因不内嵌 Markdown。", "",
    ]
    return {
        "label": label, "start": start, "end": end, "metrics": metrics, "bm": bm_metrics,
        "events": {name: {"summary": data["summary"], "flow": data["flow"]} for name, data in events.items()},
        "pool": {
            "rebalances": int(len(pool_stats)), "unique_codes": int(pool_members["code"].nunique()),
            "selected_mean": float(pool_stats["selected"].mean()) if len(pool_stats) else np.nan,
            **pool_diagnostics,
        },
        "charts": charts, "section": "\n".join(lines),
    }


def latest_pool_table(core: CoreFeaturePanel) -> list[str]:
    if core.monthly_members.empty:
        return ["无有效观察池成员。"]
    date = core.monthly_members["rebalance_date"].max()
    frame = core.monthly_members.loc[core.monthly_members["rebalance_date"].eq(date)].sort_values("pool_rank")
    lines = [
        f"最新月度形成日：**{_date(date)}**。这只是按冻结公式得到的研究名单，不是买入建议；实际入场仍需 setup。", "",
        "| 排名 | 代码 | 行业 | 稳定分 | 252日收益 | 下行波动 | 四季一致性 | 20日成交额中位（百万） |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.pool_rank} | {row.code} | {row.industry} | {_number(row.stable_score)} | "
            f"{_pct(row.return252)} | {_pct(row.downside_vol252, False)} | "
            f"{_pct(row.excess_consistency, False)} | {row.amount20 / 1e6:,.1f} |"
        )
    return lines


__all__ = ["ARM_ORDER", "EVENT_ORDER", "LABELS", "add_position_paths", "latest_pool_table", "write_window"]
