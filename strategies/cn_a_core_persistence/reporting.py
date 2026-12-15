"""核心名单稳定性、同股重复样本和实际交易的完整报表。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.reporting import enrich_daily
from strategies.cn_a_uptrend_v3.metrics import perf, summarize_result


METHOD_LABELS = {"rank_reset": "月度排名重选", "eligible_retention": "原资格留存"}
RESULT_LABELS = {"rank_setup_k5": "排名池＋精选入场", "retention_setup_k5": "留存池＋精选入场"}
PERIOD_LABELS = {
    "full": "全程诊断", "history": "历史两年", "recent": "原开发窗口", "forward": "新增后续",
}


def _pct(value, signed=True) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _number(value, digits=2) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _money(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:+,.2f}"


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def portfolio_metrics(result) -> dict:
    values = summarize_result(result.daily, result.positions)
    pnl = result.positions["net_pnl"] if not result.positions.empty else pd.Series(dtype=float)
    values.update({
        "positions_total": int(len(result.positions)),
        "unique_codes": int(result.positions["code"].nunique()),
        "open_positions": int(result.positions["status"].eq("open").sum()),
        "net_profit": float(pnl.sum()),
        "net_without_top1": float(pnl.sum() - pnl.nlargest(1).sum()),
        "net_without_top5": float(pnl.sum() - pnl.nlargest(5).sum()) if len(pnl) > 5 else np.nan,
        "total_cost": float(result.daily["cost_value"].sum()),
        "max_industry_count": int(result.industry_counts.to_numpy().max()) if not result.industry_counts.empty else 0,
        "max_industry_weight": float(result.industry_weights.max().max()) if not result.industry_weights.empty else 0.0,
    })
    return values


def actual_stock_summary(positions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, frame in positions.groupby("code", sort=True):
        frame = frame.sort_values("actual_trade_seq")
        closed = frame.loc[frame["status"].eq("closed")]
        repeated = frame.loc[frame["actual_trade_seq"].gt(1)]
        rows.append({
            "code": code, "industry": frame["industry"].iloc[-1], "actual_positions": len(frame),
            "closed_positions": int(len(closed)), "open_positions": int(frame["status"].eq("open").sum()),
            "trading_years": int(pd.to_datetime(frame["entry_date"]).dt.year.nunique()),
            "first_entry": frame["entry_date"].min(), "last_entry": frame["entry_date"].max(),
            "repeat_positions": len(repeated), "net_pnl": frame["net_pnl"].sum(),
            "net_ret_median": frame["net_ret"].median(),
            "closed_win_rate": closed["net_pnl"].gt(0).mean() if len(closed) else np.nan,
            "repeat_net_pnl": repeated["net_pnl"].sum(),
            "repeat_net_ret_median": repeated["net_ret"].median() if len(repeated) else np.nan,
        })
    return pd.DataFrame(rows)


def actual_repeat_metrics(positions: pd.DataFrame) -> dict:
    stocks = actual_stock_summary(positions)
    repeated = positions.loc[positions["actual_trade_seq"].gt(1)]
    closed_repeat = repeated.loc[repeated["status"].eq("closed")]
    return {
        "positions": int(len(positions)), "unique_codes": int(positions["code"].nunique()),
        "codes_with_multiple_positions": int(stocks["actual_positions"].ge(2).sum()) if len(stocks) else 0,
        "repeat_positions": int(len(repeated)),
        "repeat_closed_positions": int(len(closed_repeat)),
        "repeat_closed_win_rate": float(closed_repeat["net_pnl"].gt(0).mean()) if len(closed_repeat) else np.nan,
        "repeat_net_pnl": float(repeated["net_pnl"].sum()),
        "codes_with_positions_cross_2_years": int(stocks["trading_years"].ge(2).sum()) if len(stocks) else 0,
    }


def _write_charts(output: Path, diagnostics: dict, events: dict, results: dict,
                  bm: pd.DataFrame) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"rank_reset": "#4878a8", "eligible_retention": "#228866"}
    created = []

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for method, color in colors.items():
        turnover = diagnostics[method]["full"]["turnover"]
        axes[0].plot(turnover["rebalance_date"], turnover["replacement"] * 100,
                     label=METHOD_LABELS[method], color=color, linewidth=1.1)
        axes[1].plot(turnover["rebalance_date"], turnover["conditional_retention"] * 100,
                     label=METHOD_LABELS[method], color=color, linewidth=1.1)
    axes[0].set_ylabel("Replacement (%)")
    axes[1].set_ylabel("Conditional retention (%)")
    axes[0].set_title("Monthly Watchlist Replacement")
    axes[1].set_title("Previous Members Retained at Next Review")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "pool_turnover.png", dpi=160)
    plt.close(fig)
    created.append("pool_turnover.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for method, color in colors.items():
        curve = diagnostics[method]["full"]["retention"]
        ax.plot(curve["lag_reviews"], curve["retention_rate"] * 100, marker="o",
                label=METHOD_LABELS[method], color=color)
    ax.axhline(50, color="black", linestyle="--", linewidth=0.7, label="50% reference")
    ax.set_xticks([1, 3, 6, 12])
    ax.set_xlabel("Monthly reviews after cohort formation")
    ax.set_ylabel("Members retained (%)")
    ax.set_title("Fixed-horizon Watchlist Retention")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "retention_curve.png", dpi=160)
    plt.close(fig)
    created.append("retention_curve.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    counts = events["rank_reset"]["exit_counts"].head(10).sort_values("exits")
    if counts.empty:
        ax.text(0.5, 0.5, "No exits", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.barh(counts["exit_reason"], counts["exits"], color="#4878a8")
    ax.set_xlabel("Previous-member exits (multiple reasons allowed)")
    ax.set_title("Why the Monthly Ranking Pool Replaces Members")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "exit_reasons.png", dpi=160)
    plt.close(fig)
    created.append("exit_reasons.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    bins = np.arange(1, 15) - 0.5
    for method, color in colors.items():
        spells = diagnostics[method]["full"]["spells"]
        values = spells["months"].clip(upper=14)
        ax.hist(values, bins=bins, weights=np.ones(len(values)) / max(len(values), 1) * 100,
                alpha=0.5, label=METHOD_LABELS[method], color=color)
    ax.set_xticks(range(1, 15), [str(i) if i < 14 else "14+" for i in range(1, 15)])
    ax.set_xlabel("Consecutive monthly reviews per spell")
    ax.set_ylabel("Share of spells (%)")
    ax.set_title("Watchlist Spell Length")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "spell_distribution.png", dpi=160)
    plt.close(fig)
    created.append("spell_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method, color in colors.items():
        ladder = events[method]["repeat"]["sample_ladder"]
        axes[0].plot(ladder["min_complete20_per_code"], ladder["codes"], marker="o",
                     label=METHOD_LABELS[method], color=color)
        axes[1].plot(ladder["min_complete20_per_code"], ladder["codes_cross_2_years"], marker="o",
                     label=METHOD_LABELS[method], color=color)
    axes[0].set_title("Stocks with Enough Complete 20-day Events")
    axes[1].set_title("Same Stocks Spanning at Least Two Years")
    for ax in axes:
        ax.set_xticks([1, 2, 3, 5])
        ax.set_xlabel("Minimum complete events per stock")
        ax.set_ylabel("Number of stocks")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "repeat_sample_ladder.png", dpi=160)
    plt.close(fig)
    created.append("repeat_sample_ladder.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, method, color in zip(axes, ("rank_reset", "eligible_retention"), ("#4878a8", "#228866")):
        pairs = events[method]["repeat"]["split_half"]
        if pairs.empty:
            ax.text(0.5, 0.5, "No stocks with 4 complete events", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.scatter(pairs["early_excess20_median"] * 100, pairs["late_excess20_median"] * 100,
                       s=22, alpha=0.65, color=color)
            values = np.concatenate([pairs["early_excess20_median"], pairs["late_excess20_median"]]).astype(float)
            bound = max(np.nanmax(np.abs(values)) * 110, 1.0)
            ax.plot([-bound, bound], [-bound, bound], color="black", linewidth=0.6, alpha=0.4)
            ax.set_xlim(-bound, bound)
            ax.set_ylim(-bound, bound)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_xlabel("Early-half median excess (pp)")
        ax.set_ylabel("Late-half median excess (pp)")
        ax.set_title(METHOD_LABELS[method])
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "repeat_split_half.png", dpi=160)
    plt.close(fig)
    created.append("repeat_split_half.png")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    initial_cash = 1_000_000.0
    for name, result in results.items():
        daily = enrich_daily(result.daily, initial_cash)
        method = "rank_reset" if name.startswith("rank") else "eligible_retention"
        axes[0].plot(daily.index, daily["nav"], label=RESULT_LABELS[name], color=colors[method])
        axes[1].plot(daily.index, daily["drawdown"] * 100, label=RESULT_LABELS[name], color=colors[method])
    bm_daily = enrich_daily(bm.loc[results["retention_setup_k5"].daily.index.min():], initial_cash)
    axes[0].plot(bm_daily.index, bm_daily["nav"], label="Equal-weight BM", color="#333333", linewidth=0.9)
    axes[1].plot(bm_daily.index, bm_daily["drawdown"] * 100, label="Equal-weight BM", color="#333333", linewidth=0.9)
    axes[0].axhline(1.0, color="black", linewidth=0.5)
    axes[0].set_ylabel("NAV")
    axes[1].set_ylabel("Drawdown (%)")
    axes[0].set_title("Diagnostic Portfolios (Secondary Outcome)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "portfolio_comparison.png", dpi=160)
    plt.close(fig)
    created.append("portfolio_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, result in results.items():
        method = "rank_reset" if name.startswith("rank") else "eligible_retention"
        stocks = actual_stock_summary(result.positions)
        axes[0].hist(stocks["actual_positions"], bins=np.arange(1, stocks["actual_positions"].max() + 2) - 0.5,
                     alpha=0.5, label=RESULT_LABELS[name], color=colors[method])
        repeat = actual_repeat_metrics(result.positions)
        axes[1].bar(RESULT_LABELS[name], repeat["repeat_positions"], color=colors[method])
    axes[0].set_xlabel("Actual positions per stock")
    axes[0].set_ylabel("Number of stocks")
    axes[0].set_title("Actual Same-stock Trading Frequency")
    axes[1].set_ylabel("Positions after each stock's first")
    axes[1].set_title("Actual Repeat Positions")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "actual_repeat_positions.png", dpi=160)
    plt.close(fig)
    created.append("actual_repeat_positions.png")
    return created


def _position_lines(positions: pd.DataFrame) -> list[str]:
    headers = ["代码", "次序", "行业", "信号日", "买入日", "买价", "池形成日", "池排名", "稳定分",
               "20日涨幅", "SMA20乖离", "收缩比", "成交额比", "退出日", "退出理由", "持有日",
               "MFE/MAE", "净收益", "净盈亏", "状态"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in positions.itertuples():
        reasons = str(row.exit_reasons).replace("|", " / ") if pd.notna(row.exit_reasons) and row.exit_reasons else "—"
        contraction = row.vol10_before / row.vol60_before if row.vol60_before and np.isfinite(row.vol60_before) else np.nan
        lines.append(
            f"| {row.code} | {row.actual_trade_seq} | {row.industry} | {_date(row.signal_date)} | "
            f"{_date(row.entry_date)} | {row.entry_open:.2f} | {_date(row.pool_asof)} | "
            f"{_number(row.pool_rank, 0)} | {_number(row.stable_score, 4)} | {_pct(row.return20)} | "
            f"{_pct(row.bias20)} | {_number(contraction, 2)} | {_number(row.amount_ratio, 2)} | "
            f"{_date(row.exit_date)} | {reasons} | {row.holding_days} | "
            f"{_pct(row.mfe_price)} / {_pct(row.mae_price)} | {_pct(row.net_ret)} | "
            f"{_money(row.net_pnl)} | {row.status} |"
        )
    if positions.empty:
        lines.append("| — | — | 无实际持仓 | " + " | ".join(["—"] * (len(headers) - 3)) + " |")
    return lines


def _latest_pool_lines(members: pd.DataFrame) -> list[str]:
    if members.empty:
        return ["当前没有有效观察池成员。"]
    date = members["rebalance_date"].max()
    frame = members.loc[members["rebalance_date"].eq(date)].sort_values("pool_rank")
    lines = [
        f"最新形成日：**{_date(date)}**。这是资格留存公式的研究输出，不是直接买入建议。", "",
        "| 排名 | 代码 | 行业 | 来源 | 连续复核 | 稳定分 | 252日收益 | 下行波动 | 四季一致性 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.pool_rank} | {row.code} | {row.industry} | {row.entry_type} | "
            f"{row.consecutive_reviews} | {_number(row.stable_score, 4)} | {_pct(row.return252)} | "
            f"{_pct(row.downside_vol252, False)} | {_pct(row.excess_consistency, False)} |"
        )
    return lines


def write_report(report: Path, *, generated: str, periods: tuple, core, retention,
                 reviews: dict[str, pd.DataFrame], diagnostics: dict, events: dict,
                 results: dict, bm: pd.DataFrame) -> dict:
    output = report.with_suffix("")
    output.mkdir(parents=True, exist_ok=True)
    core.monthly_members.to_csv(output / "pool_members_rank_reset.csv", index=False, float_format="%.10f")
    retention.monthly_members.to_csv(output / "pool_members_eligible_retention.csv", index=False, float_format="%.10f")
    retention.monthly_stats.to_csv(output / "pool_review_stats_eligible_retention.csv", index=False, float_format="%.10f")
    for method, frame in reviews.items():
        frame.to_csv(output / f"pool_reviews_{method}.csv", index=False, float_format="%.10f")
    for method, period_data in diagnostics.items():
        for period, data in period_data.items():
            for key in ("turnover", "spells", "appearances", "retention_detail", "retention"):
                data[key].to_csv(output / f"pool_{key}_{method}_{period}.csv", index=False, float_format="%.10f")

    metrics = {name: portfolio_metrics(result) for name, result in results.items()}
    actual = {}
    for name, result in results.items():
        actual[name] = actual_repeat_metrics(result.positions)
        actual_stock_summary(result.positions).to_csv(output / f"actual_stock_summary_{name}.csv", index=False, float_format="%.10f")
        for attribute in ("daily", "positions", "selections", "reductions", "exit_signals", "industry_exclusions",
                          "selection_stats", "industry_weights", "industry_counts"):
            frame = getattr(result, attribute)
            has_index = attribute in {"industry_weights", "industry_counts"} or attribute == "daily"
            frame.to_csv(output / f"{attribute}_{name}.csv", index=has_index,
                         index_label="date" if has_index else None, float_format="%.10f")

    for method, data in events.items():
        for key in ("events", "market_groups", "industry_groups"):
            data[key].to_csv(output / f"{key}_{method}.csv", index=False, float_format="%.10f")
        data["candidate_days"].reset_index().to_csv(
            output / f"candidate_days_{method}.csv", index=False, float_format="%.10f")
        for key in ("stocks", "sample_ladder", "stages", "yearly", "split_half"):
            data["repeat"][key].to_csv(output / f"repeat_{key}_{method}.csv", index=False, float_format="%.10f")
        data["exit_counts"].to_csv(output / f"exit_reasons_{method}_full.csv", index=False)
    charts = _write_charts(output, diagnostics, events, results, bm)
    rank_reviews = reviews["rank_reset"]
    rank_exits = rank_reviews.loc[
        pd.to_datetime(rank_reviews["review_date"]).between(periods[0].start, periods[0].end)
        & ~rank_reviews["retained"].fillna(False).astype(bool)]
    rank_driven = rank_exits["exit_reasons"].fillna("").str.contains("rank_or_industry_capacity")
    rank_driven_share = float(rank_driven.mean()) if len(rank_exits) else np.nan
    retention_repeat = events["eligible_retention"]["events"]
    retention_repeat = retention_repeat.loc[
        retention_repeat["event_stage"].eq("repeat") & retention_repeat["forward_ret_20"].notna()]
    repeat_after_2017 = retention_repeat.loc[retention_repeat["signal_year"].ge(2018)]
    repeat_since_2021 = retention_repeat.loc[retention_repeat["signal_year"].ge(2021)]

    retained = diagnostics["eligible_retention"]["full"]["summary"]
    repeatability = events["eligible_retention"]["repeat"]["summary"]
    lines = [
        "# A 股核心名单稳定性与重复交易研究", "",
        f"- Generated: `{generated}`",
        "- 第一目标是名单留存与同股重复样本，不是收益寻优；全程历史包含既有开发窗口，不是严格样本外。",
        "- 两组合只有名单维护方式不同，入场、5 槽位、单行业 1 只、成本和三级退出完全相同。",
        "- 20 日同股去重只表示前瞻路径不重叠，不表示事件统计独立。", "",
        "## 结论摘要", "",
        f"- 资格留存把月均替换率从 {diagnostics['rank_reset']['full']['summary']['replacement_mean']:.2%} 降至 "
        f"{retained['replacement_mean']:.2%}，spell 中位数从 1 个月升至 {_number(retained['spell_months_median'], 1)} 个月；"
        f"但第 6 次复核留存率为 {retained['retention_6']:.2%}，仍低于预设的 50%。",
        f"- 原排名池全程 {len(rank_exits)} 次成员退出中，{int(rank_driven.sum())} 次为排名/容量挤出，"
        f"占 {rank_driven_share:.2%}；高更替的主要来源已确认是重选机制，而非全部资格失效。",
        f"- 同股样本门槛仍未达到：排名池/留存池分别只有 "
        f"{events['rank_reset']['repeat']['summary']['codes_with_3_events_cross_2_years']}/"
        f"{repeatability['codes_with_3_events_cross_2_years']} 只股票满足至少 3 次完整事件且跨 2 年，低于 30 只。",
        f"- 留存池再次事件的 pooled 超额中位数为正，但按股票等权中位数为 "
        f"{events['eligible_retention']['repeat']['stages'].set_index('event_stage').loc['repeat', 'code_equal_excess20_median']:+.2%}；"
        f"前后半段 Spearman 仅 {_number(repeatability['excess_spearman'], 3)}，同号率 {_pct(repeatability['same_excess_sign_rate'], False)}。",
        f"- 再次事件剔除 2017 年后超额中位数为 {_pct(repeat_after_2017['excess_ret_20'].median())}，"
        f"2021 年以来为 {_pct(repeat_since_2021['excess_ret_20'].median())}；表面正结果依赖早期阶段，不能解释为稳定股性。",
        f"- 留存池实际再次建仓 {actual['retention_setup_k5']['repeat_positions']} 笔，已清仓胜率 "
        f"{_pct(actual['retention_setup_k5']['repeat_closed_win_rate'], False)}，合计净盈亏 "
        f"{_money(actual['retention_setup_k5']['repeat_net_pnl'])}；全程组合收益 {metrics['retention_setup_k5']['total_return']:+.2%}，"
        f"低于排名池的 {metrics['rank_setup_k5']['total_return']:+.2%}，去掉最大盈利后净盈亏 "
        f"{_money(metrics['retention_setup_k5']['net_without_top1'])}。",
        "", "**本轮只证明取消排名淘汰能显著减少名单替换，尚未证明名单足够稳定、同股信号可重复或收益得到改善。不进入模型训练或实盘。**", "",
        "## 全程名单稳定性", "",
        "| 名单 | 平均只数 | 月均替换 | 条件留存 | 单月 spell | spell 中位月数 | 留存1次 | 留存3次 | 留存6次 | 留存12次 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("rank_reset", "eligible_retention"):
        row = diagnostics[method]["full"]["summary"]
        lines.append(
            f"| {METHOD_LABELS[method]} | {_number(row['selected_mean'], 1)} | {_pct(row['replacement_mean'], False)} | "
            f"{_pct(row['conditional_retention_mean'], False)} | {_pct(row['single_month_spell_share'], False)} | "
            f"{_number(row['spell_months_median'], 1)} | {_pct(row['retention_1'], False)} | "
            f"{_pct(row['retention_3'], False)} | {_pct(row['retention_6'], False)} | {_pct(row['retention_12'], False)} |"
        )
    retained = diagnostics["eligible_retention"]["full"]["summary"]
    stability_pass = retained["spell_months_median"] >= 6 and retained["retention_6"] >= 0.5
    lines += [
        "",
        f"工程观察门槛（spell 中位≥6 个月且第 6 次留存≥50%）：**{'达到' if stability_pass else '未达到'}**。"
        "该门槛只描述是否适合集中跟踪，不代表策略收益有效。", "",
        "### 固定窗口对照", "",
        "| 窗口 | 名单 | 复核次数 | 累计股票 | 月均替换 | 条件留存 | spell 中位月数 | 留存6次 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for period in periods:
        for method in ("rank_reset", "eligible_retention"):
            row = diagnostics[method][period.name]["summary"]
            lines.append(
                f"| {period.label} | {METHOD_LABELS[method]} | {row['rebalances']} | {row['unique_codes']} | "
                f"{_pct(row['replacement_mean'], False)} | {_pct(row['conditional_retention_mean'], False)} | "
                f"{_number(row['spell_months_median'], 1)} | {_pct(row['retention_6'], False)} |"
            )
    lines += [
        "", "![月度替换与条件留存](pool_turnover.png)", "",
        "![固定期限留存曲线](retention_curve.png)", "",
        "![连续留存分布](spell_distribution.png)", "",
        "## 原排名名单为何更替", "",
        "| 退出原因 | 次数 | 涉及股票 |",
        "|---|---:|---:|",
    ]
    for row in events["rank_reset"]["exit_counts"].itertuples():
        lines.append(f"| {row.exit_reason} | {row.exits} | {row.unique_codes} |")
    lines += [
        "", "`rank_or_industry_capacity` 表示仍满足原资格却被排名或行业容量挤出；资格失效可多选，因此原因次数不能直接相加为股票数。", "",
        "![退出原因](exit_reasons.png)", "",
        "## 同股重复事件样本", "",
        "| 名单 | 每股票最少完整20日事件 | 股票数 | 跨至少2年股票数 | 这些股票的事件数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("rank_reset", "eligible_retention"):
        for row in events[method]["repeat"]["sample_ladder"].itertuples():
            lines.append(
                f"| {METHOD_LABELS[method]} | {row.min_complete20_per_code} | {row.codes} | "
                f"{row.codes_cross_2_years} | {row.complete20_events} |"
            )
    lines += ["", "![重复样本阶梯](repeat_sample_ladder.png)", "",
              "| 名单 | 阶段 | 全部事件 | 完整20日 | 涉及股票 | 超额中位 | 按股票等权超额中位 | 延续率 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("rank_reset", "eligible_retention"):
        for row in events[method]["repeat"]["stages"].itertuples():
            lines.append(
                f"| {METHOD_LABELS[method]} | {row.event_stage} | {row.events} | {row.complete20} | "
                f"{row.complete20_codes} | {_pct(row.excess20_median)} | {_pct(row.code_equal_excess20_median)} | "
                f"{_pct(row.continuation20_rate, False)} |"
            )
    lines += ["", "### 同股前后半段", "",
              "| 名单 | 至少4次完整事件的股票 | 前后超额 Spearman | 同号率 | 前半超额中位 | 后半超额中位 | 样本门槛股票数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("rank_reset", "eligible_retention"):
        row = events[method]["repeat"]["summary"]
        lines.append(
            f"| {METHOD_LABELS[method]} | {row['paired_codes']} | {_number(row['excess_spearman'], 3)} | "
            f"{_pct(row['same_excess_sign_rate'], False)} | {_pct(row['early_excess20_median'])} | "
            f"{_pct(row['late_excess20_median'])} | {row['codes_with_3_events_cross_2_years']} |"
        )
    lines += [
        "", "样本门槛要求至少 30 只股票各有 3 个完整 20 日事件且跨至少 2 个自然年。Spearman 与同号率仅是描述性诊断，不是可交易模型。", "",
        "![同股前后半段](repeat_split_half.png)", "",
        "## 实际组合与再次建仓（次要结果）", "",
        "| 组合 | 收益 | MDD | 平均现金 | 实际持仓 | 不同股票 | 多笔交易股票 | 再次建仓 | 跨年交易股票 | 再次清仓胜率 | 再次建仓净盈亏 | 成本 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("rank_setup_k5", "retention_setup_k5"):
        row, repeat = metrics[name], actual[name]
        lines.append(
            f"| {RESULT_LABELS[name]} | {_pct(row['total_return'])} | {_pct(row['max_drawdown'])} | "
            f"{_pct(row['cash_mean'], False)} | {row['positions_total']} | {row['unique_codes']} | "
            f"{repeat['codes_with_multiple_positions']} | {repeat['repeat_positions']} | "
            f"{repeat['codes_with_positions_cross_2_years']} | {_pct(repeat['repeat_closed_win_rate'], False)} | "
            f"{_money(repeat['repeat_net_pnl'])} | {row['total_cost']:,.2f} |"
        )
    bm_daily = bm.loc[results["retention_setup_k5"].daily.index.min():].copy()
    bm_daily["cash"] = bm_daily["n"].eq(0).astype(float)
    bm_metrics = perf(bm_daily)
    lines += [
        "",
        f"同期全 A 等权 BM：收益 **{_pct(bm_metrics['total_return'])}**，MDD **{_pct(bm_metrics['max_drawdown'])}**。"
        "组合收益仅作背景，不用于反向选择名单规则。", "",
        "![组合净值与回撤](portfolio_comparison.png)", "",
        "![实际再次建仓](actual_repeat_positions.png)", "",
        "## 留存池组合全部实际持仓", "",
        "次序是同一股票在全程组合中的实际建仓序号。完整入场指标、每次减仓价格和退出信号见 CSV；MFE/MAE 是价格路径，不是减仓后的组合收益。", "",
        *_position_lines(results["retention_setup_k5"].positions), "",
        "## 最新资格留存观察池", "", *_latest_pool_lines(retention.monthly_members), "",
        "## 明细与复现", "",
        f"- [留存池逐月成员去向]({output.name}/pool_reviews_eligible_retention.csv) · "
        f"[排名池逐月成员去向]({output.name}/pool_reviews_rank_reset.csv) · "
        f"[留存池固定期限留存]({output.name}/pool_retention_eligible_retention_full.csv)",
        f"- [留存池全量事件]({output.name}/events_eligible_retention.csv) · "
        f"[逐股重复统计]({output.name}/repeat_stocks_eligible_retention.csv) · "
        f"[同股前后半段]({output.name}/repeat_split_half_eligible_retention.csv)",
        f"- [留存池全部持仓]({output.name}/positions_retention_setup_k5.csv) · "
        f"[全部进入信号与入场指标]({output.name}/selections_retention_setup_k5.csv) · "
        f"[全部减仓]({output.name}/reductions_retention_setup_k5.csv) · "
        f"[退出信号]({output.name}/exit_signals_retention_setup_k5.csv)",
        "- 当前缓存无历史时点基本面或重大事件表；静态行业、当前 universe/ST、前复权和上市年龄代理偏差仍然存在，更早历史尤其如此。", "",
        "```bash", "cd /home/davidlyu/projects/GinkgoBrain",
        ".venv/bin/python scripts/cn_study_core_persistence.py \\",
        "  --cache data/cache/cn_20261125 --report reports/cn_core_persistence_study.md",
        ".venv/bin/pytest tests/test_cn_a_core_persistence.py -q", "make test", "```", "",
    ]
    text = "\n".join(lines) + "\n"
    for chart in charts:
        text = text.replace(f"]({chart})", f"]({output.name}/{chart})")
    report.write_text(text, encoding="utf-8")
    summary = {
        "study": "cn_core_watchlist_persistence_v1", "generated": generated,
        "validation_status": "full_history_diagnostic_reused_windows_not_strict_out_of_sample",
        "stability_gate": {
            "spell_months_median_min": 6, "retention_6_min": 0.5, "passed": bool(stability_pass),
        },
        "turnover_decomposition": {
            "rank_exits": int(len(rank_exits)), "rank_driven_exits": int(rank_driven.sum()),
            "rank_driven_share": rank_driven_share,
        },
        "pool_diagnostics": {
            method: {period: data["summary"] for period, data in period_data.items()}
            for method, period_data in diagnostics.items()
        },
        "repeat": {method: data["repeat"]["summary"] for method, data in events.items()},
        "repeat_period_diagnostics": {
            "after_2017": {
                "events": int(len(repeat_after_2017)),
                "excess20_median": float(repeat_after_2017["excess_ret_20"].median()),
                "continuation20_rate": float(repeat_after_2017["continuation20"].astype(bool).mean()),
            },
            "since_2021": {
                "events": int(len(repeat_since_2021)),
                "excess20_median": float(repeat_since_2021["excess_ret_20"].median()),
                "continuation20_rate": float(repeat_since_2021["continuation20"].astype(bool).mean()),
            },
        },
        "event_summaries": {method: data["summary"] for method, data in events.items()},
        "portfolios": metrics, "actual_repeat": actual, "bm": bm_metrics, "charts": charts,
    }
    return summary
