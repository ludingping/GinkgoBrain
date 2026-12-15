"""
A 股上升趋势选股 v3：同一级行业最多 2 只，平稳趋势过滤与风险调整动量排序。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股-v3-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend_v3.py [--start 2025-11-17] [--cache data/cache/cn]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import INITIAL_CAPITAL, load_panels  # noqa: E402
from strategies.cn_a_uptrend.metrics import perf  # noqa: E402
from strategies.cn_a_uptrend_v2.backtest import BacktestResult as V2BacktestResult  # noqa: E402
from strategies.cn_a_uptrend_v2.backtest import run_backtest as run_v2_backtest  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v3.features import build_features  # noqa: E402
from strategies.cn_a_uptrend_v3.metrics import summarize_result  # noqa: E402
from strategies.cn_a_uptrend_v3.reporting import build_detail_sections, write_report_assets  # noqa: E402

DEFAULT_START = "2025-11-17"


def run_experiment(cache: Path, start: str, end: str | None = None, params: RuleParams = RuleParams(),
                   refresh_industry: bool = False) -> tuple[
                       BacktestResult, V2BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panels, mask, bm = load_panels(cache, end, need_high_low=False)
    industry = load_industry(cache, refresh_industry)
    features = build_features(
        panels["close"], mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
        momentum_n=params.momentum_n, short_window=params.short_window,
        exit_windows=params.exit_windows, max_bias=params.max_bias, smooth_n=params.smooth_n,
        max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
    )
    result = run_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, industry_series(industry), params,
        suspension=panels["suspension"], features=features, start=start,
    )
    baseline = run_v2_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, params,
        suspension=panels["suspension"], features=features.base, start=start,
    )
    return result, baseline, bm, mask, industry


def _fmt(value: float, fmt: str) -> str:
    return "—" if pd.isna(value) else format(value, fmt)


def _forward_section(result: BacktestResult, baseline: V2BacktestResult, bm_daily: pd.DataFrame,
                     forward_from: str) -> tuple[list[str], dict]:
    start_i = int(result.daily.index.searchsorted(pd.Timestamp(forward_from)))
    if start_i <= 0 or start_i >= len(result.daily):
        raise ValueError("向前区间起点必须在回测内部，并保留前一交易日作为基准")
    boundary = result.daily.index[start_i - 1]
    start = result.daily.index[start_i]
    positions = result.positions.copy()
    positions["signal_date"] = pd.to_datetime(positions["signal_date"])
    positions["entry_date"] = pd.to_datetime(positions["entry_date"])
    positions["exit_date"] = pd.to_datetime(positions["exit_date"])
    carried = positions["entry_date"].le(boundary) & (
        positions["exit_date"].isna() | positions["exit_date"].gt(boundary))
    summary = {
        "start": str(start.date()), "boundary_date": str(boundary.date()), "trading_days": len(result.daily) - start_i,
        "start_equity": float(result.daily["equity"].iloc[start_i - 1]),
        "end_equity": float(result.daily["equity"].iloc[-1]),
        "v3": perf(result.daily, start=str(start)), "v2": perf(baseline.daily, start=str(start)),
        "bm": perf(bm_daily, start=str(start)),
        "carried_positions": int(carried.sum()),
        "new_entries": int(positions["signal_date"].ge(start).sum()),
        "closed_positions": int(positions["exit_date"].ge(start).sum()),
        "reduction_events": int(pd.to_datetime(result.reductions["exit_date"]).ge(start).sum()),
        "cost": float(result.daily["cost_value"].iloc[start_i:].sum()),
        "validation_status": "subsequent_data_research_with_known_biases",
    }
    lines = [
        f"## 新增向前区间（{start.date()} → {result.daily.index[-1].date()}）", "",
        "- 原组合持仓自然延续到新区间；以下是后续数据研究，仍受当前 ST 名称、静态行业和上市年龄代理等偏差影响。", "",
        "| 组合 | 区间收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v3", summary["v3"]), ("v2 同窗口对照", summary["v2"]), ("全 A 等权 BM", summary["bm"])):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} |"
        )
    lines += [
        "",
        f"- 基准日 {boundary.date()} 权益 **{summary['start_equity']:,.2f}**；期末权益 **{summary['end_equity']:,.2f}**；"
        f"区间净变动 **{summary['end_equity'] - summary['start_equity']:+,.2f}**。",
        f"- 基准日带入持仓 **{summary['carried_positions']}** 只；后续新建仓 **{summary['new_entries']}** 只、"
        f"完整清仓 **{summary['closed_positions']}** 只、减仓 **{summary['reduction_events']}** 次；"
        f"后续成本 **{summary['cost']:,.2f}**。",
    ]
    return lines, summary


def build_report(result: BacktestResult, baseline: V2BacktestResult, bm: pd.DataFrame, mask: pd.DataFrame,
                 industry: pd.DataFrame, params: RuleParams, requested_start: str,
                 forward_from: str | None = None) -> tuple[str, dict]:
    start, end = result.daily.index[0], result.daily.index[-1]
    metrics = summarize_result(result.daily, result.positions)
    baseline_metrics = summarize_result(baseline.daily, baseline.positions)
    bm_daily = bm.loc[start:end].copy()
    bm_daily["cash"] = bm_daily["n"].eq(0).astype(float)
    bm_metrics = perf(bm_daily)
    actual = result.daily["equity"].iloc[-1]
    net_profit = actual - params.initial_cash
    closed = result.positions.loc[result.positions["status"].eq("closed")]
    open_positions = result.positions.loc[result.positions["status"].eq("open")]
    industry_pnl = result.positions.groupby("industry")["net_pnl"].sum().sort_values(ascending=False)
    top_two_industry_pnl = float(industry_pnl.iloc[:2].sum())
    covered = int(mask.columns.astype(str).isin(industry["code"]).sum())
    snapshots = sorted(str(pd.Timestamp(value).date()) for value in industry["snapshot_date"].unique())
    summary = {
        "version": "v3.0", "validation_status": "development_backtest_not_untouched_out_of_sample",
        "start": str(start.date()), "end": str(end.date()), "trading_days": len(result.daily),
        "universe_columns": int(mask.shape[1]), "initial_capital": params.initial_cash,
        "rules": asdict(params), "v3": metrics, "v2": baseline_metrics, "bm": bm_metrics,
        "final_equity": float(actual), "net_profit": float(net_profit),
        "total_cost": float(result.daily["cost_value"].sum()),
        "open_positions": int(len(open_positions)),
        "closed_net_pnl": float(closed["net_pnl"].sum()),
        "open_net_pnl": float(open_positions["net_pnl"].sum()),
        "open_unrealized_pnl": float(open_positions["unrealized_pnl"].sum()),
        "top_two_industry_pnl": top_two_industry_pnl,
        "top_two_industry_pnl_share": top_two_industry_pnl / net_profit if abs(net_profit) > 1e-12 else None,
        "reduction_events": int(len(result.reductions)), "entry_signals": int(len(result.selections)),
        "exit_signals": int(len(result.exit_signals)),
        "overheated_exclusions": int(len(result.overheated_exclusions)),
        "smooth_exclusions": int(len(result.smooth_exclusions)),
        "industry_exclusions": int(len(result.industry_exclusions)),
        "industry_snapshots": snapshots, "industry_coverage": covered,
        "industry_missing": int(mask.shape[1] - covered),
        "industry_max_count": int(result.industry_counts.to_numpy().max()),
        "industry_max_weight": float(result.industry_weights.max().max()),
        "industry_average_largest_weight": float(result.industry_weights.max(axis=1).mean()),
    }
    first_signal = result.selection_stats["signal_date"].min()
    first = result.selections.loc[result.selections["signal_date"].eq(first_signal)].sort_values("rank")
    summary["first_selections"] = first.drop(columns=["status", "note"], errors="ignore").to_dict("records")
    lines = [
        "# A 股上升趋势选股 v3：行业分散与平稳趋势", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 窗口：{start.date()} → {end.date()}，{len(result.daily)} 个交易日；请求起点 {requested_start}",
        "- **性质：开发期对照回测，不是未触碰的样本外验证；两个新增规则的收益效果仍需向前数据验证。**",
        f"- 保留 v2：{params.k} 槽位、SMA120 上升趋势、SMA5/SMA120 乖离不超过 {params.max_bias:.0%}、"
        "SMA5 下穿 SMA20/60/120 三级退出、每日补仓与 T+1 开盘成交",
        f"- 新增平稳过滤：{params.smooth_n} 日日收益年化波动率 ≤ {params.max_volatility:.0%}，"
        f"对数价格线性趋势 R² ≥ {params.min_trend_r2:.2f}；按 120 日动量/波动率降序",
        f"- 新增行业限制：同一申万一级行业最多 {params.max_per_industry} 只；预计清仓可预留名额，实际成交前再次校验",
        f"- 行业数据：快照 {', '.join(snapshots)}，覆盖当前股票池 {covered}/{mask.shape[1]}；"
        "未分类股票不建仓；用户已接受静态快照的历史归属误差",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；涨停不买、跌停/停牌不卖",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差，前复权因子可能变化；仅供研究，不是实盘验收", "",
        "## 组合指标", "",
        "| 组合 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v3", metrics), ("v2 同窗口对照", baseline_metrics), ("全 A 等权 BM", bm_metrics)):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} | "
            f"{values['n_mean']:.2f} | {values['cash_mean']:.1%} |"
        )
    if forward_from is not None:
        forward_lines, summary["forward"] = _forward_section(result, baseline, bm_daily, forward_from)
        lines += ["", *forward_lines]
    lines += [
        "", "## v3 完整持仓与新增约束", "",
        "| 已清仓持仓 | 减仓事件 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 期末未平仓 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['closed_positions']} | {len(result.reductions)} | {_fmt(metrics['win_rate'], '.1%')} | "
        f"{_fmt(metrics['avg_net_ret'], '+.2%')} | {_fmt(metrics['median_net_ret'], '+.2%')} | "
        f"{_fmt(metrics['profit_factor'], '.2f')} | {_fmt(metrics['avg_holding_days'], '.1f')} | "
        f"{summary['open_positions']} |", "",
        f"- 期末权益：**{actual:,.2f}**；净利润：**{actual - params.initial_cash:+,.2f}**；"
        f"累计交易成本：**{summary['total_cost']:,.2f}**。",
        f"- 已清仓净盈亏：**{summary['closed_net_pnl']:+,.2f}**；期末未平仓净盈亏："
        f"**{summary['open_net_pnl']:+,.2f}**（其中浮动盈亏 {summary['open_unrealized_pnl']:+,.2f}）；浮盈不等于已锁定收益。",
        f"- 盈利贡献最高的两个行业合计：**{summary['top_two_industry_pnl']:+,.2f}**；"
        f"占组合净利润 {_fmt(summary['top_two_industry_pnl_share'], '.2%')}，行业数量分散不代表盈利来源分散。",
        f"- 进入信号 {len(result.selections)} 条；平稳性排除 {len(result.smooth_exclusions)} 条；"
        f"行业名额/缺失排除 {len(result.industry_exclusions)} 条；过热排除 {len(result.overheated_exclusions)} 条。",
        f"- 实际单行业持仓峰值 **{summary['industry_max_count']}** 只；单行业市值权重峰值 "
        f"**{summary['industry_max_weight']:.2%}**，每日最大行业权重均值 **{summary['industry_average_largest_weight']:.2%}**。",
        "- 单行业 2 只是数量约束，不是 20% 市值约束；价格漂移和分级减仓会改变市值占比。", "",
        f"## 首个进入信号（{pd.Timestamp(first_signal).date()}）", "",
        "| 排名 | 代码 | 一级行业 | 风险调整动量 | 120 日动量 | 年化波动率 | 趋势 R² | SMA5/120 乖离 | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    if first.empty:
        lines.append("| — | 无符合条件股票 | — | — | — | — | — | — | — |")
    for row in first.itertuples():
        lines.append(
            f"| {row.rank} | {row.code} | {row.industry} | {row.score:.4f} | {row.momentum:+.2%} | "
            f"{row.volatility:.2%} | {row.trend_r2:.4f} | {row.bias:+.2%} | {row.status} |"
        )
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--forward-from", default=None, help="单独汇总该日期起的后续区间，需位于回测内部")
    parser.add_argument("--refresh-industry", action="store_true")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v3.md")
    args = parser.parse_args(argv)
    params = RuleParams(initial_cash=INITIAL_CAPITAL)
    result, baseline, bm, mask, industry = run_experiment(
        args.cache, args.start, args.end, params, args.refresh_industry)
    report, summary = build_report(
        result, baseline, bm, mask, industry, params, args.start, forward_from=args.forward_from)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = args.report.with_suffix("")
    assets = write_report_assets(result, bm, asset_dir, params.initial_cash, baseline=baseline)
    report += build_detail_sections(result, assets, params.initial_cash)
    summary["artifacts"] = {"directory": asset_dir.name, "charts": assets["charts"]}
    args.report.write_text(report, encoding="utf-8")
    args.report.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.report} and {args.report.with_suffix('.json')}")
    print(f"detailed CSV and charts: {asset_dir}")
    print(f"v3: return={summary['v3']['total_return']:+.2%}, MDD={summary['v3']['max_drawdown']:.2%}, "
          f"final_equity={summary['final_equity']:,.2f}, closed_positions={summary['v3']['closed_positions']}")
    print(f"v2: return={summary['v2']['total_return']:+.2%}, MDD={summary['v2']['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
