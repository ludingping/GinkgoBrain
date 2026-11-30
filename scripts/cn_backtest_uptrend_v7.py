"""
A 股上升趋势选股 v7：v3 基线、累计涨幅上限、短期位置限制与回调企稳入场。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股-v7-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend_v7.py [--start 2025-11-17] [--cache data/cache/cn]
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
from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams as V3RuleParams  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest  # noqa: E402
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v7.backtest import RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend_v7.features import build_features  # noqa: E402
from strategies.cn_a_uptrend_v7.metrics import summarize_result  # noqa: E402
from strategies.cn_a_uptrend_v7.reporting import build_detail_sections, write_report_assets  # noqa: E402

DEFAULT_START = "2025-11-17"


def run_experiment(cache: Path, start: str, end: str | None = None, params: RuleParams = RuleParams(),
                   refresh_industry: bool = False) -> tuple[
                       BacktestResult, BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panels, mask, bm = load_panels(cache, end, need_high_low=False)
    industry = load_industry(cache, refresh_industry)
    features = build_features(
        panels["close"], mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
        momentum_n=params.momentum_n, short_window=params.short_window,
        exit_windows=params.exit_windows, max_bias=params.max_bias, smooth_n=params.smooth_n,
        max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
        max_momentum120=params.max_momentum120, max_sma20_bias=params.max_sma20_bias,
        min_pullback=params.min_pullback, max_pullback=params.max_pullback,
        pullback_window=params.pullback_window, reclaim_window=params.reclaim_window,
        sma20_slope_lookback=params.sma20_slope_lookback,
    )
    result = run_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, industry_series(industry), params,
        suspension=panels["suspension"], features=features, start=start,
    )
    baseline_params = V3RuleParams(
        k=params.k, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
        momentum_n=params.momentum_n, short_window=params.short_window, exit_windows=params.exit_windows,
        max_bias=params.max_bias, initial_cash=params.initial_cash, smooth_n=params.smooth_n,
        max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
        max_per_industry=params.max_per_industry,
    )
    baseline = run_v3_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, industry_series(industry), baseline_params,
        suspension=panels["suspension"], features=features, start=start,
    )
    return result, baseline, bm, mask, industry


def _fmt(value: float, fmt: str) -> str:
    return "—" if pd.isna(value) else format(value, fmt)


def build_report(result: BacktestResult, baseline: BacktestResult, bm: pd.DataFrame, mask: pd.DataFrame,
                 industry: pd.DataFrame, params: RuleParams, requested_start: str) -> tuple[str, dict]:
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
    pullback_exclusions = result.pullback_exclusions if result.pullback_exclusions is not None else pd.DataFrame()
    filled = result.selections.loc[result.selections["status"].eq("filled")]
    reason_counts = pullback_exclusions.get("reason", pd.Series(dtype=str)).str.split("|").explode().value_counts()
    summary = {
        "version": "v7.0", "validation_status": "development_backtest_not_untouched_out_of_sample",
        "start": str(start.date()), "end": str(end.date()), "trading_days": len(result.daily),
        "universe_columns": int(mask.shape[1]), "initial_capital": params.initial_cash,
        "rules": asdict(params), "v7": metrics, "v3": baseline_metrics, "bm": bm_metrics,
        "final_equity": float(actual), "net_profit": float(net_profit),
        "total_cost": float(result.daily["cost_value"].sum()), "open_positions": int(len(open_positions)),
        "closed_net_pnl": float(closed["net_pnl"].sum()),
        "open_net_pnl": float(open_positions["net_pnl"].sum()),
        "open_unrealized_pnl": float(open_positions["unrealized_pnl"].sum()),
        "top_two_industry_pnl": top_two_industry_pnl,
        "top_two_industry_pnl_share": top_two_industry_pnl / net_profit if abs(net_profit) > 1e-12 else None,
        "reduction_events": int(len(result.reductions)), "entry_signals": int(len(result.selections)),
        "exit_signals": int(len(result.exit_signals)),
        "pullback_exclusions": int(len(pullback_exclusions)),
        "pullback_candidates": int(result.selection_stats["pullback_candidates"].sum()),
        "pullback_reason_counts": {str(key): int(value) for key, value in reason_counts.items()},
        "entry_momentum120_median": float(filled["momentum"].median()) if not filled.empty else None,
        "entry_bias20_median": float(filled["bias20"].median()) if not filled.empty else None,
        "entry_drawdown20_median": float(filled["drawdown20"].median()) if not filled.empty else None,
        "overheated_exclusions": int(len(result.overheated_exclusions)),
        "smooth_exclusions": int(len(result.smooth_exclusions)),
        "industry_exclusions": int(len(result.industry_exclusions)),
        "industry_snapshots": snapshots, "industry_coverage": covered,
        "industry_missing": int(mask.shape[1] - covered),
        "industry_max_count": int(result.industry_counts.to_numpy().max()),
        "industry_max_weight": float(result.industry_weights.max().max()),
        "industry_average_largest_weight": float(result.industry_weights.max(axis=1).mean()),
    }
    first_signal = (result.selections["signal_date"].min() if not result.selections.empty
                    else result.selection_stats["signal_date"].min())
    first = result.selections.loc[result.selections["signal_date"].eq(first_signal)].sort_values("rank")
    summary["first_selections"] = first.drop(columns=["status", "note"], errors="ignore").to_dict("records")
    lines = [
        "# A 股上升趋势选股 v7：限制涨幅与回调企稳", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 窗口：{start.date()} → {end.date()}，{len(result.daily)} 个交易日；请求起点 {requested_start}",
        "- **性质：规则开发对照回测，不是未触碰的样本外验证；阈值未做收益搜索，新增规则仍需向前检验。**",
        f"- 基线为 v3：{params.k} 槽位、同一级行业最多 {params.max_per_industry} 只、"
        f"波动率 ≤ {params.max_volatility:.0%}、趋势 R² ≥ {params.min_trend_r2:.2f}、风险调整动量排序和三级均线退出",
        f"- 长期位置：0 < 120 日动量 ≤ {params.max_momentum120:.0%}；原 SMA5/SMA120 ≤ {params.max_bias:.0%} 极端过热过滤保留",
        f"- 短期位置：0 ≤ 收盘/SMA20 - 1 ≤ {params.max_sma20_bias:.0%}；SMA20 相对 "
        f"{params.sma20_slope_lookback} 个交易日前上升",
        f"- 回调企稳：收盘相对近 {params.pullback_window} 日最高收盘回撤 "
        f"{params.min_pullback:.0%}–{params.max_pullback:.0%}；前收盘 ≤ 前 SMA{params.reclaim_window}，"
        f"当日收盘 > 当日 SMA{params.reclaim_window}。仅重新站上当天发信号，T+1 开盘买入",
        "- 不使用 MACD 入场、不设每日建仓上限、不启用固定百分比止损，也不采用 v6 的分段退出",
        f"- 行业数据：快照 {', '.join(snapshots)}，覆盖当前股票池 {covered}/{mask.shape[1]}；"
        "未分类股票不建仓；静态快照存在历史归属误差",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；涨停不买、跌停/停牌不卖",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差，前复权因子可能变化；仅供研究，不是实盘验收", "",
        "## 组合指标", "",
        "| 组合 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v7", metrics), ("v3 同窗口对照", baseline_metrics), ("全 A 等权 BM", bm_metrics)):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} | "
            f"{values['n_mean']:.2f} | {values['cash_mean']:.1%} |"
        )
    lines += [
        "", "## v7 完整持仓与新增规则", "",
        "| 已清仓持仓 | 减仓事件 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 期末未平仓 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['closed_positions']} | {len(result.reductions)} | {_fmt(metrics['win_rate'], '.1%')} | "
        f"{_fmt(metrics['avg_net_ret'], '+.2%')} | {_fmt(metrics['median_net_ret'], '+.2%')} | "
        f"{_fmt(metrics['profit_factor'], '.2f')} | {_fmt(metrics['avg_holding_days'], '.1f')} | "
        f"{summary['open_positions']} |", "",
        f"- 期末权益：**{actual:,.2f}**；净利润：**{net_profit:+,.2f}**；累计交易成本：**{summary['total_cost']:,.2f}**。",
        f"- 回调企稳候选 **{summary['pullback_candidates']}** 条；位置/企稳排除 **{summary['pullback_exclusions']}** 条；"
        f"实际生成进入信号 **{summary['entry_signals']}** 条，成交 **{len(filled)}** 笔。",
        f"- 实际买入信号的 120 日动量、SMA20 乖离、20 日回撤中位数分别为 "
        f"{_fmt(summary['entry_momentum120_median'], '.2%')}、{_fmt(summary['entry_bias20_median'], '.2%')}、"
        f"{_fmt(summary['entry_drawdown20_median'], '.2%')}。",
        f"- 已清仓净盈亏：**{summary['closed_net_pnl']:+,.2f}**；期末未平仓净盈亏："
        f"**{summary['open_net_pnl']:+,.2f}**（其中浮动盈亏 {summary['open_unrealized_pnl']:+,.2f}）。",
        f"- 盈利贡献最高的两个行业合计：**{summary['top_two_industry_pnl']:+,.2f}**；"
        f"占组合净利润 {_fmt(summary['top_two_industry_pnl_share'], '.2%')}。",
        f"- 平稳性排除 {len(result.smooth_exclusions)} 条；行业名额/缺失排除 {len(result.industry_exclusions)} 条；"
        f"过热排除 {len(result.overheated_exclusions)} 条。",
        f"- 实际单行业持仓峰值 **{summary['industry_max_count']}** 只；单行业市值权重峰值 "
        f"**{summary['industry_max_weight']:.2%}**，每日最大行业权重均值 **{summary['industry_average_largest_weight']:.2%}**。",
        "- 本版同时加入长期位置、短期位置和企稳信号，只能评价这一组合的整体效果，不能把差异归因于某一个条件。", "",
        f"## 首个进入信号（{pd.Timestamp(first_signal).date()}）", "",
        "| 排名 | 代码 | 一级行业 | 风险调整动量 | 120 日动量 | SMA20 乖离 | 20 日回撤 | SMA20 五日变化 | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    if first.empty:
        lines.append("| — | 无符合条件股票 | — | — | — | — | — | — | — |")
    for row in first.itertuples():
        lines.append(
            f"| {row.rank} | {row.code} | {row.industry} | {row.score:.4f} | {row.momentum:+.2%} | "
            f"{row.bias20:+.2%} | {row.drawdown20:+.2%} | {row.sma20_slope5:+.2%} | {row.status} |"
        )
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh-industry", action="store_true")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v7.md")
    args = parser.parse_args(argv)
    params = RuleParams(initial_cash=INITIAL_CAPITAL)
    result, baseline, bm, mask, industry = run_experiment(
        args.cache, args.start, args.end, params, args.refresh_industry)
    report, summary = build_report(result, baseline, bm, mask, industry, params, args.start)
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
    print(f"v7: return={summary['v7']['total_return']:+.2%}, MDD={summary['v7']['max_drawdown']:.2%}, "
          f"final_equity={summary['final_equity']:,.2f}, entry_signals={summary['entry_signals']}")
    print(f"v3: return={summary['v3']['total_return']:+.2%}, MDD={summary['v3']['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
