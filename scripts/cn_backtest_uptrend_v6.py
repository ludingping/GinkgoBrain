"""
A 股上升趋势选股 v6：v5 入场，前20日 SMA10/50 减半，之后 SMA5/20 清仓。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股-v6-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend_v6.py [--start 2025-11-17] [--cache data/cache/cn]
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
from strategies.cn_a_uptrend_v3.backtest import BacktestResult  # noqa: E402
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v5.backtest import RuleParams as V5RuleParams  # noqa: E402
from strategies.cn_a_uptrend_v5.backtest import run_backtest as run_v5_backtest  # noqa: E402
from strategies.cn_a_uptrend_v6.backtest import RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend_v6.features import build_features  # noqa: E402
from strategies.cn_a_uptrend_v6.metrics import summarize_result  # noqa: E402
from strategies.cn_a_uptrend_v6.reporting import build_detail_sections, write_report_assets  # noqa: E402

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
        macd_fast=params.macd_fast, macd_slow=params.macd_slow, macd_signal=params.macd_signal,
        early_short_window=params.early_short_window, early_long_window=params.early_long_window,
    )
    result = run_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, industry_series(industry), params,
        suspension=panels["suspension"], features=features, start=start,
    )
    baseline_params = V5RuleParams(
        k=params.k, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
        momentum_n=params.momentum_n, short_window=params.short_window, exit_windows=params.exit_windows,
        max_bias=params.max_bias, initial_cash=params.initial_cash, smooth_n=params.smooth_n,
        max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
        max_per_industry=params.max_per_industry, max_daily_entries=params.max_daily_entries,
        macd_fast=params.macd_fast, macd_slow=params.macd_slow, macd_signal=params.macd_signal,
        require_macd_bull_start=params.require_macd_bull_start,
    )
    baseline = run_v5_backtest(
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
    filled = result.selections.loc[result.selections["status"].eq("filled")]
    entries_per_day = filled.groupby("entry_date").size()
    full = result.daily.loc[result.daily["n"].ge(params.k)]
    first_full_date = full.index[0] if not full.empty else None
    macd_exclusions = result.macd_exclusions if result.macd_exclusions is not None else pd.DataFrame()
    early_signals = result.exit_signals.loc[result.exit_signals["stage"].eq(1)]
    late_signals = result.exit_signals.loc[result.exit_signals["stage"].eq(2)]
    summary = {
        "version": "v6.0", "validation_status": "development_backtest_not_untouched_out_of_sample",
        "start": str(start.date()), "end": str(end.date()), "trading_days": len(result.daily),
        "universe_columns": int(mask.shape[1]), "initial_capital": params.initial_cash,
        "rules": asdict(params), "v6": metrics, "v5": baseline_metrics, "bm": bm_metrics,
        "final_equity": float(actual), "net_profit": float(net_profit),
        "total_cost": float(result.daily["cost_value"].sum()), "open_positions": int(len(open_positions)),
        "closed_net_pnl": float(closed["net_pnl"].sum()),
        "open_net_pnl": float(open_positions["net_pnl"].sum()),
        "open_unrealized_pnl": float(open_positions["unrealized_pnl"].sum()),
        "top_two_industry_pnl": top_two_industry_pnl,
        "top_two_industry_pnl_share": top_two_industry_pnl / net_profit if abs(net_profit) > 1e-12 else None,
        "reduction_events": int(len(result.reductions)), "entry_signals": int(len(result.selections)),
        "exit_signals": int(len(result.exit_signals)), "early_half_signals": int(len(early_signals)),
        "late_full_signals": int(len(late_signals)),
        "late_state_signals": int(late_signals["signal_type"].eq("sma_state").sum()),
        "late_cross_signals": int(late_signals["signal_type"].eq("sma_cross").sum()),
        "macd_exclusions": int(len(macd_exclusions)),
        "macd_start_candidates": int(result.selection_stats["macd_start_candidates"].sum()),
        "max_entries_per_day": int(entries_per_day.max()) if not entries_per_day.empty else 0,
        "first_full_position_date": str(first_full_date.date()) if first_full_date is not None else None,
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
        "# A 股上升趋势选股 v6：前 20 日减半与后期清仓", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 窗口：{start.date()} → {end.date()}，{len(result.daily)} 个交易日；请求起点 {requested_start}",
        "- **性质：规则开发对照回测，不是未触碰的样本外验证；新增退出规则仍需独立历史与向前数据检验。**",
        f"- 入场完全沿用 v5：{params.k} 槽位、同一级行业最多 {params.max_per_industry} 只、"
        f"波动率 ≤ {params.max_volatility:.0%}、趋势 R² ≥ {params.min_trend_r2:.2f}、"
        "风险调整动量排序、MACD 牛市参考起点、每日最多 2 只",
        f"- 前 {params.early_holding_days} 个持仓交易日（含买入日）：SMA{params.early_short_window} 下穿 "
        f"SMA{params.early_long_window}，下一交易日开盘卖出初始仓位 1/2；只触发一次",
        f"- 第 {params.early_holding_days + 1} 个持仓交易日起：若 SMA{params.short_window} 已低于 "
        f"SMA{params.late_window}，立即产生清仓信号；否则等待下穿后清仓。实际卖出全部剩余仓位",
        "- 不使用固定百分比止损；早期用较慢均线容忍波动。跌停/停牌时持续重试，早期未成交可与后期清仓合并",
        f"- 行业数据：快照 {', '.join(snapshots)}，覆盖当前股票池 {covered}/{mask.shape[1]}；"
        "未分类股票不建仓；静态快照存在历史归属误差",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；涨停不买、跌停/停牌不卖",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差，前复权因子可能变化；仅供研究，不是实盘验收", "",
        "## 组合指标", "",
        "| 组合 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v6", metrics), ("v5 同窗口对照", baseline_metrics), ("全 A 等权 BM", bm_metrics)):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} | "
            f"{values['n_mean']:.2f} | {values['cash_mean']:.1%} |"
        )
    lines += [
        "", "## v6 完整持仓与分段退出", "",
        "| 已清仓持仓 | 减仓事件 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 期末未平仓 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['closed_positions']} | {len(result.reductions)} | {_fmt(metrics['win_rate'], '.1%')} | "
        f"{_fmt(metrics['avg_net_ret'], '+.2%')} | {_fmt(metrics['median_net_ret'], '+.2%')} | "
        f"{_fmt(metrics['profit_factor'], '.2f')} | {_fmt(metrics['avg_holding_days'], '.1f')} | "
        f"{summary['open_positions']} |", "",
        f"- 期末权益：**{actual:,.2f}**；净利润：**{net_profit:+,.2f}**；累计交易成本：**{summary['total_cost']:,.2f}**。",
        f"- 早期减半信号 **{summary['early_half_signals']}** 条；后期清仓信号 **{summary['late_full_signals']}** 条，"
        f"其中切换日已低于均线 **{summary['late_state_signals']}** 条、之后新下穿 **{summary['late_cross_signals']}** 条。",
        f"- MACD 起点候选 **{summary['macd_start_candidates']}** 条；实际进入信号 **{summary['entry_signals']}** 条；"
        f"单日实际建仓峰值 **{summary['max_entries_per_day']}** 只。",
        f"- 已清仓净盈亏：**{summary['closed_net_pnl']:+,.2f}**；期末未平仓净盈亏："
        f"**{summary['open_net_pnl']:+,.2f}**（其中浮动盈亏 {summary['open_unrealized_pnl']:+,.2f}）。",
        f"- 盈利贡献最高的两个行业合计：**{summary['top_two_industry_pnl']:+,.2f}**；"
        f"占组合净利润 {_fmt(summary['top_two_industry_pnl_share'], '.2%')}。",
        f"- 平稳性排除 {len(result.smooth_exclusions)} 条；行业名额/缺失排除 {len(result.industry_exclusions)} 条；"
        f"过热排除 {len(result.overheated_exclusions)} 条。",
        f"- 实际单行业持仓峰值 **{summary['industry_max_count']}** 只；单行业市值权重峰值 "
        f"**{summary['industry_max_weight']:.2%}**。",
        "- `stage=1` 是早期减半，`stage=2` 是后期全清；没有 v3/v5 的第三级退出，也没有固定止损。", "",
        f"## 首个进入信号（{pd.Timestamp(first_signal).date()}）", "",
        "| 排名 | 代码 | 一级行业 | 风险调整动量 | 120 日动量 | 年化波动率 | 趋势 R² | DIF | DEA | SMA5/120 乖离 | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    if first.empty:
        lines.append("| — | 无符合条件股票 | — | — | — | — | — | — | — | — | — |")
    for row in first.itertuples():
        lines.append(
            f"| {row.rank} | {row.code} | {row.industry} | {row.score:.4f} | {row.momentum:+.2%} | "
            f"{row.volatility:.2%} | {row.trend_r2:.4f} | {row.dif:.4f} | {row.dea:.4f} | "
            f"{row.bias:+.2%} | {row.status} |"
        )
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh-industry", action="store_true")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v6.md")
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
    print(f"v6: return={summary['v6']['total_return']:+.2%}, MDD={summary['v6']['max_drawdown']:.2%}, "
          f"final_equity={summary['final_equity']:,.2f}, entry_signals={summary['entry_signals']}")
    print(f"v5: return={summary['v5']['total_return']:+.2%}, MDD={summary['v5']['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
