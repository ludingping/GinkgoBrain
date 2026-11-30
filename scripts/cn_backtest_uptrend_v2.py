"""
A 股上升趋势选股 v2：10 槽位、SMA5/120 过热过滤、SMA5 下穿 SMA20/60/120 三级退出。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股-v2-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend_v2.py [--start 2025-11-17] [--cache data/cache/cn]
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
from strategies.cn_a_uptrend_v2.backtest import BacktestResult, RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend_v2.features import build_features  # noqa: E402
from strategies.cn_a_uptrend_v2.metrics import summarize_result  # noqa: E402
from strategies.cn_a_uptrend_v2.reporting import build_detail_sections, write_report_assets  # noqa: E402

DEFAULT_START = "2025-11-17"


def run_experiment(cache: Path, start: str, end: str | None = None,
                   params: RuleParams = RuleParams()) -> tuple[BacktestResult, pd.DataFrame, pd.DataFrame]:
    panels, mask, bm = load_panels(cache, end, need_high_low=False)
    features = build_features(
        panels["close"], mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
        momentum_n=params.momentum_n, short_window=params.short_window,
        exit_windows=params.exit_windows, max_bias=params.max_bias,
    )
    result = run_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, params,
        suspension=panels["suspension"], features=features, start=start,
    )
    return result, bm, mask


def _fmt(value: float, fmt: str) -> str:
    return "—" if pd.isna(value) else format(value, fmt)


def build_report(result: BacktestResult, bm: pd.DataFrame, mask: pd.DataFrame,
                 params: RuleParams, requested_start: str) -> tuple[str, dict]:
    start, end = result.daily.index[0], result.daily.index[-1]
    metrics = summarize_result(result.daily, result.positions)
    bm_daily = bm.loc[start:end].copy()
    bm_daily["cash"] = bm_daily["n"].eq(0).astype(float)
    bm_metrics = perf(bm_daily)
    actual = result.daily["equity"].iloc[-1]
    summary = {
        "version": "v2.0", "validation_status": "development_backtest_not_untouched_out_of_sample",
        "start": str(start.date()), "end": str(end.date()), "trading_days": len(result.daily),
        "universe_columns": int(mask.shape[1]), "initial_capital": params.initial_cash,
        "rules": asdict(params), "v2": metrics, "bm": bm_metrics,
        "final_equity": float(actual), "net_profit": float(actual - params.initial_cash),
        "total_cost": float(result.daily["cost_value"].sum()),
        "open_positions": int(result.positions["status"].eq("open").sum()),
        "reduction_events": int(len(result.reductions)),
        "entry_signals": int(len(result.selections)),
        "exit_signals": int(len(result.exit_signals)),
        "overheated_exclusions": int(len(result.overheated_exclusions)),
    }
    first_signal = result.selection_stats["signal_date"].min()
    first = result.selections.loc[result.selections["signal_date"].eq(first_signal)].sort_values("rank")
    summary["first_selections"] = first.drop(columns=["status", "note"], errors="ignore").to_dict("records")
    lines = [
        "# A 股上升趋势选股 v2：过热过滤与三级均线退出", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 窗口：{start.date()} → {end.date()}，{len(result.daily)} 个交易日；请求起点 {requested_start}",
        "- **性质：开发期回测，不是未触碰的样本外验证；不根据本窗口调参或声称策略已经有效。**",
        f"- 规则：{params.k} 槽位，每日补仓；SMA120 上升趋势 + 120 日动量排序；"
        f"SMA5/SMA120 正向乖离 > {params.max_bias:.0%} 时不建仓",
        f"- 退出：SMA{params.short_window} 下穿 SMA{params.exit_windows[0]}/SMA{params.exit_windows[1]}/"
        f"SMA{params.exit_windows[2]}，分别卖初始仓位 1/3、再 1/3、全部剩余；T+1 开盘成交",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；涨停不买、跌停/停牌不卖",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差，前复权因子可能变化；仅供研究，不是实盘验收", "",
        "## 组合指标", "",
        "| 组合 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v2", metrics), ("全 A 等权 BM", bm_metrics)):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} | "
            f"{values['n_mean']:.2f} | {values['cash_mean']:.1%} |"
        )
    lines += ["", "## 完整持仓指标", "",
              "| 已清仓持仓 | 减仓事件 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 期末未平仓 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| {metrics['closed_positions']} | {len(result.reductions)} | {_fmt(metrics['win_rate'], '.1%')} | "
              f"{_fmt(metrics['avg_net_ret'], '+.2%')} | {_fmt(metrics['median_net_ret'], '+.2%')} | "
              f"{_fmt(metrics['profit_factor'], '.2f')} | {_fmt(metrics['avg_holding_days'], '.1f')} | "
              f"{summary['open_positions']} |", "",
              f"- 期末权益：**{actual:,.2f}**；净利润：**{actual - params.initial_cash:+,.2f}**；"
              f"累计交易成本：**{summary['total_cost']:,.2f}**。",
              f"- 进入信号：{len(result.selections)} 条；退出信号：{len(result.exit_signals)} 条；"
              f"过热排除：{len(result.overheated_exclusions)} 条。", "",
              f"## 首个进入信号（{pd.Timestamp(first_signal).date()}）", "",
              "| 排名 | 代码 | 120 日动量 | SMA5/120 乖离 | 最终状态 |", "|---:|---|---:|---:|---|"]
    if first.empty:
        lines.append("| — | 无符合条件股票 | — | — | — |")
    for row in first.itertuples():
        lines.append(f"| {row.rank} | {row.code} | {row.momentum:+.2%} | {row.bias:+.2%} | {row.status} |")
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v2.md")
    args = parser.parse_args(argv)
    params = RuleParams(initial_cash=INITIAL_CAPITAL)
    result, bm, mask = run_experiment(args.cache, args.start, args.end, params)
    report, summary = build_report(result, bm, mask, params, args.start)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = args.report.with_suffix("")
    assets = write_report_assets(result, bm, asset_dir, params.initial_cash)
    report += build_detail_sections(result, assets, params.initial_cash)
    summary["artifacts"] = {"directory": asset_dir.name, "charts": assets["charts"]}
    args.report.write_text(report, encoding="utf-8")
    args.report.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.report} and {args.report.with_suffix('.json')}")
    print(f"detailed CSV and charts: {asset_dir}")
    print(f"v2: return={summary['v2']['total_return']:+.2%}, MDD={summary['v2']['max_drawdown']:.2%}, "
          f"final_equity={summary['final_equity']:,.2f}, closed_positions={summary['v2']['closed_positions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
