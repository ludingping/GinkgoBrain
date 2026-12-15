"""
A 股脉冲突破 v8：首次放量突破、5 日行业相对强度、快速全清和 5 日时间退出。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-脉冲突破-v8-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend_v8.py [--start 2025-11-17] [--cache data/cache/cn]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import INITIAL_CAPITAL, _read_frame, load_panels  # noqa: E402
from strategies.cn_a_uptrend.metrics import perf  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import BacktestResult as V3BacktestResult  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import RuleParams as V3RuleParams  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import run_backtest as run_v3_backtest  # noqa: E402
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features  # noqa: E402
from strategies.cn_a_uptrend_v8.backtest import BacktestResult, RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend_v8.metrics import summarize_result  # noqa: E402
from strategies.cn_a_uptrend_v8.reporting import build_detail_sections, write_report_assets  # noqa: E402

DEFAULT_START = "2025-11-17"


def load_amount(cache: Path, mask: pd.DataFrame) -> pd.DataFrame:
    amount = _read_frame(cache, "amount")
    return amount.loc[mask.index, mask.columns].astype(float).where(lambda frame: frame >= 0)


def forward_return_summary(positions: pd.DataFrame, close: pd.DataFrame) -> dict:
    output = {}
    for horizon in (1, 3, 5):
        values = []
        for row in positions.itertuples():
            entry_i = close.index.get_loc(row.entry_date)
            target_i = entry_i + horizon
            if target_i >= len(close):
                continue
            future_close = close[row.code].iloc[target_i]
            if np.isfinite(future_close) and future_close > 0:
                values.append(future_close / row.entry_open - 1.0)
        series = pd.Series(values, dtype=float)
        output[f"fwd_{horizon}d"] = {
            "count": int(len(series)), "mean": float(series.mean()) if not series.empty else None,
            "median": float(series.median()) if not series.empty else None,
            "positive_share": float(series.gt(0).mean()) if not series.empty else None,
        }
    return output


def run_experiment(cache: Path, start: str, end: str | None = None, params: RuleParams = RuleParams(),
                   refresh_industry: bool = False) -> tuple[
                       BacktestResult, V3BacktestResult, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panels, mask, bm = load_panels(cache, end, need_high_low=False)
    amount = load_amount(cache, mask)
    industry = load_industry(cache, refresh_industry)
    result = run_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, amount, industry_series(industry), params,
        suspension=panels["suspension"], start=start,
    )
    baseline_features = build_v3_features(panels["close"], mask)
    baseline_params = V3RuleParams(
        k=params.k, initial_cash=params.initial_cash, max_per_industry=params.max_per_industry,
    )
    baseline = run_v3_backtest(
        panels["close"], panels["open"], panels["pre_close"], mask, industry_series(industry), baseline_params,
        suspension=panels["suspension"], features=baseline_features, start=start,
    )
    return result, baseline, bm, mask, industry, panels["close"]


def _fmt(value: float | None, fmt: str) -> str:
    return "—" if value is None or pd.isna(value) else format(value, fmt)


def build_report(result: BacktestResult, baseline: V3BacktestResult, bm: pd.DataFrame, mask: pd.DataFrame,
                 industry: pd.DataFrame, close: pd.DataFrame, params: RuleParams,
                 requested_start: str) -> tuple[str, dict]:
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
    reason_counts = result.pulse_exclusions.get(
        "reason", pd.Series(dtype=str)).astype(str).str.split("|").explode().value_counts()
    exit_reason_counts = result.reductions["exit_reason"].value_counts()
    summary = {
        "version": "v8.0", "validation_status": "development_backtest_not_untouched_out_of_sample",
        "start": str(start.date()), "end": str(end.date()), "trading_days": len(result.daily),
        "universe_columns": int(mask.shape[1]), "initial_capital": params.initial_cash,
        "rules": asdict(params), "v8": metrics, "v3": baseline_metrics, "bm": bm_metrics,
        "final_equity": float(actual), "net_profit": float(net_profit),
        "total_cost": float(result.daily["cost_value"].sum()), "open_positions": int(len(open_positions)),
        "closed_net_pnl": float(closed["net_pnl"].sum()), "open_net_pnl": float(open_positions["net_pnl"].sum()),
        "open_unrealized_pnl": float(open_positions["unrealized_pnl"].sum()),
        "top_two_industry_pnl": top_two_industry_pnl,
        "top_two_industry_pnl_share": top_two_industry_pnl / net_profit if abs(net_profit) > 1e-12 else None,
        "reduction_events": int(len(result.reductions)), "entry_signals": int(len(result.selections)),
        "filled_entries": int(len(filled)), "gap_up_skips": int(result.selections["note"].eq("gap_up").sum()),
        "exit_signals": int(len(result.exit_signals)),
        "pending_exit_signals": int(result.exit_signals["status"].ne("filled").sum()),
        "pulse_exclusions": int(len(result.pulse_exclusions)),
        "pulse_reason_counts": {str(key): int(value) for key, value in reason_counts.items()},
        "exit_reason_counts": {str(key): int(value) for key, value in exit_reason_counts.items()},
        "entry_r5_median": float(filled["r5"].median()) if not filled.empty else None,
        "entry_excess5_median": float(filled["excess5"].median()) if not filled.empty else None,
        "entry_amount_ratio_median": float(filled["amount_ratio"].median()) if not filled.empty else None,
        "entry_gap_mean": float(filled["entry_gap"].mean()) if not filled.empty else None,
        "forward_returns": forward_return_summary(result.positions, close),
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
        "# A 股脉冲突破 v8：短动量与快进快出", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 窗口：{start.date()} → {end.date()}，{len(result.daily)} 个交易日；请求起点 {requested_start}",
        "- **性质：新规则开发对照回测，不是未触碰的样本外验证；固定参数未做收益搜索。**",
        f"- 入场：首次突破此前 {params.breakout_window} 日最高收盘，过去 {params.first_breakout_lookback} 日无重复突破；"
        f"{params.momentum_window} 日收益 > 0，相对行业成分等权收益超额 ≥ {params.min_excess5:.0%}；"
        f"成交额 / 此前 {params.amount_window} 日均成交额 ≥ {params.min_amount_ratio:.2f}；收盘 > SMA{params.entry_sma_window}",
        f"- 排序与成交：按 5 日超额收益降序；T+1 开盘相对信号收盘高开 > {params.max_entry_gap:.0%} 放弃；"
        "涨停不买，未成交订单不追单",
        f"- 退出：EMA{params.ema_fast} 下穿 EMA{params.ema_slow}、收盘跌破此前 {params.structure_window} 日最低收盘，"
        f"或第 {params.max_holding_days} 个持仓交易日时间退出；任一触发即全清，T+1 开盘执行",
        f"- 组合：{params.k} 槽位、同一级行业最多 {params.max_per_industry} 只；不使用 SMA120、120 日动量、R²、波动率、"
        "MACD、固定止损或原三级减仓",
        "- 放量使用成交额代理，不等同于成交量；行业基准是现有静态申万一级分类成分股 5 日收益等权均值，不是官方行业指数",
        f"- 行业数据：快照 {', '.join(snapshots)}，覆盖当前股票池 {covered}/{mask.shape[1]}；静态快照存在历史归属误差",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；跌停/停牌不卖并持续重试",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差，前复权因子可能变化；仅供研究，不是实盘验收", "",
        "## 组合指标", "",
        "| 组合 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in (("v8", metrics), ("v3 同窗口对照", baseline_metrics), ("全 A 等权 BM", bm_metrics)):
        lines.append(
            f"| {name} | {_fmt(values['total_return'], '+.2%')} | {_fmt(values['ann_return'], '+.2%')} | "
            f"{_fmt(values['max_drawdown'], '.2%')} | {_fmt(values['calmar'], '.2f')} | "
            f"{_fmt(values['sharpe'], '.2f')} | {_fmt(values['turnover_yr'], '.2f')} | "
            f"{values['n_mean']:.2f} | {values['cash_mean']:.1%} |"
        )
    lines += [
        "", "## v8 完整持仓与短周期检验", "",
        "| 已清仓 | 全清成交 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 期末未平仓 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['closed_positions']} | {len(result.reductions)} | {_fmt(metrics['win_rate'], '.1%')} | "
        f"{_fmt(metrics['avg_net_ret'], '+.2%')} | {_fmt(metrics['median_net_ret'], '+.2%')} | "
        f"{_fmt(metrics['profit_factor'], '.2f')} | {_fmt(metrics['avg_holding_days'], '.1f')} | "
        f"{summary['open_positions']} |", "",
        f"- 期末权益：**{actual:,.2f}**；净利润：**{net_profit:+,.2f}**；累计交易成本：**{summary['total_cost']:,.2f}**。",
        f"- 进入信号 **{len(result.selections)}** 条、实际成交 **{len(filled)}** 笔、高开放弃 **{summary['gap_up_skips']}** 条；"
        f"脉冲排除 **{summary['pulse_exclusions']}** 条。",
        f"- 实际入场 5 日收益 / 超额 / 成交额倍数中位数：**{_fmt(summary['entry_r5_median'], '.2%')} / "
        f"{_fmt(summary['entry_excess5_median'], '.2%')} / {_fmt(summary['entry_amount_ratio_median'], '.2f')}**。",
        f"- 已清仓净盈亏：**{summary['closed_net_pnl']:+,.2f}**；期末未平仓净盈亏："
        f"**{summary['open_net_pnl']:+,.2f}**（其中浮动盈亏 {summary['open_unrealized_pnl']:+,.2f}）。",
        "", "### 实际买入后的描述性远期收益", "",
        "| 期限 | 样本数 | 平均收益 | 中位收益 | 正收益占比 |", "|---|---:|---:|---:|---:|",
    ]
    for horizon in (1, 3, 5):
        values = summary["forward_returns"][f"fwd_{horizon}d"]
        lines.append(
            f"| 买入后 {horizon} 个交易日收盘 | {values['count']} | {_fmt(values['mean'], '+.2%')} | "
            f"{_fmt(values['median'], '+.2%')} | {_fmt(values['positive_share'], '.1%')} |"
        )
    lines += [
        "", "远期收益以实际买入开盘价为基准，仅描述之后的股票收盘价格，不是可执行策略收益，也不用于生成信号。", "",
        f"## 首个进入信号（{pd.Timestamp(first_signal).date()}）", "",
        "| 排名 | 代码 | 一级行业 | 5日收益 | 行业5日等权 | 超额 | 成交额倍数 | 信号收盘 | 前20日高点 | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    if first.empty:
        lines.append("| — | 无符合条件股票 | — | — | — | — | — | — | — | — |")
    for row in first.itertuples():
        lines.append(
            f"| {row.rank} | {row.code} | {row.industry} | {row.r5:+.2%} | {row.industry_r5:+.2%} | "
            f"{row.excess5:+.2%} | {row.amount_ratio:.2f} | {row.signal_close:.2f} | "
            f"{row.previous_high20:.2f} | {row.status} |"
        )
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh-industry", action="store_true")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v8.md")
    args = parser.parse_args(argv)
    params = RuleParams(initial_cash=INITIAL_CAPITAL)
    result, baseline, bm, mask, industry, close = run_experiment(
        args.cache, args.start, args.end, params, args.refresh_industry)
    report, summary = build_report(result, baseline, bm, mask, industry, close, params, args.start)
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
    print(f"v8: return={summary['v8']['total_return']:+.2%}, MDD={summary['v8']['max_drawdown']:.2%}, "
          f"final_equity={summary['final_equity']:,.2f}, filled_entries={summary['filled_entries']}")
    print(f"v3: return={summary['v3']['total_return']:+.2%}, MDD={summary['v3']['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
