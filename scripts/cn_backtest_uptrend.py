"""
A 股个股上升趋势选股 + 五组退出机制样本外对照。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股与退出验证-设计.md。
Usage: uv run python scripts/cn_backtest_uptrend.py [--start 2025-11-17] [--cache data/cache/cn]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from strategies.cn_a_trend_base.ew_index import ew_index  # noqa: E402
from strategies.cn_a_uptrend.backtest import EXIT_ARMS, RuleParams, run_backtest  # noqa: E402
from strategies.cn_a_uptrend.features import build_features  # noqa: E402
from strategies.cn_a_uptrend.metrics import exit_acceptance, perf, summarize_result  # noqa: E402
from strategies.cn_a_uptrend.reporting import build_detail_sections, write_report_assets  # noqa: E402

DEFAULT_START = "2025-11-17"
INITIAL_CAPITAL = 1_000_000.0


def _read_frame(cache: Path, name: str) -> pd.DataFrame:
    path = cache / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"缺少缓存 {path}；先运行 scripts/cn_build_ew_index.py")
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _fetch_high_low(cache: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    from utils.db import get_contract_engine

    query = text(
        "SELECT trade_time::date AS d, stock_code AS code, high_price, low_price "
        "FROM cnstock_kline_day WHERE trade_time >= :start AND trade_time < :end_plus "
        "ORDER BY trade_time, stock_code"
    )
    params = {"start": start.date(), "end_plus": (end + pd.Timedelta(days=1)).date()}
    with get_contract_engine().connect() as conn:
        rows = pd.read_sql(query, conn, params=params, parse_dates=["d"])
    if rows.empty:
        raise RuntimeError("cnstock_kline_day 未返回 high/low 数据")
    high = rows.pivot(index="d", columns="code", values="high_price").sort_index()
    low = rows.pivot(index="d", columns="code", values="low_price").sort_index()
    cache.mkdir(parents=True, exist_ok=True)
    high.to_parquet(cache / "high.parquet")
    low.to_parquet(cache / "low.parquet")
    return high, low


def load_panels(cache: Path, end: str | None = None, *,
                need_high_low: bool = True) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    names = ("close", "open", "pre_close", "suspension", "universe")
    frames = {name: _read_frame(cache, name) for name in names}
    mask = frames.pop("universe").loc[:end]
    close = frames["close"].loc[mask.index, mask.columns]
    for name in ("open", "pre_close", "suspension"):
        frames[name] = frames[name].loc[mask.index, mask.columns]
    frames["close"] = close.where(close > 0)
    frames["open"] = frames["open"].where(frames["open"] > 0)

    if need_high_low:
        high_path, low_path = cache / "high.parquet", cache / "low.parquet"
        high = _read_frame(cache, "high") if high_path.exists() else None
        low = _read_frame(cache, "low") if low_path.exists() else None
        if high is not None:
            high = high.loc[:close.index[-1]]
        if low is not None:
            low = low.loc[:close.index[-1]]
        if high is None or low is None or not high.index.equals(close.index) or not low.index.equals(close.index):
            high, low = _fetch_high_low(cache, close.index[0], close.index[-1])
        frames["high"] = high.loc[mask.index, mask.columns].astype(float)
        frames["low"] = low.loc[mask.index, mask.columns].astype(float)

    bm_path = cache / "ew_index.parquet"
    if bm_path.exists():
        bm = pd.read_parquet(bm_path)
        bm.index = pd.to_datetime(bm.index)
        if not bm.index.equals(close.index):
            bm = ew_index(close, mask, "M")
    else:
        bm = ew_index(close, mask, "M")
    return frames, mask, bm


def _fmt(value: float, fmt: str) -> str:
    return "—" if pd.isna(value) else format(value, fmt)


def _metric_row(name: str, metrics: dict, verdict: str = "") -> str:
    return (
        f"| {name} | {_fmt(metrics['total_return'], '+.1%')} | {_fmt(metrics['ann_return'], '+.1%')} | "
        f"{_fmt(metrics['max_drawdown'], '.1%')} | {_fmt(metrics['calmar'], '.2f')} | "
        f"{_fmt(metrics['sharpe'], '.2f')} | {_fmt(metrics['turnover_yr'], '.1f')} | "
        f"{metrics['n_mean']:.1f} | {metrics['cash_mean']:.0%} | {verdict} |"
    )


def run_experiment(cache: Path, start: str, end: str | None = None) -> tuple[dict, dict, pd.DataFrame]:
    panels, mask, bm = load_panels(cache, end)
    features = build_features(
        panels["close"], mask, high=panels["high"], low=panels["low"], pre_close=panels["pre_close"],
        need_atr=True,
    )
    results = {
        arm: run_backtest(
            panels["close"], panels["open"], panels["pre_close"], mask,
            RuleParams(exit_arm=arm, initial_cash=INITIAL_CAPITAL), high=panels["high"], low=panels["low"],
            suspension=panels["suspension"], features=features, start=start,
        )
        for arm in EXIT_ARMS
    }
    return results, {"bm": bm}, mask


def build_report(results: dict, extras: dict, mask: pd.DataFrame, start: str) -> tuple[str, dict]:
    actual_start = results["fixed60"].daily.index[0]
    actual_end = results["fixed60"].daily.index[-1]
    metrics = {arm: summarize_result(res.daily, res.trades) for arm, res in results.items()}
    baseline = metrics["fixed60"]
    bm_daily = extras["bm"].loc[actual_start:actual_end].copy()
    bm_daily["cash"] = bm_daily["n"].eq(0).astype(float)
    bm_metrics = perf(bm_daily)
    lines = [
        "# A 股上升趋势选股与退出机制对照", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 主验证窗口：信号日 {actual_start.date()} → {actual_end.date()}；请求起点 {start}；实际长度 {len(results['fixed60'].daily)} 个交易日",
        "- 规则：SMA120 向上且价格在其上，120 日动量降序，20 槽位，每 5 日补仓；退出每日检查，T+1 开盘执行",
        "- 成本：双边佣金 0.025%、单边滑点 0.1%、卖出印花税按日期切换；涨停不买、跌停/停牌不卖",
        "- 判定：主动退出臂相对 fixed60 的 MDD 不更深、收益至少 80%、Calmar 更高、年单边换手 ≤ 12；单一窗口 PASS 不等于策略可靠",
        "- 数据限制：当前 ST 名称与上市年龄代理含前视偏差；结果为研究回测，不是实盘验收", "",
        "## 组合指标", "",
        "| 退出臂 | 总收益 | 年化 | MDD | Calmar | Sharpe | 单边换手/年 | 平均持仓 | 平均现金 | 验收 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:--|",
        _metric_row("全 A 等权 BM（参照）", bm_metrics),
    ]
    summary: dict = {"start": str(actual_start.date()), "end": str(actual_end.date()),
                     "trading_days": len(results["fixed60"].daily), "universe_columns": int(mask.shape[1]),
                     "bm": bm_metrics, "arms": {}}
    for arm in EXIT_ARMS:
        verdict = "baseline" if arm in ("fixed20", "fixed60") else exit_acceptance(metrics[arm], baseline)
        lines.append(_metric_row(arm, metrics[arm], verdict))
        summary["arms"][arm] = {**metrics[arm], "verdict": verdict}

    lines += ["", "## 逐笔交易（仅已平仓）", "",
              "| 退出臂 | 交易数 | 胜率 | 平均净收益 | 中位净收益 | 盈亏比 | 平均持有交易日 | 退出原因 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm, res in results.items():
        m = metrics[arm]
        reasons = res.trades.dropna(subset=["exit_date"])["exit_reason"].value_counts()
        reason_text = ", ".join(f"{key}={value}" for key, value in reasons.items()) or "—"
        lines.append(
            f"| {arm} | {m['closed_trades']} | {_fmt(m['win_rate'], '.1%')} | "
            f"{_fmt(m['avg_net_ret'], '+.2%')} | {_fmt(m['median_net_ret'], '+.2%')} | "
            f"{_fmt(m['profit_factor'], '.2f')} | {_fmt(m['avg_holding_days'], '.1f')} | {reason_text} |"
        )

    first_signal = results["fixed60"].selections["signal_date"].min()
    lines += ["", f"## 首个选股信号（{pd.Timestamp(first_signal).date()}）", "",
              "以下为 fixed60 的首批计划进入；五臂使用相同信号，实际成交以交易日志为准。", "",
              "| 排名 | 股票代码 | 120 日动量 |", "|---:|---|---:|"]
    first = results["fixed60"].selections
    first = first.loc[first["signal_date"] == first_signal].sort_values("rank")
    for row in first.itertuples():
        lines.append(f"| {row.rank} | {row.code} | {row.momentum:+.1%} |")
    if first.empty:
        lines.append("| — | 无符合条件股票 | — |")
    summary["first_selections"] = first.to_dict("records")
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend.md")
    args = parser.parse_args(argv)
    results, extras, mask = run_experiment(args.cache, args.start, args.end)
    report, summary = build_report(results, extras, mask, args.start)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = args.report.with_suffix("")
    assets = write_report_assets(results, extras["bm"], asset_dir, INITIAL_CAPITAL)
    report += build_detail_sections(results, assets, INITIAL_CAPITAL)
    summary["initial_capital"] = INITIAL_CAPITAL
    summary["artifacts"] = {"directory": asset_dir.name, "charts": assets["charts"]}
    for arm, res in results.items():
        summary["arms"][arm]["final_equity"] = float(res.daily["equity"].iloc[-1])
        summary["arms"][arm]["total_cost"] = float(res.daily["cost_value"].sum())
        summary["arms"][arm]["open_positions"] = int(res.trades["exit_reason"].eq("open").sum())
    args.report.write_text(report, encoding="utf-8")
    args.report.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.report} and {args.report.with_suffix('.json')}")
    print(f"detailed CSV and charts: {asset_dir}")
    for arm in EXIT_ARMS:
        metrics = summary["arms"][arm]
        print(f"{arm}: return={metrics['total_return']:+.2%}, final_equity={metrics['final_equity']:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
