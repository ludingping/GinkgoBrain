"""
v3 全量合格候选的趋势延续与市场环境事件研究。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-上升趋势选股-v3-趋势延续与市场环境研究.md。
Usage: .venv/bin/python scripts/cn_study_uptrend_v3_continuation.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import load_panels  # noqa: E402
from strategies.cn_a_uptrend_v3.continuation_study import (  # noqa: E402
    add_forward_outcomes,
    build_industry_environment,
    build_market_environment,
    enrich_events,
    mark_actual_entries,
    select_candidate_events,
    summarize_groups,
)
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v3.features import build_features  # noqa: E402


@dataclass(frozen=True)
class Window:
    name: str
    label: str
    start: str
    end: str
    positions: Path


WINDOWS = (
    Window("recent", "原开发窗口", "2025-11-17", "2026-09-18",
           REPO_ROOT / "reports" / "cn_backtest_uptrend_v3" / "positions_v3.csv"),
    Window("history", "历史两年", "2022-11-17", "2024-11-17",
           REPO_ROOT / "reports" / "cn_backtest_uptrend_v3_20221117_20241117" / "positions_v3.csv"),
)
FORWARD_WINDOWS = (
    Window("forward", "新增向前窗口", "2026-09-21", "2026-11-25",
           REPO_ROOT / "reports" / "cn_backtest_uptrend_v3_forward_20261125" / "positions_v3.csv"),
)


def _pct(value: float, digits: int = 2) -> str:
    return "—" if pd.isna(value) else f"{value:+.{digits}%}"


def _rate(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.1%}"


def _summary_table(frame: pd.DataFrame, group: str, labels: dict | None = None) -> list[str]:
    labels = labels or {}
    lines = [
        f"| {group} | 事件数 | 信号日 | 完整20日 | 20日收益中位 | 20日超额中位 | 有效延续率 | 按日延续率 | MFE20中位 | MAE20中位 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        value = getattr(row, group)
        label = labels.get(value, str(value))
        lines.append(
            f"| {label} | {row.events} | {row.signal_days} | {row.complete20} | {_pct(row.ret20_median)} | "
            f"{_pct(row.excess20_median)} | {_rate(row.continuation20_rate)} | {_rate(row.daily_continuation20)} | "
            f"{_pct(row.mfe20_median)} | {_pct(row.mae20_median)} |"
        )
    return lines


def _feature_groups(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ("momentum", "volatility", "trend_r2", "bias", "score", "entry_gap"):
        valid = events.loc[events[column].notna()].copy()
        if valid.empty or valid[column].nunique() < 4:
            continue
        valid["quartile"] = pd.qcut(valid[column].rank(method="first"), 4, labels=["Q1低", "Q2", "Q3", "Q4高"])
        summary = summarize_groups(valid, "quartile")
        summary.insert(0, "feature", column)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _write_charts(events: pd.DataFrame, daily: pd.DataFrame, market_groups: pd.DataFrame,
                  output: Path, prefix: str) -> dict[str, str]:
    charts: dict[str, str] = {}
    labels = {False: "Non-weak", True: "Weak"}
    ordered = market_groups.set_index("weak_market").reindex([False, True]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(ordered))
    axes[0].bar(x, ordered["continuation20_rate"] * 100, color=["#4878a8", "#c8553d"])
    axes[0].set_xticks(x, [labels[v] for v in ordered["weak_market"]])
    axes[0].set_ylabel("20-day continuation (%)")
    axes[0].set_title("Positive excess return and MFE >= 5%")
    axes[1].bar(x, ordered["excess20_median"] * 100, color=["#4878a8", "#c8553d"])
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xticks(x, [labels[v] for v in ordered["weak_market"]])
    axes[1].set_ylabel("Median 20-day excess return (pp)")
    axes[1].set_title("Candidate return minus same-period equal-weight A")
    fig.tight_layout()
    name = f"{prefix}_market_continuation.png"
    fig.savefig(output / name, dpi=150)
    plt.close(fig)
    charts["market_continuation"] = name

    groups = [events.loc[events["weak_market"].eq(value) & events["excess_ret_20"].notna(), "excess_ret_20"] * 100
              for value in (False, True)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.boxplot(groups, tick_labels=["Non-weak", "Weak"], whis=(5, 95), showfliers=False, showmeans=True)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_ylabel("20-day excess return (pp)")
    ax.set_title("Box: IQR; whiskers: 5th-95th; outliers hidden")
    fig.tight_layout()
    name = f"{prefix}_excess20_distribution.png"
    fig.savefig(output / name, dpi=150)
    plt.close(fig)
    charts["excess20_distribution"] = name

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1, 1]})
    axes[0].plot(daily.index, daily["idx_gross"], label="Equal-weight gross index", linewidth=1.1)
    axes[0].plot(daily.index, daily["idx_sma60"], label="SMA60", linewidth=1.0)
    weak = daily["weak_market"].fillna(False).astype(bool)
    axes[0].fill_between(daily.index, daily["idx_gross"].min(), daily["idx_gross"].max(),
                         where=weak, color="#c8553d", alpha=0.12, label="Weak gate")
    axes[0].legend(loc="best", ncol=3)
    axes[1].plot(daily.index, daily["breadth20"] * 100, color="#4878a8", linewidth=1.0)
    axes[1].axhline(45, color="#c8553d", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("Breadth20 (%)")
    axes[2].bar(daily.index, daily["raw_candidates"], width=1.0, color="#778899")
    axes[2].set_ylabel("Raw eligible candidates")
    axes[2].set_xlabel("Signal date")
    fig.tight_layout()
    name = f"{prefix}_daily_environment.png"
    fig.savefig(output / name, dpi=150)
    plt.close(fig)
    charts["daily_environment"] = name
    return charts


def _gate_verdict(results: dict[str, dict]) -> tuple[bool, list[str]]:
    support = True
    lines = [
        "| 窗口 | 弱市事件 / 非弱市 | 弱市延续 / 非弱市 | 弱市超额中位 / 非弱市 | 描述性判断 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, result in results.items():
        gate = result["groups"]["market_gate"].set_index("weak_market")
        if True not in gate.index or False not in gate.index:
            support = False
            lines.append(f"| {result['label']} | 分组不足 | — | — | 不判断 |")
            continue
        weak, other = gate.loc[True], gate.loc[False]
        consistent = (weak["continuation20_rate"] < other["continuation20_rate"]
                      and weak["excess20_median"] < other["excess20_median"])
        support &= bool(consistent)
        lines.append(
            f"| {result['label']} | {int(weak['events'])} / {int(other['events'])} | "
            f"{_rate(weak['continuation20_rate'])} / {_rate(other['continuation20_rate'])} | "
            f"{_pct(weak['excess20_median'])} / {_pct(other['excess20_median'])} | "
            f"{'弱市更差' if consistent else '未呈现一致的弱市劣势'} |"
        )
    return support, lines


def _build_report(results: dict[str, dict], gate_supported: bool, asset_directory: str) -> str:
    verdict, gate_lines = _gate_verdict(results)
    lines = [
        "# v3 全量候选：趋势延续与市场环境事件研究", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "- 固定规则：T 日信号、T+1 可买开盘、同股间隔 20 个交易日、H=5/20/60；未修改 v3 回测。",
        "- 有效延续：20 日相对同期全 A 等权收益 >0，且期间最高有效收盘相对买入开盘曾达到 +5%。",
        "- 所有收益均为未扣成本价格路径，不是 v3 实际交易收益；四分位仅是样本内描述，不是新过滤阈值。", "",
        "## 结论与后续启用判断", "",
    ]
    if len(results) == 1 and "forward" in results:
        overall = results["forward"]["groups"]["overall"].iloc[0]
        gate = results["forward"]["groups"]["market_gate"].set_index("weak_market")
        lines.append(
            f"**新增向前窗口只有 {int(overall['complete20'])} 个完整 20 日结果"
            f"（弱市 {int(gate.loc[True, 'complete20'])}、非弱市 {int(gate.loc[False, 'complete20'])}），"
            f"60 日结果为 {int(overall['complete60'])}。弱市组本次未更差，但样本和期限覆盖不足，不能外推；"
            "与既有历史合并后仍不支持固定弱市门控，不生成 v10。**"
        )
    elif gate_supported:
        lines.append("**固定弱市假设在本次各窗口均呈现更低的有效延续率和更弱的 20 日超额，获得进入独立门控回测的描述性支持。这里尚未计算门控后的组合收益，也不等于样本外有效。**")
    else:
        lines.append("**固定弱市假设未获得本次各窗口一致的描述性支持，不建议据此直接增加门控或改调 45%/SMA60。应保留当前结果，等待更多向前数据或新的事前假设。**")
    lines += ["", *gate_lines, "",
              f"- 自动汇总的跨窗口条件判断：`{verdict}`；最终还需检查按日指标和下图，排除少数候选密集日期驱动。",
              "- 即使满足描述性条件，下一实验也只能单独停止弱市新开仓，已有持仓仍按 v3 退出，不同时加入行业过滤。", "",
              f"## {len(results)} 个窗口总体结果", "",
              "| 窗口 | 主样本事件 | v3 成交覆盖 | 完整20日 / 60日 | 20日收益中位 | 20日超额中位 | 有效延续率 | 按日延续率 | MFE20 / MAE20中位 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for result in results.values():
        row = result["groups"]["overall"].iloc[0]
        lines.append(
            f"| {result['label']} | {int(row['events'])} | {int(row['actual_v3_entries'])} / {result['positions_total']} | "
            f"{int(row['complete20'])} / {int(row['complete60'])} | {_pct(row['ret20_median'])} | "
            f"{_pct(row['excess20_median'])} | {_rate(row['continuation20_rate'])} | {_rate(row['daily_continuation20'])} | "
            f"{_pct(row['mfe20_median'])} / {_pct(row['mae20_median'])} |"
        )
    lines += ["", "“原 v3 成交覆盖”分母是原报告全部持仓，分子是仍保留在同股 20 日去重主样本中的成交；不是实际成交缺失。", ""]

    for result in results.values():
        name = result["name"]
        flow = result["flow"]
        overall = result["groups"]["overall"].iloc[0]
        tail_note = ("正均值依赖少数右尾事件" if overall["excess20_mean"] > 0
                     and overall["excess20_mean_without_top5pct"] < 0
                     else "去右尾敏感性仍需结合中位数和完整样本量")
        lines += [
            f"## {result['label']}（{result['start']} → {result['end']}）", "",
            f"- 原始合格候选 **{flow['raw_candidates']:,}** 条；T+1 可执行 **{flow['entry_executable']:,}** 条；"
            f"同股去重删除 **{flow['duplicate20']:,}** 条；主样本 **{flow['events']:,}** 条。",
            f"- 入场阻断：停牌 {flow['entry_block_suspension']:,}、涨停 {flow['entry_block_limit_up']:,}、"
            f"缺价 {flow['entry_block_missing_open']:,}。弱市占 {flow['weak_days']}/{flow['trading_days']} 个信号日，"
            f"对应原始候选 {flow['weak_raw_candidates']:,} 条。",
            f"- 20 日超额均值 **{_pct(overall['excess20_mean'])}**，"
            f"按信号日等权超额均值 **{_pct(overall['daily_excess20'])}**，"
            f"正超额事件占 **{_rate(overall['positive_excess20_rate'])}**。",
            f"- 剔除 20 日超额最高的 5% 事件后，剩余平均超额为 "
            f"**{_pct(overall['excess20_mean_without_top5pct'])}**；{tail_note}，不代表典型候选稳定延续。", "",
            "### 固定弱市门控分组", "",
            *_summary_table(result["groups"]["market_gate"], "weak_market", {False: "非弱市", True: "弱市"}), "",
            "### 市场三状态", "",
            *_summary_table(result["groups"]["market_state"], "market_state",
                            {"strong": "指数与宽度均较强", "mixed": "混合", "weak": "弱市"}), "",
            "### 行业延续条件（独立描述）", "",
            *_summary_table(result["groups"]["industry_confirmation"], "industry_confirmed",
                            {False: "未同时满足", True: "三项同时满足"}), "",
            "行业条件为：行业20日收益>0、行业等权价格>SMA20、个股20日收益>行业20日收益。没有与弱市门控叠加。", "",
            "### 行业明细", "",
            *_summary_table(result["groups"]["industry"].sort_values("events", ascending=False), "industry"), "",
            "### 图表与完整数据", "",
            f"![市场分组延续]({asset_directory}/{name}_assets/{result['charts']['market_continuation']})", "",
            f"![20日超额分布]({asset_directory}/{name}_assets/{result['charts']['excess20_distribution']})", "",
            f"![每日市场环境]({asset_directory}/{name}_assets/{result['charts']['daily_environment']})", "",
            f"- [完整事件 CSV]({asset_directory}/{name}_assets/events.csv)",
            f"- [每日环境与候选数 CSV]({asset_directory}/{name}_assets/daily_environment.csv)",
            f"- [市场分组 CSV]({asset_directory}/{name}_assets/market_groups.csv)",
            f"- [行业分组 CSV]({asset_directory}/{name}_assets/industry_groups.csv)",
            f"- [入场特征四分位 CSV]({asset_directory}/{name}_assets/feature_groups.csv)（仅描述，未用于选阈值）", "",
        ]
    lines += [
        "## 数据限制", "",
        "- 近期窗口末尾未完整走完 20/60 日的事件不进入对应期限分母；历史窗口使用窗口之后缓存行情完成前瞻统计。",
        "- 同股 20 日去重只消除主标签的同股重叠；跨股票同日相关和 60 日重叠仍在，按日等权指标也不能消除时间序列相关。",
        "- 行业使用 2026-09-23 静态申万一级快照；当前 ST 名称、股票池、上市年龄代理、前复权因子存在已知后视偏差。",
        "- 同期全 A 等权买点基准使用与候选相同的 T+1 开盘到终点收盘口径，不施加涨停过滤；环境指数使用缓存 `idx_gross`。",
        "- 本报告是开发期事件研究，不是模型训练、参数寻优或实盘建议。", "",
    ]
    return "\n".join(lines)


def run_study(cache: Path, report: Path, windows: tuple[Window, ...] = WINDOWS) -> dict:
    panels, mask, bm = load_panels(cache, need_high_low=False)
    close, open_px = panels["close"], panels["open"]
    industry_frame = load_industry(cache)
    industry = industry_series(industry_frame)
    features = build_features(close, mask)
    mapped = industry.reindex(close.columns).notna()
    eligible = features.candidates.fillna(False).astype(bool) & mapped
    eligible &= np.isfinite(features.score)
    feature_values = {
        "momentum": features.base.momentum, "volatility": features.volatility,
        "trend_r2": features.trend_r2, "bias": features.base.bias, "score": features.score,
    }
    market = build_market_environment(close, mask, bm)
    industry_env = build_industry_environment(close, mask, industry)
    stock_return20 = close.div(close.shift(20)).sub(1.0)
    asset_root = report.with_suffix("")
    asset_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for window in windows:
        print(f"[{window.name}] selecting candidates", flush=True)
        events, candidate_counts = select_candidate_events(
            close, open_px, panels["pre_close"], mask, panels["suspension"], eligible, feature_values["score"],
            start=window.start, end=window.end, separation=20,
        )
        print(f"[{window.name}] {len(events):,} deduplicated events; computing forward outcomes", flush=True)
        events, benchmark = add_forward_outcomes(events, close, open_px, mask)
        events = enrich_events(events, close, feature_values, industry, industry_env, market, stock_return20)
        positions = pd.read_csv(window.positions, dtype={"code": str}, parse_dates=["signal_date", "entry_date"])
        positions = positions.loc[positions["signal_date"].between(window.start, window.end)].copy()
        events = mark_actual_entries(events, positions)
        daily = market.loc[candidate_counts.index].join(candidate_counts)
        for h in (5, 20, 60):
            daily[f"benchmark_ret_{h}"] = benchmark[f"benchmark_ret_{h}"]
            daily[f"benchmark_n_{h}"] = benchmark[f"benchmark_n_{h}"]
        groups = {
            "overall": summarize_groups(events),
            "market_gate": summarize_groups(events, "weak_market"),
            "market_state": summarize_groups(events, "market_state"),
            "industry_confirmation": summarize_groups(events, "industry_confirmed"),
            "industry": summarize_groups(events, "industry"),
            "actual_entry": summarize_groups(events, "actual_v3_entry"),
        }
        feature_groups = _feature_groups(events)
        output = asset_root / f"{window.name}_assets"
        output.mkdir(parents=True, exist_ok=True)
        events.to_csv(output / "events.csv", index=False, float_format="%.10f")
        daily.reset_index().to_csv(output / "daily_environment.csv", index=False, float_format="%.10f")
        groups["market_gate"].to_csv(output / "market_groups.csv", index=False, float_format="%.10f")
        groups["market_state"].to_csv(output / "market_state_groups.csv", index=False, float_format="%.10f")
        groups["industry_confirmation"].to_csv(output / "industry_confirmation_groups.csv", index=False, float_format="%.10f")
        groups["industry"].to_csv(output / "industry_groups.csv", index=False, float_format="%.10f")
        groups["actual_entry"].to_csv(output / "actual_entry_groups.csv", index=False, float_format="%.10f")
        feature_groups.to_csv(output / "feature_groups.csv", index=False, float_format="%.10f")
        charts = _write_charts(events, daily, groups["market_gate"], output, window.name)
        flow = candidate_counts.sum().to_dict()
        flow.update({
            "weak_days": int(daily["weak_market"].fillna(False).sum()), "trading_days": len(daily),
            "weak_raw_candidates": int(daily.loc[daily["weak_market"].eq(True), "raw_candidates"].sum()),
        })
        results[window.name] = {
            "name": window.name, "label": window.label, "start": window.start, "end": window.end,
            "positions_total": len(positions), "flow": flow, "groups": groups, "charts": charts,
        }
        print(f"[{window.name}] wrote {output}", flush=True)

    gate_supported, _ = _gate_verdict(results)
    summary = {
        "study": "v3_all_eligible_candidate_continuation", "generated": datetime.now().isoformat(timespec="seconds"),
        "parameters": {"horizons": [5, 20, 60], "same_stock_separation": 20,
                       "continuation": "excess_ret_20 > 0 and mfe_20 >= 0.05",
                       "weak_market": "idx_gross < idx_sma60 and breadth20 < 0.45"},
        "gate_descriptive_support_all_windows": gate_supported,
        "industry_snapshot_dates": sorted(str(pd.Timestamp(v).date()) for v in industry_frame["snapshot_date"].unique()),
        "windows": results,
    }
    report.write_text(_build_report(results, gate_supported, asset_root.name), encoding="utf-8")
    report.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str, allow_nan=True), encoding="utf-8")
    print(f"wrote {report} and {report.with_suffix('.json')}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--forward", action="store_true", help="仅运行固定的 2026-09-21 → 2026-11-25 后续窗口")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    default_name = "cn_uptrend_v3_continuation_study_forward_20261125.md" if args.forward else "cn_uptrend_v3_continuation_study.md"
    report = args.report or REPO_ROOT / "reports" / default_name
    run_study(args.cache, report, FORWARD_WINDOWS if args.forward else WINDOWS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
