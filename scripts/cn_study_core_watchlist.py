"""
A 股核心观察池＋精选入场：固定三窗口事件与组合消融研究。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-核心观察池与精选入场-研究.md。
Usage: .venv/bin/python scripts/cn_study_core_watchlist.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import INITIAL_CAPITAL, load_panels  # noqa: E402
from strategies.cn_a_core_watchlist.backtest import adapt_features, run_window  # noqa: E402
from strategies.cn_a_core_watchlist.features import build_core_features  # noqa: E402
from strategies.cn_a_core_watchlist.reporting import latest_pool_table, write_window  # noqa: E402
from strategies.cn_a_core_watchlist.study import add_path_labels, summarize_events  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import RuleParams  # noqa: E402
from strategies.cn_a_uptrend_v3.continuation_study import (  # noqa: E402
    add_forward_outcomes, build_industry_environment, build_market_environment,
    enrich_events, mark_actual_entries, select_candidate_events,
)
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features  # noqa: E402


@dataclass(frozen=True)
class Window:
    name: str
    label: str
    start: str
    end: str


WINDOWS = (
    Window("history", "历史两年", "2022-11-17", "2024-11-17"),
    Window("recent", "原开发窗口", "2025-11-17", "2026-09-18"),
    Window("forward", "新增后续独立组合", "2026-09-21", "2026-11-25"),
)


def _mark_entries(events: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    marked = mark_actual_entries(events, positions)
    return marked.rename(columns={"actual_v3_entry": "actual_entry"})


def run_study(cache: Path, report: Path) -> dict:
    panels, mask, bm = load_panels(cache, need_high_low=False)
    close, open_px = panels["close"], panels["open"]
    amount_path = cache / "amount.parquet"
    if not amount_path.exists():
        raise FileNotFoundError(f"缺少 {amount_path}")
    amount = pd.read_parquet(amount_path)
    amount.index = pd.to_datetime(amount.index)
    amount = amount.sort_index().loc[close.index, close.columns]
    industry_frame = load_industry(cache)
    industry = industry_series(industry_frame)

    print("building monthly core pool and selective entries", flush=True)
    core = build_core_features(close, amount, mask, bm, industry)
    print(f"pool member-days={int(core.pool.sum().sum()):,}; setup={int(core.setup.sum().sum()):,}; "
          f"core_setup={int(core.core_setup.sum().sum()):,}", flush=True)
    v3_features = build_v3_features(close, mask)
    adapted = {
        "pool_k5": adapt_features(v3_features.base, core, core.pool),
        "setup_k5": adapt_features(v3_features.base, core, core.setup),
        "core_setup_k5": adapt_features(v3_features.base, core, core.core_setup),
    }
    mapped = industry.reindex(close.columns).notna()
    v3_eligible = v3_features.candidates.fillna(False).astype(bool) & mapped
    v3_eligible &= np.isfinite(v3_features.score)
    eligible = {
        "v3": v3_eligible, "pool": core.pool, "setup": core.setup, "core_setup": core.core_setup,
    }
    scores = {
        "v3": v3_features.score, "pool": core.stable_score,
        "setup": core.stable_score, "core_setup": core.stable_score,
    }
    feature_values = {
        "stable_score": core.stable_score, "core_return252": core.return252,
        "downside_vol252": core.downside_vol252, "excess_consistency": core.excess_consistency,
        "amount20": core.amount20, "pool_rank": core.pool_rank,
        "previous_high20": core.previous_high20, "vol10_before": core.vol10_before,
        "vol60_before": core.vol60_before, "amount_ratio": core.amount_ratio,
        "core_return20": core.return20, "bias20": core.bias20,
        "core_sma60": core.sma60, "core_sma60_slope20": core.sma60_slope20,
        "v3_momentum": v3_features.base.momentum, "v3_vol120": v3_features.volatility,
        "v3_trend_r2": v3_features.trend_r2, "v3_score": v3_features.score,
    }
    market = build_market_environment(close, mask, bm)
    industry_env = build_industry_environment(close, mask, industry)
    stock_return20 = close.div(close.shift(20)).sub(1.0)
    asset_root = report.with_suffix("")
    asset_root.mkdir(parents=True, exist_ok=True)
    core.monthly_members.to_csv(asset_root / "monthly_pool_members.csv", index=False, float_format="%.10f")
    core.monthly_stats.to_csv(asset_root / "monthly_pool_stats.csv", index=False, float_format="%.10f")

    window_results: dict[str, dict] = {}
    sections: list[str] = []
    for window in WINDOWS:
        print(f"[{window.name}] running five portfolio arms", flush=True)
        results = {
            "v3_k10": run_window(
                close, open_px, panels["pre_close"], mask, panels["suspension"], industry,
                v3_features, RuleParams(initial_cash=INITIAL_CAPITAL),
                start=window.start, end=window.end),
            "v3_k5": run_window(
                close, open_px, panels["pre_close"], mask, panels["suspension"], industry,
                v3_features, RuleParams(k=5, max_per_industry=1, initial_cash=INITIAL_CAPITAL),
                start=window.start, end=window.end),
        }
        for name, features in adapted.items():
            results[name] = run_window(
                close, open_px, panels["pre_close"], mask, panels["suspension"], industry, features,
                RuleParams(k=5, max_per_industry=1, initial_cash=INITIAL_CAPITAL),
                start=window.start, end=window.end, core=core, entry_mode=name)

        event_results: dict[str, dict] = {}
        actual_results = {
            "v3": results["v3_k10"], "pool": results["pool_k5"],
            "setup": results["setup_k5"], "core_setup": results["core_setup_k5"],
        }
        for name in ("v3", "pool", "setup", "core_setup"):
            print(f"[{window.name}] {name}: candidate events", flush=True)
            events, counts = select_candidate_events(
                close, open_px, panels["pre_close"], mask, panels["suspension"],
                eligible[name], scores[name], start=window.start, end=window.end, separation=20)
            events, benchmark = add_forward_outcomes(events, close, open_px, mask)
            events = add_path_labels(events, close)
            events = enrich_events(
                events, close, feature_values, industry, industry_env, market, stock_return20)
            events = _mark_entries(events, actual_results[name].positions)
            summary = summarize_events(events).iloc[0].to_dict()
            market_groups = summarize_events(events, "market_state")
            industry_groups = summarize_events(events, "industry")
            daily = market.loc[counts.index].join(counts)
            for horizon in (5, 20, 60):
                daily[f"benchmark_ret_{horizon}"] = benchmark[f"benchmark_ret_{horizon}"]
                daily[f"benchmark_n_{horizon}"] = benchmark[f"benchmark_n_{horizon}"]
            flow = counts.sum().to_dict()
            flow.update({
                "trading_days": int(len(daily)),
                "weak_days": int(daily["weak_market"].fillna(False).sum()),
            })
            event_results[name] = {
                "events": events, "daily": daily, "summary": summary,
                "market_groups": market_groups, "industry_groups": industry_groups, "flow": flow,
            }
        output = asset_root / window.name
        values = write_window(
            output, label=window.label, start=window.start, end=window.end,
            results=results, bm=bm, close=close, events=event_results, core=core)
        section = values.pop("section").replace(
            f"]({window.name}/", f"]({asset_root.name}/{window.name}/")
        sections.append(section)
        window_results[window.name] = values
        main = values["metrics"]["core_setup_k5"]
        print(f"[{window.name}] core_setup return={main['total_return']:+.2%}, "
              f"MDD={main['max_drawdown']:.2%}, positions={main['positions_total']}", flush=True)

    generated = datetime.now().isoformat(timespec="seconds")
    overview_lines = [
        "## 三窗口主研究摘要", "",
        "| 窗口 | 收益 | MDD | 实际持仓 | 平均现金 | 完整20日事件 | 20日超额中位 | 去掉最大盈利后净盈亏 | 月均观察池替换率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for window in WINDOWS:
        values = window_results[window.name]
        main = values["metrics"]["core_setup_k5"]
        event = values["events"]["core_setup"]["summary"]
        pool = values["pool"]
        overview_lines.append(
            f"| {window.label} | {main['total_return']:+.2%} | {main['max_drawdown']:.2%} | "
            f"{main['positions_total']} | {main['cash_mean']:.1%} | {event.get('complete20', 0)} | "
            f"{event.get('excess20_median', float('nan')):+.2%} | {main['net_without_top1']:+,.2f} | "
            f"{pool['replacement_turnover_mean']:.1%} |"
        )
    overview_lines += [
        "",
        "组合正收益不能覆盖候选中位表现、样本量和观察池稳定性问题；任何窗口的小样本或单一盈利贡献都不得外推为可靠优势。", "",
    ]
    root_lines = [
        "# A 股核心观察池＋精选入场研究", "",
        f"- Generated: `{generated}`",
        "- 规则在运行前冻结于 GinkgoRoad《A股日频-核心观察池与精选入场-研究》；本报告不自动给出实盘 PASS。",
        "- 观察池每月 20 只、单行业最多 2 只；新组合最多 5 只、单行业最多 1 只，允许空仓。",
        "- 所有组合独立空仓起步，T 日信号、T+1 开盘；新增后续不是承接旧 v3 持仓的延续回测。",
        "- 事件收益未扣成本；组合收益扣成本。所有已知窗口均只能作研究对照，不是严格无偏样本外。", "",
        *overview_lines,
        "## 最新核心观察池", "", *latest_pool_table(core), "",
        "## 阅读口径", "",
        "- `pool` 对 `core_setup` 用于观察精选入场的整体增量，`setup` 对 `core_setup` 用于观察核心池的整体增量。",
        "- 少于 30 个完整 20 日事件的组只作早期观察；去右尾、按日等权和实际持仓集中度必须与均值一起阅读。",
        "- 主报告只放汇总和主组合全部持仓，完整事件、进入、减仓、退出和每日数据均在 CSV。", "",
        *sections,
        "## 数据限制与复现", "",
        "- 当前 ST 名称、股票池、上市年龄代理、前复权因子和 2026-09-23 静态申万一级行业快照存在已知偏差。",
        "- 月线观察池的价格稳定不等于经营稳定；本轮没有历史时点基本面数据。",
        "- 小数份额权重撮合不含整手、最低佣金、部分成交和真实市场冲击；收盘路径标签不代表可成交止盈止损。", "",
        "```bash",
        "cd /home/davidlyu/projects/GinkgoBrain",
        ".venv/bin/python scripts/cn_study_core_watchlist.py \\",
        "  --cache data/cache/cn_20261125 --report reports/cn_core_watchlist_study.md",
        ".venv/bin/pytest tests/test_cn_a_core_watchlist.py -q",
        "make test",
        "```", "",
        f"月度完整名单：[monthly_pool_members.csv]({asset_root.name}/monthly_pool_members.csv)；"
        f"月度统计：[monthly_pool_stats.csv]({asset_root.name}/monthly_pool_stats.csv)。",
    ]
    report.write_text("\n".join(root_lines) + "\n", encoding="utf-8")
    summary = {
        "study": "cn_core_watchlist_selective_entry_v1", "generated": generated,
        "validation_status": "development_research_reused_windows_not_strict_out_of_sample",
        "parameters": {
            "pool_size": 20, "pool_max_industry": 2, "portfolio_k": 5, "portfolio_max_industry": 1,
            "history": 252, "quarters": 4, "quarter_days": 63, "liquidity_min_pct": 0.50,
            "min_return252": 0.0, "min_excess_consistency": 0.50,
            "structure": "close > SMA60 and SMA60 > SMA60.shift20",
            "contraction": "vol10.shift1 <= 0.75 * vol60.shift1",
            "breakout": "first close > prior20 high in last 5 days",
            "amount_ratio_min": 1.0, "max_return20": 0.20, "max_bias20": 0.10,
            "event_separation": 20, "horizons": [5, 20, 60], "path_barrier": 0.05,
            "exits": "SMA5 crosses below SMA20/SMA60/SMA120, sell 1/3, 1/3, all remaining",
        },
        "industry_snapshots": sorted(str(pd.Timestamp(value).date()) for value in industry_frame["snapshot_date"].unique()),
        "candidate_counts_all_history": {
            "pool_member_days": int(core.pool.sum().sum()), "setup": int(core.setup.sum().sum()),
            "core_setup": int(core.core_setup.sum().sum()),
        },
        "windows": window_results,
    }
    report.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str, allow_nan=True), encoding="utf-8")
    print(f"wrote {report} and {report.with_suffix('.json')}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn_20261125")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_core_watchlist_study.md")
    args = parser.parse_args(argv)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    run_study(args.cache, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
