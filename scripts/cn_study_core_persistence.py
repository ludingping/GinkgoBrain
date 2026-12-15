"""
A 股核心名单资格留存与同股重复交易研究。
设计：GinkgoRoad docs/GinkgoBrain/A股日频-核心名单稳定性与重复交易-研究.md。
Usage: .venv/bin/python scripts/cn_study_core_persistence.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import INITIAL_CAPITAL, load_panels  # noqa: E402
from strategies.cn_a_core_persistence.pool import (  # noqa: E402
    as_core_panel, build_retention_features, review_rank_reset,
)
from strategies.cn_a_core_persistence.reporting import write_report  # noqa: E402
from strategies.cn_a_core_persistence.study import (  # noqa: E402
    add_actual_trade_sequence, exit_reason_counts, membership_diagnostics, repeat_event_study,
)
from strategies.cn_a_core_watchlist.backtest import adapt_features, run_window  # noqa: E402
from strategies.cn_a_core_watchlist.features import build_core_features  # noqa: E402
from strategies.cn_a_core_watchlist.reporting import add_position_paths  # noqa: E402
from strategies.cn_a_core_watchlist.study import add_path_labels, summarize_events  # noqa: E402
from strategies.cn_a_uptrend_v3.backtest import RuleParams  # noqa: E402
from strategies.cn_a_uptrend_v3.continuation_study import (  # noqa: E402
    add_forward_outcomes, build_industry_environment, build_market_environment,
    enrich_events, mark_actual_entries, select_candidate_events,
)
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v3.features import build_features as build_v3_features  # noqa: E402


@dataclass(frozen=True)
class Period:
    name: str
    label: str
    start: str
    end: str


PERIODS = (
    Period("full", "全程诊断", "2017-01-01", "2026-11-25"),
    Period("history", "历史两年", "2022-11-17", "2024-11-17"),
    Period("recent", "原开发窗口", "2025-11-17", "2026-09-18"),
    Period("forward", "新增后续", "2026-09-21", "2026-11-25"),
)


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

    print("building original monthly ranking pool and selective entries", flush=True)
    core = build_core_features(close, amount, mask, bm, industry)
    print("building eligibility-retention pool and monthly review audit", flush=True)
    retention = build_retention_features(close, mask, industry, core)
    retained_core = as_core_panel(core, retention)
    reviews = {
        "rank_reset": review_rank_reset(core, retention.eligible, retention.failure_reasons, industry),
        "eligible_retention": retention.monthly_reviews,
    }
    diagnostics = {}
    for method, members, stats in (
        ("rank_reset", core.monthly_members, core.monthly_stats),
        ("eligible_retention", retention.monthly_members, retention.monthly_stats),
    ):
        diagnostics[method] = {
            period.name: membership_diagnostics(
                members, stats["rebalance_date"], start=period.start, end=period.end)
            for period in PERIODS
        }
        row = diagnostics[method]["full"]["summary"]
        print(f"{method}: replacement={row['replacement_mean']:.2%}; "
              f"spell_median={row['spell_months_median']}; retention6={row['retention_6']:.2%}", flush=True)

    print("building shared exits and running two full-history portfolios", flush=True)
    v3_features = build_v3_features(close, mask)
    adapted = {
        "rank_setup_k5": (adapt_features(v3_features.base, core, core.core_setup), core),
        "retention_setup_k5": (adapt_features(v3_features.base, retained_core, retained_core.core_setup), retained_core),
    }
    results = {}
    for name, (features, feature_core) in adapted.items():
        result = run_window(
            close, open_px, panels["pre_close"], mask, panels["suspension"], industry,
            features, RuleParams(k=5, max_per_industry=1, initial_cash=INITIAL_CAPITAL),
            start=PERIODS[0].start, end=PERIODS[0].end, core=feature_core, entry_mode="core_setup")
        result.positions = add_position_paths(result.positions, result.reductions, close)
        result.positions = add_actual_trade_sequence(result.positions)
        results[name] = result
        print(f"{name}: positions={len(result.positions)}; unique_codes={result.positions['code'].nunique()}; "
              f"repeat_positions={int(result.positions['actual_trade_seq'].gt(1).sum())}", flush=True)

    print("building market and industry environments for full-history events", flush=True)
    market = build_market_environment(close, mask, bm)
    industry_env = build_industry_environment(close, mask, industry)
    stock_return20 = close.div(close.shift(20)).sub(1.0)
    feature_values = {
        "stable_score": core.stable_score, "core_return252": core.return252,
        "downside_vol252": core.downside_vol252, "excess_consistency": core.excess_consistency,
        "amount20": core.amount20, "previous_high20": core.previous_high20,
        "vol10_before": core.vol10_before, "vol60_before": core.vol60_before,
        "amount_ratio": core.amount_ratio, "core_return20": core.return20, "bias20": core.bias20,
        "core_sma60": core.sma60, "core_sma60_slope20": core.sma60_slope20,
    }
    event_specs = {
        "rank_reset": (core.core_setup, results["rank_setup_k5"]),
        "eligible_retention": (retained_core.core_setup, results["retention_setup_k5"]),
    }
    events = {}
    for method, (eligible, result) in event_specs.items():
        print(f"{method}: selecting full-history non-overlapping events", flush=True)
        frame, counts = select_candidate_events(
            close, open_px, panels["pre_close"], mask, panels["suspension"], eligible,
            core.stable_score, start=PERIODS[0].start, end=PERIODS[0].end, separation=20)
        frame, benchmark = add_forward_outcomes(frame, close, open_px, mask)
        frame = add_path_labels(frame, close)
        frame = enrich_events(
            frame, close, feature_values, industry, industry_env, market, stock_return20)
        frame = mark_actual_entries(frame, result.positions).rename(columns={"actual_v3_entry": "actual_entry"})
        sequence = result.positions.set_index("position_id")["actual_trade_seq"]
        frame["actual_trade_seq"] = frame["position_id"].map(sequence)
        repeat = repeat_event_study(frame)
        summary = summarize_events(repeat["events"]).iloc[0].to_dict()
        daily = market.loc[counts.index].join(counts)
        for horizon in (5, 20, 60):
            daily[f"benchmark_ret_{horizon}"] = benchmark[f"benchmark_ret_{horizon}"]
            daily[f"benchmark_n_{horizon}"] = benchmark[f"benchmark_n_{horizon}"]
        events[method] = {
            "events": repeat["events"], "candidate_days": daily,
            "market_groups": summarize_events(repeat["events"], "market_state"),
            "industry_groups": summarize_events(repeat["events"], "industry"),
            "summary": summary, "repeat": repeat,
            "exit_counts": exit_reason_counts(
                reviews[method], start=PERIODS[0].start, end=PERIODS[0].end),
        }
        print(f"{method}: events={len(frame)}; complete20={summary.get('complete20', 0)}; "
              f"repeatable_codes={repeat['summary']['codes_with_3_events_cross_2_years']}; "
              f"paired_codes={repeat['summary']['paired_codes']}", flush=True)

    generated = datetime.now().isoformat(timespec="seconds")
    summary = write_report(
        report, generated=generated, periods=PERIODS, core=core, retention=retention,
        reviews=reviews, diagnostics=diagnostics, events=events, results=results, bm=bm)
    summary["parameters"] = {
        "pool_size": 20, "pool_max_industry": 2, "portfolio_k": 5, "portfolio_max_industry": 1,
        "retention_rule": "retain all previously selected stocks that still pass original stable_eligible",
        "rank_rule": "original monthly full reselection by stable_score",
        "event_separation": 20, "horizons": [5, 20, 60],
        "sample_gate": "at least 30 codes with >=3 complete20 events spanning >=2 calendar years",
        "split_half_min_complete20_per_code": 4,
        "exits": "SMA5 crosses below SMA20/SMA60/SMA120, sell 1/3, 1/3, all remaining",
    }
    summary["industry_snapshots"] = sorted(
        str(pd.Timestamp(value).date()) for value in industry_frame["snapshot_date"].unique())
    summary["data_files"] = sorted(path.name for path in cache.iterdir() if path.is_file())
    report.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str, allow_nan=True), encoding="utf-8")
    print(f"wrote {report} and {report.with_suffix('.json')}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn_20261125")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "cn_core_persistence_study.md")
    args = parser.parse_args(argv)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    run_study(args.cache, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
