"""名单连续留存、同股重复事件与跨时间重复性统计。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _period_values(start: str | pd.Timestamp, end: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    left, right = pd.Timestamp(start), pd.Timestamp(end)
    if left > right:
        raise ValueError("研究起点不能晚于终点")
    return left, right


def membership_diagnostics(members: pd.DataFrame, rebalance_dates: pd.Series | list,
                           *, start: str | pd.Timestamp, end: str | pd.Timestamp) -> dict:
    start, end = _period_values(start, end)
    all_dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(rebalance_dates).drop_duplicates())).sort_values()
    dates = all_dates[(all_dates >= start) & (all_dates <= end)]
    selected = members.loc[pd.to_datetime(members["rebalance_date"]).between(start, end)].copy()
    selected["rebalance_date"] = pd.to_datetime(selected["rebalance_date"])
    turnover_rows = []
    spells: list[dict] = []
    retention_rows: list[dict] = []
    appearance_rows: list[dict] = []
    if len(dates):
        sets = {date: set(selected.loc[selected["rebalance_date"].eq(date), "code"]) for date in dates}
        for i, date in enumerate(dates):
            current = sets[date]
            previous = sets[dates[i - 1]] if i else set()
            intersection = len(current & previous)
            turnover_rows.append({
                "rebalance_date": date, "selected": len(current), "previous_selected": len(previous),
                "retained": intersection, "new_members": len(current - previous),
                "replacement": np.nan if i == 0 else 1.0 - intersection / max(len(current), 1),
                "conditional_retention": np.nan if i == 0 else intersection / max(len(previous), 1),
            })
        for code, frame in selected.groupby("code"):
            indices = sorted(dates.get_indexer(pd.to_datetime(frame["rebalance_date"])))
            if not indices:
                continue
            runs = []
            run = [indices[0]]
            for value in indices[1:]:
                if value == run[-1] + 1:
                    run.append(value)
                else:
                    runs.append(run)
                    run = [value]
            runs.append(run)
            industry = frame["industry"].iloc[-1] if "industry" in frame else ""
            appearance_rows.append({
                "code": code, "industry": industry, "appearances": len(indices),
                "longest_consecutive_months": max(len(run) for run in runs),
            })
            for run in runs:
                right_censored = run[-1] == len(dates) - 1
                spells.append({
                    "code": code, "industry": industry, "start_date": dates[run[0]],
                    "end_date": dates[run[-1]], "months": len(run),
                    "right_censored": right_censored,
                    "exit_review_date": pd.NaT if right_censored else dates[run[-1] + 1],
                    "left_truncated": run[0] == 0,
                })
        for lag in (1, 3, 6, 12):
            for i in range(0, max(len(dates) - lag, 0)):
                cohort = sets[dates[i]]
                if not cohort:
                    continue
                retained = len(cohort & sets[dates[i + lag]])
                retention_rows.append({
                    "cohort_date": dates[i], "followup_date": dates[i + lag], "lag_reviews": lag,
                    "cohort_members": len(cohort), "retained_members": retained,
                    "retention_rate": retained / len(cohort),
                })
    turnover = pd.DataFrame(turnover_rows)
    spell_frame = pd.DataFrame(spells, columns=[
        "code", "industry", "start_date", "end_date", "months", "right_censored",
        "exit_review_date", "left_truncated",
    ])
    retention_detail = pd.DataFrame(retention_rows)
    if retention_detail.empty:
        retention = pd.DataFrame(columns=["lag_reviews", "cohorts", "cohort_members", "retained_members"])
    else:
        retention = retention_detail.groupby("lag_reviews", as_index=False).agg(
            cohorts=("cohort_date", "size"), cohort_members=("cohort_members", "sum"),
            retained_members=("retained_members", "sum"))
    retention = pd.DataFrame({"lag_reviews": [1, 3, 6, 12]}).merge(
        retention, on="lag_reviews", how="left", validate="one_to_one")
    count_columns = ["cohorts", "cohort_members", "retained_members"]
    retention[count_columns] = retention[count_columns].fillna(0).astype(int)
    retention["retention_rate"] = retention["retained_members"].div(
        retention["cohort_members"].where(retention["cohort_members"].gt(0)))
    appearances = pd.DataFrame(appearance_rows)
    summary = {
        "rebalances": int(len(dates)), "unique_codes": int(selected["code"].nunique()),
        "selected_mean": float(turnover["selected"].mean()) if len(turnover) else np.nan,
        "replacement_mean": float(turnover["replacement"].mean()) if len(turnover) else np.nan,
        "conditional_retention_mean": float(turnover["conditional_retention"].mean()) if len(turnover) else np.nan,
        "single_appearance_share": (float(appearances["appearances"].eq(1).mean())
                                    if not appearances.empty else np.nan),
        "longest_months_per_stock_median": (float(appearances["longest_consecutive_months"].median())
                                             if not appearances.empty else np.nan),
        "spell_count": int(len(spell_frame)),
        "spell_months_median": float(spell_frame["months"].median()) if len(spell_frame) else np.nan,
        "single_month_spell_share": (float(spell_frame["months"].eq(1).mean())
                                     if len(spell_frame) else np.nan),
        "right_censored_spells": int(spell_frame["right_censored"].sum()) if len(spell_frame) else 0,
    }
    for lag in (1, 3, 6, 12):
        value = retention.loc[retention["lag_reviews"].eq(lag), "retention_rate"]
        summary[f"retention_{lag}"] = float(value.iloc[0]) if len(value) else np.nan
    return {
        "summary": summary, "turnover": turnover, "spells": spell_frame,
        "appearances": appearances, "retention_detail": retention_detail, "retention": retention,
    }


def exit_reason_counts(reviews: pd.DataFrame, *, start: str | pd.Timestamp,
                       end: str | pd.Timestamp) -> pd.DataFrame:
    frame = reviews.loc[pd.to_datetime(reviews["review_date"]).between(start, end)].copy()
    frame = frame.loc[~frame["retained"].fillna(False).astype(bool)]
    if frame.empty:
        return pd.DataFrame(columns=["exit_reason", "exits", "unique_codes"])
    reasons = frame.assign(exit_reason=frame["exit_reasons"].str.split("|")).explode("exit_reason")
    reasons = reasons.loc[reasons["exit_reason"].ne("")]
    return reasons.groupby("exit_reason", as_index=False).agg(
        exits=("code", "size"), unique_codes=("code", "nunique")).sort_values(
        "exits", ascending=False, kind="stable").reset_index(drop=True)


def add_event_sequence(events: pd.DataFrame) -> pd.DataFrame:
    out = events.sort_values(["code", "signal_date", "entry_date"], kind="stable").copy()
    out["signal_year"] = pd.to_datetime(out["signal_date"]).dt.year
    out["code_event_seq"] = out.groupby("code").cumcount() + 1
    out["event_stage"] = np.where(out["code_event_seq"].eq(1), "first", "repeat")
    return out.sort_values(["signal_date", "code"], kind="stable").reset_index(drop=True)


def _event_metrics(frame: pd.DataFrame) -> dict:
    complete = frame.loc[frame["forward_ret_20"].notna()].copy()
    by_code = complete.groupby("code").agg(
        excess20=("excess_ret_20", "median"), continuation20=("continuation20", "mean"))
    return {
        "events": int(len(frame)), "unique_codes": int(frame["code"].nunique()),
        "complete20": int(len(complete)),
        "complete20_codes": int(complete["code"].nunique()),
        "ret20_median": float(complete["forward_ret_20"].median()) if len(complete) else np.nan,
        "excess20_mean": float(complete["excess_ret_20"].mean()) if len(complete) else np.nan,
        "excess20_median": float(complete["excess_ret_20"].median()) if len(complete) else np.nan,
        "continuation20_rate": (float(complete["continuation20"].astype(bool).mean())
                                if len(complete) else np.nan),
        "code_equal_excess20_median": float(by_code["excess20"].median()) if len(by_code) else np.nan,
        "code_equal_continuation20": float(by_code["continuation20"].mean()) if len(by_code) else np.nan,
    }


def repeat_event_study(events: pd.DataFrame) -> dict:
    events = add_event_sequence(events)
    complete = events.loc[events["forward_ret_20"].notna()].copy()
    stock_rows = []
    pair_rows = []
    for code, frame in events.groupby("code", sort=True):
        finished = frame.loc[frame["forward_ret_20"].notna()].sort_values("signal_date")
        first = finished.iloc[0] if len(finished) else None
        later = finished.iloc[1:]
        stock_rows.append({
            "code": code, "industry": frame["industry"].iloc[-1] if "industry" in frame else "",
            "events": len(frame), "complete20": len(finished),
            "complete60": int(frame["forward_ret_60"].notna().sum()),
            "signal_years": int(frame["signal_year"].nunique()),
            "complete20_years": int(finished["signal_year"].nunique()),
            "first_signal_date": frame["signal_date"].min(), "last_signal_date": frame["signal_date"].max(),
            "excess20_median": float(finished["excess_ret_20"].median()) if len(finished) else np.nan,
            "excess20_mean": float(finished["excess_ret_20"].mean()) if len(finished) else np.nan,
            "continuation20_rate": (float(finished["continuation20"].astype(bool).mean())
                                    if len(finished) else np.nan),
            "first_excess20": float(first["excess_ret_20"]) if first is not None else np.nan,
            "repeat_excess20_median": float(later["excess_ret_20"].median()) if len(later) else np.nan,
            "actual_positions": int(frame["actual_entry"].fillna(False).sum()) if "actual_entry" in frame else 0,
        })
        if len(finished) >= 4:
            split = len(finished) // 2
            early, late = finished.iloc[:split], finished.iloc[split:]
            early_excess = float(early["excess_ret_20"].median())
            late_excess = float(late["excess_ret_20"].median())
            pair_rows.append({
                "code": code, "complete20": len(finished), "early_n": len(early), "late_n": len(late),
                "early_start": early["signal_date"].min(), "early_end": early["signal_date"].max(),
                "late_start": late["signal_date"].min(), "late_end": late["signal_date"].max(),
                "early_excess20_median": early_excess, "late_excess20_median": late_excess,
                "early_continuation20": float(early["continuation20"].astype(bool).mean()),
                "late_continuation20": float(late["continuation20"].astype(bool).mean()),
                "same_excess_sign": bool(np.sign(early_excess) == np.sign(late_excess)),
            })
    stocks = pd.DataFrame(stock_rows)
    pairs = pd.DataFrame(pair_rows)
    ladder_rows = []
    for threshold in (1, 2, 3, 5):
        selected = stocks.loc[stocks["complete20"].ge(threshold)] if not stocks.empty else stocks
        codes = set(selected["code"]) if not selected.empty else set()
        cross_year = selected.loc[selected["complete20_years"].ge(2)] if not selected.empty else selected
        ladder_rows.append({
            "min_complete20_per_code": threshold, "codes": len(selected),
            "codes_cross_2_years": len(cross_year),
            "complete20_events": int(complete.loc[complete["code"].isin(codes)].shape[0]),
        })
    ladder = pd.DataFrame(ladder_rows)
    stage_rows = []
    for stage, frame in (("all", events), ("first", events.loc[events["event_stage"].eq("first")]),
                         ("repeat", events.loc[events["event_stage"].eq("repeat")])):
        stage_rows.append({"event_stage": stage, **_event_metrics(frame)})
    stages = pd.DataFrame(stage_rows)
    yearly_rows = []
    for year, frame in events.groupby("signal_year", sort=True):
        yearly_rows.append({"signal_year": int(year), **_event_metrics(frame)})
    yearly = pd.DataFrame(yearly_rows)
    if pairs.empty:
        repeatability = {
            "paired_codes": 0, "excess_spearman": np.nan, "same_excess_sign_rate": np.nan,
            "early_excess20_median": np.nan, "late_excess20_median": np.nan,
            "early_continuation20": np.nan, "late_continuation20": np.nan,
        }
    else:
        early_rank = pairs["early_excess20_median"].rank()
        late_rank = pairs["late_excess20_median"].rank()
        repeatability = {
            "paired_codes": int(len(pairs)),
            "excess_spearman": float(early_rank.corr(late_rank)),
            "same_excess_sign_rate": float(pairs["same_excess_sign"].mean()),
            "early_excess20_median": float(pairs["early_excess20_median"].median()),
            "late_excess20_median": float(pairs["late_excess20_median"].median()),
            "early_continuation20": float(pairs["early_continuation20"].mean()),
            "late_continuation20": float(pairs["late_continuation20"].mean()),
        }
    eligible_codes = stocks.loc[stocks["complete20"].ge(3) & stocks["complete20_years"].ge(2)]
    repeatability["codes_with_3_events_cross_2_years"] = int(len(eligible_codes))
    repeatability["sample_gate_30_codes"] = bool(len(eligible_codes) >= 30)
    return {
        "events": events, "stocks": stocks, "sample_ladder": ladder, "stages": stages,
        "yearly": yearly, "split_half": pairs, "summary": repeatability,
    }


def add_actual_trade_sequence(positions: pd.DataFrame) -> pd.DataFrame:
    out = positions.sort_values(["code", "entry_date", "position_id"], kind="stable").copy()
    out["actual_trade_seq"] = out.groupby("code").cumcount() + 1
    return out.sort_values(["entry_date", "position_id"], kind="stable").reset_index(drop=True)


__all__ = [
    "add_actual_trade_sequence", "add_event_sequence", "exit_reason_counts",
    "membership_diagnostics", "repeat_event_study",
]
