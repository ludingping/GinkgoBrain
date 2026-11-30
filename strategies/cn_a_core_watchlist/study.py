"""核心池候选的收盘路径标签与通用事件统计。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend_v3.continuation_study import summarize_event_frame


def add_path_labels(events: pd.DataFrame, close: pd.DataFrame, *, horizon: int = 20,
                    barrier: float = 0.05) -> pd.DataFrame:
    if horizon < 1 or not 0 < barrier < 1:
        raise ValueError("路径期限或屏障比例无效")
    out = events.copy()
    if out.empty:
        out["path_complete20"] = pd.Series(dtype=bool)
        out["first_up20_date"] = pd.Series(dtype="datetime64[ns]")
        out["first_down20_date"] = pd.Series(dtype="datetime64[ns]")
        out["path_outcome20"] = pd.Series(dtype=object)
        out["path_success20"] = pd.Series(dtype="boolean")
        return out
    required = {"signal_i", "code_i", "entry_open"}
    if required - set(out.columns):
        raise ValueError(f"路径事件缺少字段: {sorted(required - set(out.columns))}")
    complete = np.zeros(len(out), dtype=bool)
    first_up: list[pd.Timestamp | pd.NaT] = []
    first_down: list[pd.Timestamp | pd.NaT] = []
    outcomes: list[str | pd.NA] = []
    close_values = close.to_numpy(float)
    for row_i, row in enumerate(out.itertuples()):
        signal_i, code_i = int(row.signal_i), int(row.code_i)
        entry_i, end_i = signal_i + 1, signal_i + horizon
        up_date = down_date = pd.NaT
        outcome = pd.NA
        if end_i < len(close):
            entry = float(row.entry_open)
            path = close_values[entry_i:end_i + 1, code_i]
            if np.isfinite(entry) and entry > 0 and np.isfinite(path[-1]) and path[-1] > 0:
                complete[row_i] = True
                up_hits = np.flatnonzero(np.isfinite(path) & (path >= entry * (1.0 + barrier)))
                down_hits = np.flatnonzero(np.isfinite(path) & (path <= entry * (1.0 - barrier)))
                up_i = int(up_hits[0]) if len(up_hits) else None
                down_i = int(down_hits[0]) if len(down_hits) else None
                if up_i is not None:
                    up_date = close.index[entry_i + up_i]
                if down_i is not None:
                    down_date = close.index[entry_i + down_i]
                if up_i is not None and (down_i is None or up_i < down_i):
                    outcome = "up_first"
                elif down_i is not None and (up_i is None or down_i < up_i):
                    outcome = "down_first"
                else:
                    outcome = "neither"
        first_up.append(up_date)
        first_down.append(down_date)
        outcomes.append(outcome)
    out["path_complete20"] = complete
    out["first_up20_date"] = pd.to_datetime(first_up)
    out["first_down20_date"] = pd.to_datetime(first_down)
    out["path_outcome20"] = pd.Series(outcomes, index=out.index, dtype=object)
    success = out["path_outcome20"].eq("up_first")
    out["path_success20"] = success.astype("boolean").where(out["path_complete20"])
    return out


def _summary(events: pd.DataFrame) -> dict:
    actual = events["actual_entry"] if "actual_entry" in events else pd.Series(False, index=events.index)
    prepared = events.assign(actual_v3_entry=actual.fillna(False).astype(bool))
    if "entry_gap" not in prepared:
        prepared["entry_gap"] = np.nan
    values = summarize_event_frame(prepared)
    values["actual_entries"] = values.pop("actual_v3_entries")
    values["unique_codes"] = int(events["code"].nunique())
    path = events.loc[events["path_complete20"].fillna(False), "path_outcome20"]
    values["path_complete20"] = int(len(path))
    for outcome in ("up_first", "down_first", "neither"):
        values[f"path_{outcome}_count"] = int(path.eq(outcome).sum())
        values[f"path_{outcome}_rate"] = float(path.eq(outcome).mean()) if len(path) else float("nan")
    return values


def summarize_events(events: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    if group is None:
        return pd.DataFrame([{"group": "all", **_summary(events)}]) if not events.empty else pd.DataFrame(
            [{"group": "all", "events": 0, "complete20": 0}])
    rows = []
    for value, frame in events.groupby(group, dropna=False, sort=False, observed=True):
        rows.append({group: value, **_summary(frame)})
    return pd.DataFrame(rows)


__all__ = ["add_path_labels", "summarize_events"]
