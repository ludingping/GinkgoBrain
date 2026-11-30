"""退出臂的组合与逐笔评价。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.cn_a_sector_rotation.metrics import perf

TURNOVER_MAX = 12.0


def trade_stats(trades: pd.DataFrame) -> dict[str, float | int]:
    closed = trades.dropna(subset=["exit_date"])
    if closed.empty:
        return {"closed_trades": 0, "win_rate": float("nan"), "avg_net_ret": float("nan"),
                "median_net_ret": float("nan"), "profit_factor": float("nan"),
                "avg_holding_days": float("nan")}
    net = closed["net_ret"].astype(float)
    gains = float(net[net > 0].sum())
    losses = float(-net[net < 0].sum())
    return {
        "closed_trades": int(len(closed)),
        "win_rate": float((net > 0).mean()),
        "avg_net_ret": float(net.mean()),
        "median_net_ret": float(net.median()),
        "profit_factor": gains / losses if losses > 0 else float("inf") if gains > 0 else float("nan"),
        "avg_holding_days": float(closed["holding_days"].mean()),
    }


def exit_acceptance(metrics: dict, baseline: dict) -> str:
    if baseline["total_return"] > 0:
        return_ok = metrics["total_return"] >= 0.8 * baseline["total_return"]
    else:
        return_ok = metrics["total_return"] > baseline["total_return"]
    checks = {
        "mdd": abs(metrics["max_drawdown"]) <= abs(baseline["max_drawdown"]) + 1e-12,
        "return": return_ok,
        "calmar": metrics["calmar"] > baseline["calmar"],
        "turnover": metrics["turnover_yr"] <= TURNOVER_MAX,
    }
    return "PASS" if all(checks.values()) else "FAIL(" + ",".join(k for k, ok in checks.items() if not ok) + ")"


def summarize_result(daily: pd.DataFrame, trades: pd.DataFrame) -> dict:
    return {**perf(daily), **trade_stats(trades)}


__all__ = ["TURNOVER_MAX", "perf", "trade_stats", "exit_acceptance", "summarize_result", "np"]
