"""v2 组合与完整持仓指标。"""
from __future__ import annotations

import pandas as pd

from strategies.cn_a_sector_rotation.metrics import perf
from strategies.cn_a_uptrend.metrics import trade_stats


def position_stats(positions: pd.DataFrame) -> dict[str, float | int]:
    closed = positions.loc[positions["status"].eq("closed")] if not positions.empty else positions
    stats = trade_stats(closed) if not closed.empty else {
        "closed_trades": 0, "win_rate": float("nan"), "avg_net_ret": float("nan"),
        "median_net_ret": float("nan"), "profit_factor": float("nan"), "avg_holding_days": float("nan"),
    }
    closed_positions = stats.pop("closed_trades")
    return {**stats, "closed_positions": closed_positions}


def summarize_result(daily: pd.DataFrame, positions: pd.DataFrame) -> dict:
    return {**perf(daily), **position_stats(positions)}


__all__ = ["perf", "position_stats", "summarize_result"]
