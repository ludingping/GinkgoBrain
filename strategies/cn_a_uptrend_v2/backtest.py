"""v2 十槽位、每日补仓和三级部分退出回测；成交使用小数份额。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategies.cn_a_trend_base.costs import buy_cost, limit_down_open, limit_up_open, sell_cost
from .features import FeaturePanel, build_features

EPS = 1e-12
DAILY_COLS = ["ret_net", "ret_gross", "turnover", "cost", "n", "cash", "equity", "daily_pnl",
              "cash_value", "cost_value", "turnover_value"]
REDUCTION_COLS = [
    "position_id", "code", "signal_date", "entry_date", "entry_open", "entry_units", "entry_value",
    "entry_weight", "entry_cost", "exit_signal_date", "exit_signal_dates", "exit_date", "exit_open",
    "exit_units", "exit_fraction", "remaining_fraction", "exit_value", "exit_cost", "exit_reason",
    "exit_stages", "exit_stage", "exit_delay_days", "holding_days", "allocated_entry_value",
    "allocated_entry_cost", "gross_pnl", "net_pnl", "gross_ret", "net_ret",
]
POSITION_COLS = [
    "position_id", "code", "signal_date", "entry_date", "entry_open", "entry_units", "entry_value",
    "entry_weight", "entry_cost", "exit_date", "holding_days", "reductions", "exit_reasons",
    "remaining_units", "remaining_fraction", "total_exit_value", "total_exit_cost", "realized_net_pnl",
    "mark_date", "mark_close", "market_value", "unrealized_pnl", "net_pnl", "net_ret", "status",
]
SELECTION_COLS = ["signal_date", "code", "rank", "momentum", "bias", "status", "entry_date", "entry_open",
                  "entry_units", "entry_value", "entry_weight", "entry_cost", "note"]
SIGNAL_COLS = ["position_id", "code", "signal_date", "stage", "short_window", "long_window",
               "previous_short_ma", "previous_long_ma", "short_ma", "long_ma", "status",
               "execution_date", "delay_days"]


@dataclass(frozen=True)
class RuleParams:
    k: int = 10
    trend_n: int = 120
    slope_lookback: int = 20
    momentum_n: int = 120
    short_window: int = 5
    exit_windows: tuple[int, int, int] = (20, 60, 120)
    max_bias: float = 0.60
    initial_cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        if self.k < 1 or self.initial_cash <= 0 or self.max_bias < 0:
            raise ValueError("槽位、初始资金或乖离率参数无效")
        if min(self.trend_n, self.slope_lookback, self.momentum_n, self.short_window) < 1:
            raise ValueError("均线和动量窗口必须为正整数")
        if len(self.exit_windows) != 3 or tuple(sorted(set(self.exit_windows))) != self.exit_windows:
            raise ValueError("退出均线必须是三个递增且不重复的窗口")
        if min(self.exit_windows) <= self.short_window:
            raise ValueError("退出均线窗口必须大于短均线窗口")


@dataclass
class Position:
    position_id: str
    index: int
    code: str
    signal_date: pd.Timestamp
    entry_i: int
    entry_date: pd.Timestamp
    entry_open: float
    entry_units: float
    entry_value: float
    entry_weight: float
    entry_cost: float
    remaining_units: float
    triggered_stages: set[int] = field(default_factory=set)
    executed_stages: set[int] = field(default_factory=set)
    signal_records: dict[int, dict] = field(default_factory=dict)
    reductions: list[dict] = field(default_factory=list)


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    weights: pd.DataFrame
    reductions: pd.DataFrame
    positions: pd.DataFrame
    selections: pd.DataFrame
    exit_signals: pd.DataFrame
    overheated_exclusions: pd.DataFrame
    selection_stats: pd.DataFrame

    @property
    def open_positions(self) -> pd.DataFrame:
        return self.positions.loc[self.positions["status"].eq("open")].copy()


@dataclass(frozen=True)
class _DayMarket:
    open_px: np.ndarray
    close_ffill: np.ndarray
    valid_open: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    halted: np.ndarray


def _check_aligned(close: pd.DataFrame, frames: list[pd.DataFrame | None]) -> None:
    for frame in frames:
        if frame is not None and (not close.index.equals(frame.index) or not close.columns.equals(frame.columns)):
            raise ValueError("所有行情和特征宽表必须共享日期与股票列")


def _position_value(position: Position, price: float) -> float:
    return position.remaining_units * price


def _position_summary(position: Position, n_days: int, last_date: pd.Timestamp,
                      last_close: float) -> dict:
    sold_units = position.entry_units - position.remaining_units
    sold_fraction = sold_units / position.entry_units
    exit_value = sum(row["exit_value"] for row in position.reductions)
    exit_cost = sum(row["exit_cost"] for row in position.reductions)
    realized = sum(row["net_pnl"] for row in position.reductions)
    is_open = position.remaining_units > EPS
    market_value = _position_value(position, last_close) if is_open else 0.0
    unrealized = market_value - position.remaining_units / position.entry_units * (
        position.entry_value + position.entry_cost
    ) if is_open else 0.0
    last_exit_i = max((row["exit_i"] for row in position.reductions), default=position.entry_i)
    exit_dates = [row["exit_date"] for row in position.reductions]
    return {
        "position_id": position.position_id, "code": position.code, "signal_date": position.signal_date,
        "entry_date": position.entry_date, "entry_open": position.entry_open,
        "entry_units": position.entry_units, "entry_value": position.entry_value,
        "entry_weight": position.entry_weight, "entry_cost": position.entry_cost,
        "exit_date": pd.NaT if is_open else max(exit_dates),
        "holding_days": n_days - position.entry_i if is_open else last_exit_i - position.entry_i,
        "reductions": len(position.reductions),
        "exit_reasons": "|".join(dict.fromkeys(row["exit_reason"] for row in position.reductions)),
        "remaining_units": position.remaining_units, "remaining_fraction": 1.0 - sold_fraction,
        "total_exit_value": exit_value, "total_exit_cost": exit_cost, "realized_net_pnl": realized,
        "mark_date": last_date if is_open else pd.NaT, "mark_close": last_close if is_open else np.nan,
        "market_value": market_value, "unrealized_pnl": unrealized, "net_pnl": realized + unrealized,
        "net_ret": (realized + unrealized) / (position.entry_value + position.entry_cost),
        "status": "open" if is_open else "closed",
    }


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, params: RuleParams = RuleParams(), *,
                 suspension: pd.DataFrame | None = None, features: FeaturePanel | None = None,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    _check_aligned(close, [open_px, pre_close, mask, suspension])
    if features is None:
        features = build_features(
            close, mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
            momentum_n=params.momentum_n, short_window=params.short_window,
            exit_windows=params.exit_windows, max_bias=params.max_bias,
        )
    _check_aligned(close, [features.candidates, features.trend_candidates, features.momentum,
                           features.bias, features.overheated, features.short_ma,
                           *features.crosses.values(), *features.long_mas.values()])
    if set(features.crosses) != set(params.exit_windows) or set(features.long_mas) != set(params.exit_windows):
        raise ValueError("退出特征与参数中的三条均线不一致")

    start_i = int(close.index.searchsorted(pd.Timestamp(start))) if start is not None else 0
    if start_i >= len(close):
        raise ValueError("回测起点晚于最后一个交易日")
    sl = slice(start_i, None)
    idx = close.index[sl]
    codes = close.columns
    c_frame = close.iloc[sl]
    cf = c_frame.ffill().to_numpy(float)
    op = open_px.iloc[sl].to_numpy(float)
    lu = limit_up_open(open_px.iloc[sl], pre_close.iloc[sl]).fillna(False).to_numpy(bool)
    ld = limit_down_open(open_px.iloc[sl], pre_close.iloc[sl]).fillna(False).to_numpy(bool)
    halted = np.zeros(c_frame.shape, dtype=bool)
    if suspension is not None:
        halted = suspension.iloc[sl].fillna(1).ne(0).to_numpy(bool)
        lu |= halted
        ld |= halted
    candidates = features.candidates.iloc[sl].fillna(False).to_numpy(bool)
    trend_candidates = features.trend_candidates.iloc[sl].fillna(False).to_numpy(bool)
    momentum = features.momentum.iloc[sl].to_numpy(float)
    bias = features.bias.iloc[sl].to_numpy(float)
    overheated = features.overheated.iloc[sl].fillna(False).to_numpy(bool)
    crosses = {window: features.crosses[window].iloc[sl].fillna(False).to_numpy(bool)
               for window in params.exit_windows}
    short_ma = features.short_ma.iloc[sl].to_numpy(float)
    long_mas = {window: features.long_mas[window].iloc[sl].to_numpy(float) for window in params.exit_windows}

    n_days, n_codes = c_frame.shape
    cash = params.initial_cash
    held: dict[int, Position] = {}
    all_positions: list[Position] = []
    pending_entries: list[dict] = []
    reductions: list[dict] = []
    selections: list[dict] = []
    exclusion_rows: list[dict] = []
    selection_stats: list[dict] = []
    weights = np.zeros((n_days, n_codes))
    daily_rows: list[list[float]] = []

    for t in range(n_days):
        previous_close = cf[t - 1] if t > 0 else cf[t]
        valid_open = np.isfinite(op[t]) & (op[t] > 0) & np.isfinite(previous_close) & (previous_close > 0)
        market = _DayMarket(op[t], cf[t], valid_open, lu[t], ld[t], halted[t])
        previous_equity = cash + sum(
            _position_value(position, previous_close[i]) for i, position in held.items()
        ) if t > 0 else params.initial_cash
        cost_value = 0.0
        turnover_value = 0.0

        if t > 0:
            open_prices = np.where(market.valid_open, market.open_px, previous_close)
            port_open = cash + sum(_position_value(position, open_prices[i]) for i, position in held.items())

            for i, position in list(held.items()):
                new_stages = position.triggered_stages - position.executed_stages
                if not new_stages:
                    continue
                target_sold = (position.entry_units if 3 in position.triggered_stages
                               else position.entry_units * len(position.triggered_stages) / 3.0)
                due_units = min(position.remaining_units, max(0.0, target_sold - (
                    position.entry_units - position.remaining_units
                )))
                if due_units <= EPS:
                    continue
                if not market.valid_open[i] or market.limit_down[i]:
                    continue
                exit_value = due_units * market.open_px[i]
                exit_cost = exit_value * sell_cost(idx[t])
                exit_fraction = due_units / position.entry_units
                allocated_value = position.entry_value * exit_fraction
                allocated_cost = position.entry_cost * exit_fraction
                gross_pnl = exit_value - allocated_value
                net_pnl = gross_pnl - allocated_cost - exit_cost
                ordered_stages = sorted(new_stages)
                reasons = [f"sma{params.short_window}_x_sma{params.exit_windows[stage - 1]}"
                           for stage in ordered_stages]
                signal_dates = [position.signal_records[stage]["signal_date"] for stage in ordered_stages]
                position.remaining_units -= due_units
                if position.remaining_units <= EPS:
                    position.remaining_units = 0.0
                cash += exit_value - exit_cost
                cost_value += exit_cost
                turnover_value += exit_value
                row = {
                    "position_id": position.position_id, "code": position.code,
                    "signal_date": position.signal_date, "entry_date": position.entry_date,
                    "entry_open": position.entry_open, "entry_units": position.entry_units,
                    "entry_value": position.entry_value, "entry_weight": position.entry_weight,
                    "entry_cost": position.entry_cost, "exit_signal_date": min(signal_dates),
                    "exit_signal_dates": "|".join(str(pd.Timestamp(value).date()) for value in signal_dates),
                    "exit_date": idx[t], "exit_open": market.open_px[i], "exit_units": due_units,
                    "exit_fraction": exit_fraction,
                    "remaining_fraction": position.remaining_units / position.entry_units,
                    "exit_value": exit_value, "exit_cost": exit_cost, "exit_reason": "|".join(reasons),
                    "exit_stages": "|".join(str(stage) for stage in ordered_stages),
                    "exit_stage": max(ordered_stages), "exit_delay_days": t - idx.get_loc(min(signal_dates)) - 1,
                    "holding_days": t - position.entry_i, "allocated_entry_value": allocated_value,
                    "allocated_entry_cost": allocated_cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
                    "gross_ret": market.open_px[i] / position.entry_open - 1.0,
                    "net_ret": net_pnl / (allocated_value + allocated_cost), "exit_i": t,
                }
                position.reductions.append(row)
                reductions.append(row)
                position.executed_stages.update(new_stages)
                for stage in ordered_stages:
                    signal = position.signal_records[stage]
                    signal.update(status="filled", execution_date=idx[t],
                                  delay_days=t - idx.get_loc(signal["signal_date"]) - 1)
                if position.remaining_units <= EPS:
                    del held[i]

            available_slots = max(params.k - len(held), 0)
            buy_orders = [order for order in pending_entries if order["index"] not in held]
            desired = min(port_open / params.k, cash / (1.0 + buy_cost())) if buy_orders else 0.0
            total_desired = desired * min(len(buy_orders), available_slots)
            scale = min(1.0, cash / (total_desired * (1.0 + buy_cost()))) if total_desired > EPS else 0.0
            bought = 0
            for order in pending_entries:
                i = order["index"]
                if i in held:
                    order.update(status="skipped", note="already_held")
                elif bought >= available_slots:
                    order.update(status="skipped", note="no_slot_exit_blocked")
                elif not market.valid_open[i] or market.limit_up[i]:
                    note = "suspension" if market.halted[i] else "missing_open" if not market.valid_open[i] else "limit_up"
                    order.update(status="skipped", note=note)
                elif desired * scale <= EPS:
                    order.update(status="skipped", note="insufficient_cash")
                else:
                    amount = desired * scale
                    fee = amount * buy_cost()
                    units = amount / market.open_px[i]
                    position_id = f"P{len(all_positions) + 1:06d}"
                    position = Position(
                        position_id, i, codes[i], order["signal_date"], t, idx[t], market.open_px[i], units,
                        amount, amount / port_open, fee, units,
                    )
                    held[i] = position
                    all_positions.append(position)
                    cash -= amount + fee
                    cost_value += fee
                    turnover_value += amount
                    bought += 1
                    order.update(status="filled", entry_date=idx[t], entry_open=market.open_px[i],
                                 entry_units=units, entry_value=amount, entry_weight=amount / port_open,
                                 entry_cost=fee, note="")
            pending_entries = []

        cash = max(cash, 0.0) if abs(cash) <= EPS else cash
        equity = cash + sum(_position_value(position, market.close_ffill[i]) for i, position in held.items())
        if not np.isfinite(equity) or equity <= 0:
            raise RuntimeError(f"组合净值非正数或无效: {idx[t]}")
        daily_rows.append([
            equity / previous_equity - 1.0, (equity + cost_value) / previous_equity - 1.0,
            turnover_value / previous_equity, cost_value / previous_equity, len(held), cash / equity,
            equity, equity - previous_equity, cash, cost_value, turnover_value,
        ])
        for i, position in held.items():
            weights[t, i] = _position_value(position, market.close_ffill[i]) / equity

        for i, position in held.items():
            for stage, window in enumerate(params.exit_windows, start=1):
                if stage in position.triggered_stages or not crosses[window][t, i]:
                    continue
                position.triggered_stages.add(stage)
                record = {
                    "position_id": position.position_id, "code": position.code, "signal_date": idx[t],
                    "stage": stage, "short_window": params.short_window, "long_window": window,
                    "previous_short_ma": short_ma[t - 1, i] if t > 0 else np.nan,
                    "previous_long_ma": long_mas[window][t - 1, i] if t > 0 else np.nan,
                    "short_ma": short_ma[t, i], "long_ma": long_mas[window][t, i],
                    "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                }
                position.signal_records[stage] = record

        held_mask = np.zeros(n_codes, dtype=bool)
        held_mask[list(held)] = True
        base_pool = trend_candidates[t] & ~held_mask & np.isfinite(momentum[t])
        eligible_pool = candidates[t] & ~held_mask & np.isfinite(momentum[t])
        base_order = np.flatnonzero(base_pool)
        base_order = base_order[np.argsort(-momentum[t, base_order], kind="stable")]
        eligible_order = np.flatnonzero(eligible_pool)
        eligible_order = eligible_order[np.argsort(-momentum[t, eligible_order], kind="stable")]
        clearing = sum(3 in position.triggered_stages - position.executed_stages for position in held.values())
        free_slots = max(params.k - len(held) + clearing, 0)
        chosen = eligible_order[:free_slots]
        eligible_ranks = {int(i): rank for rank, i in enumerate(eligible_order, start=1)}
        base_ranks = {int(i): rank for rank, i in enumerate(base_order, start=1)}
        for i in base_order:
            if overheated[t, i]:
                exclusion_rows.append({
                    "signal_date": idx[t], "code": codes[i], "base_rank": base_ranks[int(i)],
                    "momentum": momentum[t, i], "bias": bias[t, i], "reason": "overheated",
                })
        pending_entries = []
        for i in chosen:
            order = {
                "signal_date": idx[t], "code": codes[i], "rank": eligible_ranks[int(i)],
                "momentum": momentum[t, i], "bias": bias[t, i], "status": "pending",
                "entry_date": pd.NaT, "entry_open": np.nan, "entry_units": np.nan,
                "entry_value": np.nan, "entry_weight": np.nan, "entry_cost": np.nan,
                "note": "", "index": int(i),
            }
            selections.append(order)
            pending_entries.append(order)
        selection_stats.append({
            "signal_date": idx[t], "held_positions": len(held), "planned_clearing": clearing,
            "free_slots": free_slots, "base_candidates": len(base_order),
            "overheated_excluded": int((base_pool & overheated[t]).sum()),
            "eligible_candidates": len(eligible_order), "selected": len(chosen),
        })

    for order in pending_entries:
        order.update(status="skipped", note="end_of_data")
    last_close = cf[-1]
    position_rows = [_position_summary(position, n_days, idx[-1], last_close[position.index])
                     for position in all_positions]
    exit_signal_rows = [record for position in all_positions for _, record in sorted(position.signal_records.items())]
    reductions_frame = pd.DataFrame(reductions)
    if "exit_i" in reductions_frame:
        reductions_frame = reductions_frame.drop(columns="exit_i")
    reductions_frame = reductions_frame.reindex(columns=REDUCTION_COLS)
    selections_frame = pd.DataFrame(selections).drop(columns="index", errors="ignore").reindex(columns=SELECTION_COLS)
    for frame, columns in ((selections_frame, ["signal_date", "entry_date"]),
                           (reductions_frame, ["signal_date", "entry_date", "exit_signal_date", "exit_date"])):
        for column in columns:
            frame[column] = pd.to_datetime(frame[column])
    return BacktestResult(
        pd.DataFrame(daily_rows, index=idx, columns=DAILY_COLS),
        pd.DataFrame(weights, index=idx, columns=codes),
        reductions_frame,
        pd.DataFrame(position_rows).reindex(columns=POSITION_COLS),
        selections_frame,
        pd.DataFrame(exit_signal_rows).reindex(columns=SIGNAL_COLS),
        pd.DataFrame(exclusion_rows).reindex(
            columns=["signal_date", "code", "base_rank", "momentum", "bias", "reason"]),
        pd.DataFrame(selection_stats),
    )


__all__ = ["EPS", "DAILY_COLS", "REDUCTION_COLS", "POSITION_COLS", "SELECTION_COLS", "SIGNAL_COLS",
           "RuleParams", "BacktestResult", "run_backtest"]
