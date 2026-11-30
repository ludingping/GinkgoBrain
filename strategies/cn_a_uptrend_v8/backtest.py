"""v8 脉冲突破回测：十槽位、行业上限、T+1 开盘和任一条件全部退出。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.cn_a_trend_base.costs import buy_cost, limit_down_open, limit_up_open, sell_cost
from strategies.cn_a_uptrend_v2.backtest import (
    DAILY_COLS,
    EPS,
    Position,
    _check_aligned,
    _DayMarket,
    _position_summary,
    _position_value,
)
from strategies.cn_a_uptrend_v3.backtest import POSITION_COLS, REDUCTION_COLS
from strategies.cn_a_uptrend_v3.backtest import SIGNAL_COLS as V3_SIGNAL_COLS
from .features import FeaturePanel, build_features

SELECTION_COLS = [
    "signal_date", "code", "industry", "rank", "r5", "industry_r5", "excess5", "signal_close",
    "previous_high20", "sma20", "amount", "amount_ma20", "amount_ratio", "status", "entry_date",
    "entry_open", "entry_gap", "entry_units", "entry_value", "entry_weight", "entry_cost", "note",
]
PULSE_EXCLUSION_COLS = [
    "signal_date", "code", "industry", "r5", "industry_r5", "excess5", "previous_high20", "sma20",
    "prior_breakouts5", "amount", "amount_ma20", "amount_ratio", "reason",
]
INDUSTRY_EXCLUSION_COLS = [
    "signal_date", "code", "industry", "rank", "r5", "industry_r5", "excess5", "reason",
]
SIGNAL_COLS = [*V3_SIGNAL_COLS, "close_price", "previous_low3", "holding_days", "exit_reason"]


@dataclass(frozen=True)
class RuleParams:
    k: int = 10
    max_per_industry: int = 2
    initial_cash: float = 1_000_000.0
    breakout_window: int = 20
    first_breakout_lookback: int = 5
    momentum_window: int = 5
    min_excess5: float = 0.05
    amount_window: int = 20
    min_amount_ratio: float = 1.5
    entry_sma_window: int = 20
    max_entry_gap: float = 0.03
    ema_fast: int = 3
    ema_slow: int = 8
    structure_window: int = 3
    max_holding_days: int = 5

    def __post_init__(self) -> None:
        if self.k < 1 or not 1 <= self.max_per_industry <= self.k or self.initial_cash <= 0:
            raise ValueError("槽位、行业上限或初始资金无效")
        if min(self.breakout_window, self.momentum_window, self.amount_window,
               self.entry_sma_window, self.structure_window) < 2:
            raise ValueError("突破、动量、成交额、SMA 和价格结构窗口必须至少为 2")
        if self.first_breakout_lookback < 1 or not 0 < self.ema_fast < self.ema_slow:
            raise ValueError("首次突破回看或 EMA 窗口无效")
        if self.min_excess5 < 0 or self.min_amount_ratio <= 0 or not 0 <= self.max_entry_gap:
            raise ValueError("相对强度、成交额放大倍数或开盘跳空上限无效")
        if self.max_holding_days < 1:
            raise ValueError("最长持仓交易日必须至少为 1")


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    weights: pd.DataFrame
    reductions: pd.DataFrame
    positions: pd.DataFrame
    selections: pd.DataFrame
    exit_signals: pd.DataFrame
    pulse_exclusions: pd.DataFrame
    industry_exclusions: pd.DataFrame
    selection_stats: pd.DataFrame
    industry_weights: pd.DataFrame
    industry_counts: pd.DataFrame

    @property
    def open_positions(self) -> pd.DataFrame:
        return self.positions.loc[self.positions["status"].eq("open")].copy()


def _pulse_reason(r5: float, industry_r5: float, excess5: float, sma20: float, close_price: float,
                  prior_breakouts5: float, amount_ratio: float, params: RuleParams) -> str:
    reasons = []
    if not np.isfinite(prior_breakouts5):
        reasons.append("insufficient_breakout_history")
    elif prior_breakouts5 > 0:
        reasons.append("repeat_breakout")
    if not np.isfinite(sma20):
        reasons.append("insufficient_sma20_history")
    elif close_price <= sma20:
        reasons.append("below_sma20")
    if not np.isfinite(r5):
        reasons.append("insufficient_r5_history")
    elif r5 <= 0:
        reasons.append("nonpositive_r5")
    if not np.isfinite(industry_r5) or not np.isfinite(excess5):
        reasons.append("missing_industry_r5")
    elif excess5 < params.min_excess5:
        reasons.append("weak_relative_strength")
    if not np.isfinite(amount_ratio):
        reasons.append("insufficient_amount_history")
    elif amount_ratio < params.min_amount_ratio:
        reasons.append("low_amount_ratio")
    return "|".join(reasons) or "not_pulse_candidate"


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, amount: pd.DataFrame, industry: pd.Series,
                 params: RuleParams = RuleParams(), *, suspension: pd.DataFrame | None = None,
                 features: FeaturePanel | None = None, start: str | pd.Timestamp | None = None) -> BacktestResult:
    _check_aligned(close, [open_px, pre_close, mask, amount, suspension])
    if industry.index.duplicated().any():
        raise ValueError("行业映射的股票代码必须唯一")
    industry_values = industry.reindex(close.columns).fillna("").astype(str)
    if features is None:
        features = build_features(
            close, mask, amount, industry, breakout_window=params.breakout_window,
            first_breakout_lookback=params.first_breakout_lookback, momentum_window=params.momentum_window,
            min_excess5=params.min_excess5, amount_window=params.amount_window,
            min_amount_ratio=params.min_amount_ratio, entry_sma_window=params.entry_sma_window,
            ema_fast=params.ema_fast, ema_slow=params.ema_slow, structure_window=params.structure_window,
        )
    _check_aligned(close, [
        features.sma20, features.previous_high20, features.breakout, features.prior_breakouts5,
        features.first_breakout, features.r5, features.industry_r5, features.excess5, features.amount_ma20,
        features.amount_ratio, features.candidates, features.ema3, features.ema8, features.ema_cross,
        features.previous_low3, features.structure_exit,
    ])
    start_i = int(close.index.searchsorted(pd.Timestamp(start))) if start is not None else 0
    if start_i >= len(close):
        raise ValueError("回测起点晚于最后一个交易日")
    sl = slice(start_i, None)
    idx = close.index[sl]
    codes = close.columns
    c_frame = close.iloc[sl]
    raw_close = c_frame.to_numpy(float)
    cf = c_frame.ffill().to_numpy(float)
    op = open_px.iloc[sl].to_numpy(float)
    amounts = amount.iloc[sl].to_numpy(float)
    lu = limit_up_open(open_px.iloc[sl], pre_close.iloc[sl]).fillna(False).to_numpy(bool)
    ld = limit_down_open(open_px.iloc[sl], pre_close.iloc[sl]).fillna(False).to_numpy(bool)
    halted = np.zeros(c_frame.shape, dtype=bool)
    if suspension is not None:
        halted = suspension.iloc[sl].fillna(1).ne(0).to_numpy(bool)
        lu |= halted
        ld |= halted
    universe = mask.iloc[sl].fillna(False).to_numpy(bool)
    candidates = features.candidates.iloc[sl].fillna(False).to_numpy(bool)
    breakout = features.breakout.iloc[sl].fillna(False).to_numpy(bool)
    prior_breakouts5 = features.prior_breakouts5.iloc[sl].to_numpy(float)
    r5 = features.r5.iloc[sl].to_numpy(float)
    industry_r5 = features.industry_r5.iloc[sl].to_numpy(float)
    excess5 = features.excess5.iloc[sl].to_numpy(float)
    sma20 = features.sma20.iloc[sl].to_numpy(float)
    previous_high20 = features.previous_high20.iloc[sl].to_numpy(float)
    amount_ma20 = features.amount_ma20.iloc[sl].to_numpy(float)
    amount_ratio = features.amount_ratio.iloc[sl].to_numpy(float)
    ema3 = features.ema3.iloc[sl].to_numpy(float)
    ema8 = features.ema8.iloc[sl].to_numpy(float)
    ema_cross = features.ema_cross.iloc[sl].fillna(False).to_numpy(bool)
    previous_low3 = features.previous_low3.iloc[sl].to_numpy(float)
    structure_exit = features.structure_exit.iloc[sl].fillna(False).to_numpy(bool)

    n_days, n_codes = c_frame.shape
    cash = params.initial_cash
    held: dict[int, Position] = {}
    all_positions: list[Position] = []
    pending_entries: list[dict] = []
    reductions: list[dict] = []
    selections: list[dict] = []
    pulse_rows: list[dict] = []
    industry_rows: list[dict] = []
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
                if 1 not in position.triggered_stages - position.executed_stages:
                    continue
                if not market.valid_open[i] or market.limit_down[i]:
                    continue
                signal = position.signal_records[1]
                due_units = position.remaining_units
                exit_value = due_units * market.open_px[i]
                exit_cost = exit_value * sell_cost(idx[t])
                allocated_value = position.entry_value * due_units / position.entry_units
                allocated_cost = position.entry_cost * due_units / position.entry_units
                gross_pnl = exit_value - allocated_value
                net_pnl = gross_pnl - allocated_cost - exit_cost
                position.remaining_units = 0.0
                cash += exit_value - exit_cost
                cost_value += exit_cost
                turnover_value += exit_value
                row = {
                    "position_id": position.position_id, "code": codes[i], "industry": industry_values.iloc[i],
                    "signal_date": position.signal_date, "entry_date": position.entry_date,
                    "entry_open": position.entry_open, "entry_units": position.entry_units,
                    "entry_value": position.entry_value, "entry_weight": position.entry_weight,
                    "entry_cost": position.entry_cost, "exit_signal_date": signal["signal_date"],
                    "exit_signal_dates": str(pd.Timestamp(signal["signal_date"]).date()), "exit_date": idx[t],
                    "exit_open": market.open_px[i], "exit_units": due_units, "exit_fraction": 1.0,
                    "remaining_fraction": 0.0, "exit_value": exit_value, "exit_cost": exit_cost,
                    "exit_reason": signal["exit_reason"], "exit_stages": "1", "exit_stage": 1,
                    "exit_delay_days": t - idx.get_loc(signal["signal_date"]) - 1,
                    "holding_days": t - position.entry_i, "allocated_entry_value": allocated_value,
                    "allocated_entry_cost": allocated_cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
                    "gross_ret": market.open_px[i] / position.entry_open - 1.0,
                    "net_ret": net_pnl / (allocated_value + allocated_cost), "exit_i": t,
                }
                position.reductions.append(row)
                reductions.append(row)
                position.executed_stages.add(1)
                signal.update(status="filled", execution_date=idx[t],
                              delay_days=t - idx.get_loc(signal["signal_date"]) - 1)
                del held[i]

            available_slots = max(params.k - len(held), 0)
            buy_orders = [order for order in pending_entries if order["index"] not in held]
            desired = min(port_open / params.k, cash / (1.0 + buy_cost())) if buy_orders else 0.0
            total_desired = desired * min(len(buy_orders), available_slots)
            scale = min(1.0, cash / (total_desired * (1.0 + buy_cost()))) if total_desired > EPS else 0.0
            bought = 0
            held_industries = Counter(industry_values.iloc[position.index] for position in held.values())
            for order in pending_entries:
                i = order["index"]
                order_industry = industry_values.iloc[i]
                if market.valid_open[i]:
                    order.update(entry_date=idx[t], entry_open=market.open_px[i],
                                 entry_gap=market.open_px[i] / order["signal_close"] - 1.0)
                if i in held:
                    order.update(status="skipped", note="already_held")
                elif bought >= available_slots:
                    order.update(status="skipped", note="no_slot_exit_blocked")
                elif held_industries[order_industry] >= params.max_per_industry:
                    order.update(status="skipped", note="industry_cap_exit_blocked")
                elif not market.valid_open[i] or market.limit_up[i]:
                    note = "suspension" if market.halted[i] else "missing_open" if not market.valid_open[i] else "limit_up"
                    order.update(status="skipped", note=note)
                elif order["entry_gap"] > params.max_entry_gap:
                    order.update(status="skipped", note="gap_up")
                elif desired * scale <= EPS:
                    order.update(status="skipped", note="insufficient_cash")
                else:
                    value = desired * scale
                    fee = value * buy_cost()
                    units = value / market.open_px[i]
                    position_id = f"P{len(all_positions) + 1:06d}"
                    position = Position(
                        position_id, i, codes[i], order["signal_date"], t, idx[t], market.open_px[i], units,
                        value, value / port_open, fee, units,
                    )
                    held[i] = position
                    all_positions.append(position)
                    held_industries[order_industry] += 1
                    cash -= value + fee
                    cost_value += fee
                    turnover_value += value
                    bought += 1
                    order.update(status="filled", entry_units=units, entry_value=value,
                                 entry_weight=value / port_open, entry_cost=fee, note="")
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
            if 1 in position.triggered_stages:
                continue
            holding_days = t - position.entry_i
            reasons = []
            if ema_cross[t, i]:
                reasons.append("ema3_x_ema8")
            if structure_exit[t, i]:
                reasons.append("close_below_prev3_low")
            if holding_days >= params.max_holding_days - 1:
                reasons.append("time_exit_5d")
            if not reasons:
                continue
            position.triggered_stages.add(1)
            position.signal_records[1] = {
                "position_id": position.position_id, "code": codes[i], "industry": industry_values.iloc[i],
                "signal_date": idx[t], "stage": 1, "signal_type": "pulse_exit",
                "reference_price": position.entry_open, "trigger_price": np.nan,
                "short_window": params.ema_fast, "long_window": params.ema_slow,
                "previous_short_ma": ema3[t - 1, i] if t > 0 else np.nan,
                "previous_long_ma": ema8[t - 1, i] if t > 0 else np.nan,
                "short_ma": ema3[t, i], "long_ma": ema8[t, i], "status": "pending",
                "execution_date": pd.NaT, "delay_days": np.nan, "close_price": raw_close[t, i],
                "previous_low3": previous_low3[t, i], "holding_days": holding_days,
                "exit_reason": "|".join(reasons),
            }

        held_mask = np.zeros(n_codes, dtype=bool)
        held_mask[list(held)] = True
        base_pool = universe[t] & ~held_mask & industry_values.ne("").to_numpy(bool)
        breakout_pool = base_pool & breakout[t]
        eligible_pool = base_pool & candidates[t] & np.isfinite(excess5[t])
        base_order = np.flatnonzero(breakout_pool)
        base_rank_values = np.nan_to_num(r5[t, base_order], nan=-np.inf)
        base_order = base_order[np.argsort(-base_rank_values, kind="stable")]
        base_ranks = {int(i): rank for rank, i in enumerate(base_order, start=1)}
        eligible_order = np.flatnonzero(eligible_pool)
        eligible_order = eligible_order[np.argsort(-excess5[t, eligible_order], kind="stable")]
        eligible_ranks = {int(i): rank for rank, i in enumerate(eligible_order, start=1)}
        pulse_pool = breakout_pool & ~eligible_pool
        for i in np.flatnonzero(pulse_pool):
            reason = _pulse_reason(
                r5[t, i], industry_r5[t, i], excess5[t, i], sma20[t, i], raw_close[t, i],
                prior_breakouts5[t, i], amount_ratio[t, i], params,
            )
            pulse_rows.append({
                "signal_date": idx[t], "code": codes[i], "industry": industry_values.iloc[i],
                "r5": r5[t, i], "industry_r5": industry_r5[t, i], "excess5": excess5[t, i],
                "previous_high20": previous_high20[t, i], "sma20": sma20[t, i],
                "prior_breakouts5": prior_breakouts5[t, i], "amount": amounts[t, i],
                "amount_ma20": amount_ma20[t, i], "amount_ratio": amount_ratio[t, i], "reason": reason,
            })

        clearing = sum(
            1 in position.triggered_stages - position.executed_stages for position in held.values()
        )
        free_slots = max(params.k - len(held) + clearing, 0)
        projected_industries = Counter(
            industry_values.iloc[position.index] for position in held.values()
            if 1 not in position.triggered_stages - position.executed_stages
        )
        chosen: list[int] = []
        industry_cap_excluded = 0
        if free_slots:
            for i in eligible_order:
                if len(chosen) >= free_slots:
                    break
                name = industry_values.iloc[i]
                if projected_industries[name] >= params.max_per_industry:
                    industry_cap_excluded += 1
                    industry_rows.append({
                        "signal_date": idx[t], "code": codes[i], "industry": name,
                        "rank": eligible_ranks[int(i)], "r5": r5[t, i], "industry_r5": industry_r5[t, i],
                        "excess5": excess5[t, i], "reason": "industry_cap",
                    })
                    continue
                chosen.append(int(i))
                projected_industries[name] += 1

        pending_entries = []
        for i in chosen:
            order = {
                "signal_date": idx[t], "code": codes[i], "industry": industry_values.iloc[i],
                "rank": eligible_ranks[int(i)], "r5": r5[t, i], "industry_r5": industry_r5[t, i],
                "excess5": excess5[t, i], "signal_close": raw_close[t, i],
                "previous_high20": previous_high20[t, i], "sma20": sma20[t, i], "amount": amounts[t, i],
                "amount_ma20": amount_ma20[t, i], "amount_ratio": amount_ratio[t, i], "status": "pending",
                "entry_date": pd.NaT, "entry_open": np.nan, "entry_gap": np.nan, "entry_units": np.nan,
                "entry_value": np.nan, "entry_weight": np.nan, "entry_cost": np.nan,
                "note": "", "index": int(i),
            }
            selections.append(order)
            pending_entries.append(order)
        selection_stats.append({
            "signal_date": idx[t], "held_positions": len(held), "planned_clearing": clearing,
            "free_slots": free_slots, "base_candidates": int(base_pool.sum()),
            "breakout_candidates": len(base_order), "pulse_excluded": int(pulse_pool.sum()),
            "eligible_candidates": len(eligible_order), "industry_cap_excluded": industry_cap_excluded,
            "selected": len(chosen),
        })

    for order in pending_entries:
        order.update(status="skipped", note="end_of_data")
    last_close = cf[-1]
    position_rows = []
    for position in all_positions:
        row = _position_summary(position, n_days, idx[-1], last_close[position.index])
        row["industry"] = industry_values.iloc[position.index]
        position_rows.append(row)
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

    industry_names = sorted(name for name in industry_values.unique() if name)
    industry_weights = pd.DataFrame(0.0, index=idx, columns=industry_names)
    industry_counts = pd.DataFrame(0, index=idx, columns=industry_names, dtype=int)
    for name in industry_names:
        locations = np.flatnonzero(industry_values.to_numpy() == name)
        industry_weights[name] = weights[:, locations].sum(axis=1)
        industry_counts[name] = (weights[:, locations] > EPS).sum(axis=1)
    return BacktestResult(
        pd.DataFrame(daily_rows, index=idx, columns=DAILY_COLS),
        pd.DataFrame(weights, index=idx, columns=codes), reductions_frame,
        pd.DataFrame(position_rows).reindex(columns=POSITION_COLS), selections_frame,
        pd.DataFrame(exit_signal_rows).reindex(columns=SIGNAL_COLS),
        pd.DataFrame(pulse_rows).reindex(columns=PULSE_EXCLUSION_COLS),
        pd.DataFrame(industry_rows).reindex(columns=INDUSTRY_EXCLUSION_COLS),
        pd.DataFrame(selection_stats), industry_weights, industry_counts,
    )


__all__ = ["RuleParams", "BacktestResult", "SELECTION_COLS", "PULSE_EXCLUSION_COLS",
           "SIGNAL_COLS", "run_backtest"]
