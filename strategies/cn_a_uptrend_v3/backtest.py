"""v3 共享回测引擎；后续版本通过可选参数扩展止损、建仓节奏和入场/退出条件。"""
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
    RuleParams as V2RuleParams,
    _check_aligned,
    _DayMarket,
    _position_summary,
    _position_value,
)
from strategies.cn_a_uptrend_v2.backtest import (
    POSITION_COLS as V2_POSITION_COLS,
    REDUCTION_COLS as V2_REDUCTION_COLS,
    SIGNAL_COLS as V2_SIGNAL_COLS,
)
from .features import FeaturePanel, build_features

REDUCTION_COLS = [*V2_REDUCTION_COLS[:2], "industry", *V2_REDUCTION_COLS[2:]]
POSITION_COLS = [*V2_POSITION_COLS[:2], "industry", *V2_POSITION_COLS[2:]]
SIGNAL_COLS = [
    *V2_SIGNAL_COLS[:2], "industry", *V2_SIGNAL_COLS[2:4],
    "signal_type", "reference_price", "trigger_price", *V2_SIGNAL_COLS[4:],
]
SELECTION_COLS = [
    "signal_date", "code", "industry", "rank", "score", "momentum", "volatility", "trend_r2", "bias",
    "status", "entry_date", "entry_open", "entry_units", "entry_value", "entry_weight", "entry_cost", "note",
]
SMOOTH_EXCLUSION_COLS = [
    "signal_date", "code", "base_rank", "momentum", "score", "volatility", "trend_r2", "bias", "reason",
]
INDUSTRY_EXCLUSION_COLS = [
    "signal_date", "code", "industry", "rank", "score", "momentum", "volatility", "trend_r2", "reason",
]
OVERHEATED_EXCLUSION_COLS = ["signal_date", "code", "base_rank", "momentum", "bias", "reason"]
MACD_EXCLUSION_COLS = [
    "signal_date", "code", "industry", "base_rank", "score", "momentum", "volatility", "trend_r2", "bias",
    "dif", "dea", "macd_hist", "reason",
]
PULLBACK_SELECTION_COLS = [
    "previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20", "sma20_slope5",
]
PULLBACK_EXCLUSION_COLS = [
    "signal_date", "code", "industry", "base_rank", "score", "momentum", "volatility", "trend_r2", "bias",
    *PULLBACK_SELECTION_COLS, "reason",
]


@dataclass(frozen=True)
class RuleParams(V2RuleParams):
    smooth_n: int = 120
    max_volatility: float = 0.50
    min_trend_r2: float = 0.50
    max_per_industry: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.smooth_n < 2 or not 0 < self.max_volatility or not 0 <= self.min_trend_r2 <= 1:
            raise ValueError("平稳趋势窗口、波动率上限或 R² 下限无效")
        if self.max_per_industry < 1 or self.max_per_industry > self.k:
            raise ValueError("单行业槽位上限必须在 1 与总槽位之间")


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    weights: pd.DataFrame
    reductions: pd.DataFrame
    positions: pd.DataFrame
    selections: pd.DataFrame
    exit_signals: pd.DataFrame
    overheated_exclusions: pd.DataFrame
    smooth_exclusions: pd.DataFrame
    industry_exclusions: pd.DataFrame
    selection_stats: pd.DataFrame
    industry_weights: pd.DataFrame
    industry_counts: pd.DataFrame
    macd_exclusions: pd.DataFrame | None = None
    pullback_exclusions: pd.DataFrame | None = None

    @property
    def open_positions(self) -> pd.DataFrame:
        return self.positions.loc[self.positions["status"].eq("open")].copy()


def _smooth_reason(volatility: float, trend_r2: float, score: float, params: RuleParams) -> str:
    if not np.isfinite(volatility) or not np.isfinite(trend_r2):
        return "insufficient_smooth_history"
    reasons = []
    if volatility > params.max_volatility:
        reasons.append("high_volatility")
    if trend_r2 < params.min_trend_r2:
        reasons.append("low_trend_r2")
    if not reasons and not np.isfinite(score):
        reasons.append("invalid_score")
    return "|".join(reasons)


def _pullback_reason(momentum: float, bias20: float, drawdown20: float, sma20_slope5: float,
                     close_price: float, previous_close: float, sma10: float, previous_sma10: float,
                     params: RuleParams) -> str:
    values = (momentum, bias20, drawdown20, sma20_slope5, close_price, previous_close, sma10, previous_sma10)
    if not all(np.isfinite(value) for value in values):
        return "insufficient_pullback_history"
    reasons = []
    if momentum > params.max_momentum120:
        reasons.append("high_momentum120")
    if bias20 < 0:
        reasons.append("below_sma20")
    if bias20 > params.max_sma20_bias:
        reasons.append("extended_above_sma20")
    if drawdown20 > -params.min_pullback:
        reasons.append("pullback_too_shallow")
    if drawdown20 < -params.max_pullback:
        reasons.append("pullback_too_deep")
    if sma20_slope5 <= 0:
        reasons.append("sma20_not_rising")
    if not (previous_close <= previous_sma10 and close_price > sma10):
        reasons.append("no_sma10_reclaim")
    return "|".join(reasons)


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, industry: pd.Series, params: RuleParams = RuleParams(), *,
                 suspension: pd.DataFrame | None = None, features: FeaturePanel | None = None,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    _check_aligned(close, [open_px, pre_close, mask, suspension])
    if industry.index.duplicated().any():
        raise ValueError("行业映射的股票代码必须唯一")
    industry_values = industry.reindex(close.columns).fillna("").astype(str)
    if features is None:
        features = build_features(
            close, mask, trend_n=params.trend_n, slope_lookback=params.slope_lookback,
            momentum_n=params.momentum_n, short_window=params.short_window,
            exit_windows=params.exit_windows, max_bias=params.max_bias, smooth_n=params.smooth_n,
            max_volatility=params.max_volatility, min_trend_r2=params.min_trend_r2,
        )
    base = features.base
    macd_required = bool(getattr(params, "require_macd_bull_start", False))
    macd_frames = []
    if macd_required:
        macd_frames = [getattr(features, name, None) for name in ("dif", "dea", "macd_hist", "macd_bull_start")]
        if any(frame is None for frame in macd_frames):
            raise ValueError("启用 MACD 起点入场时必须提供 dif、dea、macd_hist 和 macd_bull_start 特征")
    pullback_required = bool(getattr(params, "require_pullback_entry", False))
    pullback_frames = []
    if pullback_required:
        pullback_frames = [
            getattr(features, name, None)
            for name in ("previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20",
                         "sma20_slope5", "pullback_entry")
        ]
        if any(frame is None for frame in pullback_frames):
            raise ValueError("启用回调入场时必须提供完整的 SMA10/SMA20、回撤和重新站上特征")
    exit_mode = getattr(params, "exit_mode", "staged_sma")
    if exit_mode not in {"staged_sma", "early_half_late_full"}:
        raise ValueError(f"未知退出模式: {exit_mode}")
    custom_exit = exit_mode == "early_half_late_full"
    custom_exit_frames = []
    if custom_exit:
        custom_exit_frames = [
            getattr(features, name, None)
            for name in ("early_short_ma", "early_long_ma", "early_cross")
        ]
        if any(frame is None for frame in custom_exit_frames):
            raise ValueError("分段退出必须提供 early_short_ma、early_long_ma 和 early_cross 特征")
        if params.late_window not in base.long_mas or params.late_window not in base.crosses:
            raise ValueError("后期清仓均线必须包含在共享均线特征中")
    _check_aligned(close, [
        features.candidates, features.volatility, features.trend_r2, features.smooth, features.score,
        base.candidates, base.trend_candidates, base.momentum, base.bias, base.overheated, base.short_ma,
        *base.crosses.values(), *base.long_mas.values(), *macd_frames, *pullback_frames, *custom_exit_frames,
    ])
    if set(base.crosses) != set(params.exit_windows) or set(base.long_mas) != set(params.exit_windows):
        raise ValueError("退出特征与参数中的三条均线不一致")
    selection_columns = [
        *SELECTION_COLS[:9],
        *(["dif", "dea", "macd_hist"] if macd_required else []),
        *(PULLBACK_SELECTION_COLS if pullback_required else []),
        *SELECTION_COLS[9:],
    ]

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
    trend_candidates = base.trend_candidates.iloc[sl].fillna(False).to_numpy(bool)
    timing_candidates = base.candidates.iloc[sl].fillna(False).to_numpy(bool)
    momentum = base.momentum.iloc[sl].to_numpy(float)
    bias = base.bias.iloc[sl].to_numpy(float)
    overheated = base.overheated.iloc[sl].fillna(False).to_numpy(bool)
    volatility = features.volatility.iloc[sl].to_numpy(float)
    trend_r2 = features.trend_r2.iloc[sl].to_numpy(float)
    smooth = features.smooth.iloc[sl].fillna(False).to_numpy(bool)
    score = features.score.iloc[sl].to_numpy(float)
    if macd_required:
        dif = features.dif.iloc[sl].to_numpy(float)
        dea = features.dea.iloc[sl].to_numpy(float)
        macd_hist = features.macd_hist.iloc[sl].to_numpy(float)
        macd_bull_start = features.macd_bull_start.iloc[sl].fillna(False).to_numpy(bool)
        macd_previous_valid = (features.dif.shift(1).notna() & features.dea.shift(1).notna()).iloc[sl].to_numpy(bool)
    else:
        dif = dea = macd_hist = macd_bull_start = macd_previous_valid = None
    if pullback_required:
        entry_previous_close = features.previous_close.iloc[sl].to_numpy(float)
        entry_previous_sma10 = features.previous_sma10.iloc[sl].to_numpy(float)
        entry_sma10 = features.sma10.iloc[sl].to_numpy(float)
        entry_sma20 = features.sma20.iloc[sl].to_numpy(float)
        bias20 = features.bias20.iloc[sl].to_numpy(float)
        drawdown20 = features.drawdown20.iloc[sl].to_numpy(float)
        sma20_slope5 = features.sma20_slope5.iloc[sl].to_numpy(float)
        pullback_entry = features.pullback_entry.iloc[sl].fillna(False).to_numpy(bool)
    else:
        entry_previous_close = entry_previous_sma10 = entry_sma10 = entry_sma20 = None
        bias20 = drawdown20 = sma20_slope5 = pullback_entry = None
    crosses = {window: base.crosses[window].iloc[sl].fillna(False).to_numpy(bool)
               for window in params.exit_windows}
    short_ma = base.short_ma.iloc[sl].to_numpy(float)
    long_mas = {window: base.long_mas[window].iloc[sl].to_numpy(float) for window in params.exit_windows}
    if custom_exit:
        early_short_ma = features.early_short_ma.iloc[sl].to_numpy(float)
        early_long_ma = features.early_long_ma.iloc[sl].to_numpy(float)
        early_cross = features.early_cross.iloc[sl].fillna(False).to_numpy(bool)
        full_exit_stages = {2}
    else:
        early_short_ma = early_long_ma = early_cross = None
        full_exit_stages = {0, 3}
    trailing_activation = getattr(params, "profit_trailing_activation", None)
    trailing_drawdown = getattr(params, "profit_trailing_drawdown", None)
    if (trailing_activation is None) != (trailing_drawdown is None):
        raise ValueError("浮盈激活和峰值回撤比例必须同时提供")
    trailing_required = trailing_activation is not None
    if trailing_required:
        if custom_exit:
            raise ValueError("浮盈回撤保护只支持原三级均线退出")
        full_exit_stages.add(4)

    n_days, n_codes = c_frame.shape
    cash = params.initial_cash
    held: dict[int, Position] = {}
    all_positions: list[Position] = []
    peak_closes: dict[str, float] = {}
    pending_entries: list[dict] = []
    reductions: list[dict] = []
    selections: list[dict] = []
    overheated_rows: list[dict] = []
    smooth_rows: list[dict] = []
    industry_rows: list[dict] = []
    macd_rows: list[dict] = []
    pullback_rows: list[dict] = []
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
                if custom_exit:
                    target_sold = (position.entry_units if full_exit_stages & position.triggered_stages
                                   else position.entry_units * 0.5)
                else:
                    target_sold = (position.entry_units if full_exit_stages & position.triggered_stages
                                   else position.entry_units * len(position.triggered_stages) / 3.0)
                due_units = min(position.remaining_units, max(0.0, target_sold - (
                    position.entry_units - position.remaining_units
                )))
                if due_units <= EPS or not market.valid_open[i] or market.limit_down[i]:
                    continue
                exit_value = due_units * market.open_px[i]
                exit_cost = exit_value * sell_cost(idx[t])
                exit_fraction = due_units / position.entry_units
                allocated_value = position.entry_value * exit_fraction
                allocated_cost = position.entry_cost * exit_fraction
                gross_pnl = exit_value - allocated_value
                net_pnl = gross_pnl - allocated_cost - exit_cost
                ordered_stages = sorted(new_stages)
                stop_loss_pct = getattr(params, "stop_loss_pct", None)
                if custom_exit:
                    reasons = [
                        f"sma{params.early_short_window}_x_sma{params.early_long_window}_half" if stage == 1
                        else (f"sma{params.short_window}_below_sma{params.late_window}_after{params.early_holding_days}"
                              if position.signal_records[stage]["signal_type"] == "sma_state"
                              else f"sma{params.short_window}_x_sma{params.late_window}_after{params.early_holding_days}")
                        for stage in ordered_stages
                    ]
                else:
                    reasons = [
                        f"stop_loss_{stop_loss_pct * 100:g}pct" if stage == 0
                        else (f"profit_trailing_{trailing_activation * 100:g}pct_{trailing_drawdown * 100:g}pct"
                              if stage == 4 else f"sma{params.short_window}_x_sma{params.exit_windows[stage - 1]}")
                        for stage in ordered_stages
                    ]
                signal_dates = [position.signal_records[stage]["signal_date"] for stage in ordered_stages]
                position.remaining_units -= due_units
                if position.remaining_units <= EPS:
                    position.remaining_units = 0.0
                cash += exit_value - exit_cost
                cost_value += exit_cost
                turnover_value += exit_value
                row = {
                    "position_id": position.position_id, "code": codes[i], "industry": industry_values.iloc[i],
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
                    "exit_stage": 0 if 0 in ordered_stages else max(ordered_stages),
                    "exit_delay_days": t - idx.get_loc(min(signal_dates)) - 1,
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
                    peak_closes.pop(position.position_id, None)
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
                if i in held:
                    order.update(status="skipped", note="already_held")
                elif bought >= available_slots:
                    order.update(status="skipped", note="no_slot_exit_blocked")
                elif held_industries[order_industry] >= params.max_per_industry:
                    order.update(status="skipped", note="industry_cap_exit_blocked")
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
                    held_industries[order_industry] += 1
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
            if custom_exit:
                holding_days = t - position.entry_i
                if holding_days < params.early_holding_days:
                    if 1 not in position.triggered_stages and early_cross[t, i]:
                        position.triggered_stages.add(1)
                        position.signal_records[1] = {
                            "position_id": position.position_id, "code": position.code,
                            "industry": industry_values.iloc[i], "signal_date": idx[t], "stage": 1,
                            "signal_type": "sma_cross", "reference_price": np.nan, "trigger_price": np.nan,
                            "short_window": params.early_short_window, "long_window": params.early_long_window,
                            "previous_short_ma": early_short_ma[t - 1, i] if t > 0 else np.nan,
                            "previous_long_ma": early_long_ma[t - 1, i] if t > 0 else np.nan,
                            "short_ma": early_short_ma[t, i], "long_ma": early_long_ma[t, i],
                            "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                        }
                elif 2 not in position.triggered_stages:
                    late_cross = crosses[params.late_window][t, i]
                    late_below = short_ma[t, i] < long_mas[params.late_window][t, i]
                    at_transition = holding_days == params.early_holding_days
                    if late_cross or (at_transition and late_below):
                        signal_type = "sma_state" if at_transition and late_below and not late_cross else "sma_cross"
                        position.triggered_stages.add(2)
                        position.signal_records[2] = {
                            "position_id": position.position_id, "code": position.code,
                            "industry": industry_values.iloc[i], "signal_date": idx[t], "stage": 2,
                            "signal_type": signal_type, "reference_price": np.nan, "trigger_price": np.nan,
                            "short_window": params.short_window, "long_window": params.late_window,
                            "previous_short_ma": short_ma[t - 1, i] if t > 0 else np.nan,
                            "previous_long_ma": long_mas[params.late_window][t - 1, i] if t > 0 else np.nan,
                            "short_ma": short_ma[t, i], "long_ma": long_mas[params.late_window][t, i],
                            "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                        }
                continue
            if trailing_required:
                peak_close = max(position.entry_open, peak_closes.get(position.position_id, position.entry_open), cf[t, i])
                peak_closes[position.position_id] = peak_close
                activation_price = position.entry_open * (1.0 + trailing_activation)
                trailing_stop = peak_close * (1.0 - trailing_drawdown)
                if (4 not in position.triggered_stages and peak_close >= activation_price - EPS
                        and cf[t, i] <= trailing_stop + EPS):
                    position.triggered_stages.add(4)
                    position.signal_records[4] = {
                        "position_id": position.position_id, "code": codes[i],
                        "industry": industry_values.iloc[i], "signal_date": idx[t], "stage": 4,
                        "signal_type": "profit_trailing", "reference_price": peak_close,
                        "trigger_price": trailing_stop, "short_window": np.nan, "long_window": np.nan,
                        "previous_short_ma": np.nan, "previous_long_ma": np.nan,
                        "short_ma": np.nan, "long_ma": np.nan,
                        "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                    }
            stop_loss_pct = getattr(params, "stop_loss_pct", None)
            stop_price = position.entry_open * (1.0 - stop_loss_pct) if stop_loss_pct is not None else np.nan
            if stop_loss_pct is not None and 0 not in position.triggered_stages and cf[t, i] <= stop_price:
                position.triggered_stages.add(0)
                position.signal_records[0] = {
                    "position_id": position.position_id, "code": position.code,
                    "industry": industry_values.iloc[i], "signal_date": idx[t], "stage": 0,
                    "signal_type": "stop_loss", "reference_price": position.entry_open,
                    "trigger_price": stop_price, "short_window": np.nan, "long_window": np.nan,
                    "previous_short_ma": np.nan, "previous_long_ma": np.nan,
                    "short_ma": np.nan, "long_ma": np.nan,
                    "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                }
            for stage, window in enumerate(params.exit_windows, start=1):
                if stage in position.triggered_stages or not crosses[window][t, i]:
                    continue
                position.triggered_stages.add(stage)
                position.signal_records[stage] = {
                    "position_id": position.position_id, "code": position.code,
                    "industry": industry_values.iloc[i], "signal_date": idx[t], "stage": stage,
                    "signal_type": "sma_cross", "reference_price": np.nan, "trigger_price": np.nan,
                    "short_window": params.short_window, "long_window": window,
                    "previous_short_ma": short_ma[t - 1, i] if t > 0 else np.nan,
                    "previous_long_ma": long_mas[window][t - 1, i] if t > 0 else np.nan,
                    "short_ma": short_ma[t, i], "long_ma": long_mas[window][t, i],
                    "status": "pending", "execution_date": pd.NaT, "delay_days": np.nan,
                }

        held_mask = np.zeros(n_codes, dtype=bool)
        held_mask[list(held)] = True
        base_pool = trend_candidates[t] & ~held_mask & np.isfinite(momentum[t])
        timing_pool = timing_candidates[t] & ~held_mask & np.isfinite(momentum[t])
        v3_eligible_pool = timing_pool & smooth[t] & np.isfinite(score[t])
        macd_eligible_pool = v3_eligible_pool & macd_bull_start[t] if macd_required else v3_eligible_pool
        eligible_pool = macd_eligible_pool & pullback_entry[t] if pullback_required else macd_eligible_pool
        base_order = np.flatnonzero(base_pool)
        base_order = base_order[np.argsort(-momentum[t, base_order], kind="stable")]
        base_ranks = {int(i): rank for rank, i in enumerate(base_order, start=1)}
        eligible_order = np.flatnonzero(eligible_pool)
        eligible_order = eligible_order[np.argsort(-score[t, eligible_order], kind="stable")]
        eligible_ranks = {int(i): rank for rank, i in enumerate(eligible_order, start=1)}

        for i in base_order:
            if overheated[t, i]:
                overheated_rows.append({
                    "signal_date": idx[t], "code": codes[i], "base_rank": base_ranks[int(i)],
                    "momentum": momentum[t, i], "bias": bias[t, i], "reason": "overheated",
                })
        smooth_pool = timing_pool & ~v3_eligible_pool
        for i in np.flatnonzero(smooth_pool):
            smooth_rows.append({
                "signal_date": idx[t], "code": codes[i], "base_rank": base_ranks.get(int(i), np.nan),
                "momentum": momentum[t, i], "score": score[t, i], "volatility": volatility[t, i],
                "trend_r2": trend_r2[t, i], "bias": bias[t, i],
                "reason": _smooth_reason(volatility[t, i], trend_r2[t, i], score[t, i], params),
            })
        macd_pool = v3_eligible_pool & ~macd_eligible_pool if macd_required else np.zeros(n_codes, dtype=bool)
        for i in np.flatnonzero(macd_pool):
            valid = macd_previous_valid[t, i] and np.isfinite(dif[t, i]) and np.isfinite(dea[t, i])
            macd_rows.append({
                "signal_date": idx[t], "code": codes[i], "industry": industry_values.iloc[i] or pd.NA,
                "base_rank": base_ranks.get(int(i), np.nan), "score": score[t, i], "momentum": momentum[t, i],
                "volatility": volatility[t, i], "trend_r2": trend_r2[t, i], "bias": bias[t, i],
                "dif": dif[t, i], "dea": dea[t, i], "macd_hist": macd_hist[t, i],
                "reason": "no_macd_bull_start" if valid else "insufficient_macd_history",
            })
        pullback_pool = macd_eligible_pool & ~eligible_pool if pullback_required else np.zeros(n_codes, dtype=bool)
        for i in np.flatnonzero(pullback_pool):
            reason = _pullback_reason(
                momentum[t, i], bias20[t, i], drawdown20[t, i], sma20_slope5[t, i], cf[t, i],
                entry_previous_close[t, i], entry_sma10[t, i], entry_previous_sma10[t, i], params,
            )
            pullback_rows.append({
                "signal_date": idx[t], "code": codes[i], "industry": industry_values.iloc[i] or pd.NA,
                "base_rank": base_ranks.get(int(i), np.nan), "score": score[t, i], "momentum": momentum[t, i],
                "volatility": volatility[t, i], "trend_r2": trend_r2[t, i], "bias": bias[t, i],
                "previous_close": entry_previous_close[t, i], "previous_sma10": entry_previous_sma10[t, i],
                "sma10": entry_sma10[t, i], "sma20": entry_sma20[t, i], "bias20": bias20[t, i],
                "drawdown20": drawdown20[t, i], "sma20_slope5": sma20_slope5[t, i], "reason": reason,
            })

        clearing = sum(bool(full_exit_stages & (position.triggered_stages - position.executed_stages))
                       for position in held.values())
        slot_capacity = max(params.k - len(held) + clearing, 0)
        daily_entry_limit = getattr(params, "max_daily_entries", None)
        free_slots = min(slot_capacity, daily_entry_limit) if daily_entry_limit is not None else slot_capacity
        projected_industries = Counter(
            industry_values.iloc[position.index] for position in held.values()
            if not full_exit_stages & (position.triggered_stages - position.executed_stages)
        )
        chosen: list[int] = []
        industry_cap_excluded = 0
        missing_industry_excluded = 0
        if free_slots:
            for i in eligible_order:
                if len(chosen) >= free_slots:
                    break
                name = industry_values.iloc[i]
                reason = ""
                if not name:
                    reason = "missing_industry"
                    missing_industry_excluded += 1
                elif projected_industries[name] >= params.max_per_industry:
                    reason = "industry_cap"
                    industry_cap_excluded += 1
                if reason:
                    industry_rows.append({
                        "signal_date": idx[t], "code": codes[i], "industry": name or pd.NA,
                        "rank": eligible_ranks[int(i)], "score": score[t, i], "momentum": momentum[t, i],
                        "volatility": volatility[t, i], "trend_r2": trend_r2[t, i], "reason": reason,
                    })
                    continue
                chosen.append(int(i))
                projected_industries[name] += 1

        pending_entries = []
        for i in chosen:
            order = {
                "signal_date": idx[t], "code": codes[i], "industry": industry_values.iloc[i],
                "rank": eligible_ranks[int(i)], "score": score[t, i], "momentum": momentum[t, i],
                "volatility": volatility[t, i], "trend_r2": trend_r2[t, i], "bias": bias[t, i],
                "status": "pending", "entry_date": pd.NaT, "entry_open": np.nan, "entry_units": np.nan,
                "entry_value": np.nan, "entry_weight": np.nan, "entry_cost": np.nan,
                "note": "", "index": int(i),
            }
            if macd_required:
                order.update(dif=dif[t, i], dea=dea[t, i], macd_hist=macd_hist[t, i])
            if pullback_required:
                order.update(
                    previous_close=entry_previous_close[t, i], previous_sma10=entry_previous_sma10[t, i],
                    sma10=entry_sma10[t, i], sma20=entry_sma20[t, i], bias20=bias20[t, i],
                    drawdown20=drawdown20[t, i], sma20_slope5=sma20_slope5[t, i],
                )
            selections.append(order)
            pending_entries.append(order)
        stats_row = {
            "signal_date": idx[t], "held_positions": len(held), "planned_clearing": clearing,
            "free_slots": free_slots, "base_candidates": len(base_order),
            "overheated_excluded": int((base_pool & overheated[t]).sum()),
            "timing_candidates": int(timing_pool.sum()), "smooth_excluded": int(smooth_pool.sum()),
            "high_volatility_excluded": int((timing_pool & (volatility[t] > params.max_volatility)).sum()),
            "low_trend_r2_excluded": int((timing_pool & (trend_r2[t] < params.min_trend_r2)).sum()),
            "eligible_candidates": len(eligible_order), "industry_cap_excluded": industry_cap_excluded,
            "missing_industry_excluded": missing_industry_excluded, "selected": len(chosen),
        }
        if macd_required or pullback_required:
            stats_row["v3_eligible_candidates"] = int(v3_eligible_pool.sum())
        if macd_required:
            stats_row["macd_start_excluded"] = int(macd_pool.sum())
            stats_row["macd_start_candidates"] = int(macd_eligible_pool.sum())
        if pullback_required:
            stats_row["pullback_excluded"] = int(pullback_pool.sum())
            stats_row["pullback_candidates"] = len(eligible_order)
        if daily_entry_limit is not None:
            stats_row["slot_capacity_before_daily_limit"] = slot_capacity
            stats_row["daily_entry_limit"] = daily_entry_limit
        selection_stats.append(stats_row)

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
    selections_frame = pd.DataFrame(selections).drop(columns="index", errors="ignore").reindex(columns=selection_columns)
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
        pd.DataFrame(weights, index=idx, columns=codes),
        reductions_frame,
        pd.DataFrame(position_rows).reindex(columns=POSITION_COLS),
        selections_frame,
        pd.DataFrame(exit_signal_rows).reindex(columns=SIGNAL_COLS),
        pd.DataFrame(overheated_rows).reindex(columns=OVERHEATED_EXCLUSION_COLS),
        pd.DataFrame(smooth_rows).reindex(columns=SMOOTH_EXCLUSION_COLS),
        pd.DataFrame(industry_rows).reindex(columns=INDUSTRY_EXCLUSION_COLS),
        pd.DataFrame(selection_stats),
        industry_weights,
        industry_counts,
        macd_exclusions=(pd.DataFrame(macd_rows).reindex(columns=MACD_EXCLUSION_COLS)
                         if macd_required else None),
        pullback_exclusions=(pd.DataFrame(pullback_rows).reindex(columns=PULLBACK_EXCLUSION_COLS)
                             if pullback_required else None),
    )


__all__ = ["EPS", "DAILY_COLS", "REDUCTION_COLS", "POSITION_COLS", "SELECTION_COLS", "SIGNAL_COLS",
           "MACD_EXCLUSION_COLS", "PULLBACK_SELECTION_COLS", "PULLBACK_EXCLUSION_COLS",
           "RuleParams", "BacktestResult", "run_backtest"]
