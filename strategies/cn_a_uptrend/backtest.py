"""个股上升趋势组合：周频进入、每日退出、T+1 开盘撮合。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.cn_a_trend_base.costs import buy_cost, limit_down_open, limit_up_open, sell_cost

from .features import FeaturePanel, build_features

EPS = 1e-12
EXIT_ARMS = ("fixed20", "fixed60", "trend60", "atr3", "trend60_atr3")
DAILY_COLS = ["ret_net", "ret_gross", "turnover", "cost", "n", "cash", "equity", "daily_pnl",
              "cash_value", "cost_value", "turnover_value"]
TRADE_COLS = ["code", "signal_date", "entry_date", "entry_open", "entry_value", "entry_weight", "entry_cost",
              "exit_signal_date", "exit_date", "exit_open", "exit_value", "exit_cost", "exit_reason",
              "pending_exit_reason", "exit_delay_days", "holding_days", "gross_pnl", "net_pnl", "gross_ret", "net_ret",
              "mark_date", "mark_close", "market_value", "mark_pnl", "mark_ret"]
SELECTION_COLS = ["signal_date", "code", "rank", "momentum", "status", "entry_date", "entry_open",
                  "entry_value", "entry_weight", "entry_cost", "note"]


@dataclass(frozen=True)
class RuleParams:
    k: int = 20
    trend_n: int = 120
    slope_lookback: int = 20
    momentum_n: int = 120
    entry_every: int = 5
    exit_trend_n: int = 60
    atr_n: int = 14
    atr_multiple: float = 3.0
    exit_arm: str = "fixed60"
    initial_cash: float = 1.0

    def __post_init__(self) -> None:
        if self.exit_arm not in EXIT_ARMS:
            raise ValueError(f"未知退出臂: {self.exit_arm}")
        if min(self.k, self.trend_n, self.momentum_n, self.entry_every, self.atr_n) < 1:
            raise ValueError("窗口、槽位和评估频率必须为正整数")
        if self.slope_lookback < 1 or self.exit_trend_n < 1 or self.atr_multiple <= 0 or self.initial_cash <= 0:
            raise ValueError("斜率窗口、退出均线、ATR 倍数或初始资金参数无效")

    @property
    def fixed_days(self) -> int | None:
        return {"fixed20": 20, "fixed60": 60}.get(self.exit_arm)

    @property
    def uses_trend_exit(self) -> bool:
        return self.exit_arm in ("trend60", "trend60_atr3")

    @property
    def uses_atr_exit(self) -> bool:
        return self.exit_arm in ("atr3", "trend60_atr3")


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    selections: pd.DataFrame


def _check_aligned(close: pd.DataFrame, frames: list[pd.DataFrame | None]) -> None:
    for frame in frames:
        if frame is not None and (not close.index.equals(frame.index) or not close.columns.equals(frame.columns)):
            raise ValueError("所有行情和特征宽表必须共享日期与股票列")


def _finite_positive(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x) & (x > 0)


def run_backtest(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
                 mask: pd.DataFrame, params: RuleParams = RuleParams(), *,
                 high: pd.DataFrame | None = None, low: pd.DataFrame | None = None,
                 suspension: pd.DataFrame | None = None, features: FeaturePanel | None = None,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    _check_aligned(close, [open_px, pre_close, mask, high, low, suspension])
    if features is None:
        features = build_features(
            close, mask, high=high, low=low, pre_close=pre_close,
            trend_n=params.trend_n, slope_lookback=params.slope_lookback,
            momentum_n=params.momentum_n, exit_trend_n=params.exit_trend_n,
            atr_n=params.atr_n, need_atr=params.uses_atr_exit,
        )
    _check_aligned(close, [features.candidates, features.momentum, features.trend_exit, features.atr])
    if params.uses_atr_exit and features.atr is None:
        raise ValueError("当前退出臂需要 ATR 特征")

    start_i = int(close.index.searchsorted(pd.Timestamp(start))) if start is not None else 0
    if start_i >= len(close):
        raise ValueError("回测起点晚于最后一个交易日")
    sl = slice(start_i, None)
    idx = close.index[sl]
    cols = close.columns
    c_frame = close.iloc[sl]
    C = c_frame.to_numpy(float)
    Cf = c_frame.ffill().to_numpy(float)
    O = open_px.iloc[sl].to_numpy(float)
    PC = pre_close.iloc[sl]
    LU = limit_up_open(open_px.iloc[sl], PC).fillna(False).to_numpy(bool)
    LD = limit_down_open(open_px.iloc[sl], PC).fillna(False).to_numpy(bool)
    halted = np.zeros(C.shape, dtype=bool)
    if suspension is not None:
        halted = suspension.iloc[sl].fillna(1).ne(0).to_numpy(bool)
        LU |= halted
        LD |= halted
    candidates = features.candidates.iloc[sl].fillna(False).to_numpy(bool)
    momentum = features.momentum.iloc[sl].to_numpy(float)
    trend_exit = features.trend_exit.iloc[sl].fillna(False).to_numpy(bool)
    atr_values = features.atr.iloc[sl].to_numpy(float) if features.atr is not None else None

    n_days, n_cols = C.shape
    v = np.zeros(n_cols)
    cash = params.initial_cash
    entry_i = np.full(n_cols, -1, dtype=int)
    entry_px = np.full(n_cols, np.nan)
    entry_values = np.full(n_cols, np.nan)
    entry_weights = np.full(n_cols, np.nan)
    entry_costs = np.full(n_cols, np.nan)
    entry_signal: list[pd.Timestamp | None] = [None] * n_cols
    pos_high = np.full(n_cols, np.nan)
    pending_exits: dict[int, tuple[str, int]] = {}
    pending_entries: dict[int, dict] = {}
    out = np.zeros((n_days, len(DAILY_COLS)))
    weights = np.zeros((n_days, n_cols))
    trades: list[dict] = []
    selections: list[dict] = []

    for t in range(n_days):
        port_prev = cash + float(v.sum())
        cost = 0.0
        traded = 0.0
        if t > 0:
            valid_open = _finite_positive(O[t]) & _finite_positive(Cf[t - 1])
            v_open = v.copy()
            v_open[valid_open] *= O[t, valid_open] / Cf[t - 1, valid_open]
            v = v_open
            port_open = cash + float(v.sum())

            for i, (reason, exit_signal_i) in list(pending_exits.items()):
                if v[i] <= EPS:
                    pending_exits.pop(i, None)
                    continue
                if not valid_open[i] or LD[t, i]:
                    continue
                sale = float(v[i])
                sale_cost = sale * sell_cost(idx[t])
                cash += sale
                traded += sale
                cost += sale_cost
                gross_pnl = sale - entry_values[i]
                net_pnl = gross_pnl - entry_costs[i] - sale_cost
                trades.append({
                    "code": cols[i], "signal_date": entry_signal[i], "entry_date": idx[entry_i[i]],
                    "entry_open": float(entry_px[i]), "entry_value": float(entry_values[i]),
                    "entry_weight": float(entry_weights[i]), "entry_cost": float(entry_costs[i]),
                    "exit_signal_date": idx[exit_signal_i], "exit_date": idx[t], "exit_open": float(O[t, i]),
                    "exit_value": sale, "exit_cost": sale_cost, "exit_reason": reason,
                    "pending_exit_reason": "", "exit_delay_days": int(t - exit_signal_i - 1),
                    "holding_days": int(t - entry_i[i]), "gross_pnl": float(gross_pnl), "net_pnl": float(net_pnl),
                    "gross_ret": float(O[t, i] / entry_px[i] - 1.0),
                    "net_ret": float(net_pnl / (entry_values[i] + entry_costs[i])),
                    "mark_date": pd.NaT, "mark_close": np.nan, "market_value": np.nan,
                    "mark_pnl": np.nan, "mark_ret": np.nan,
                })
                v[i] = 0.0
                entry_i[i] = -1
                entry_px[i] = np.nan
                entry_values[i] = np.nan
                entry_weights[i] = np.nan
                entry_costs[i] = np.nan
                entry_signal[i] = None
                pos_high[i] = np.nan
                pending_exits.pop(i, None)

            buys: dict[int, float] = {}
            for i in pending_entries:
                if v[i] <= EPS and valid_open[i] and not LU[t, i]:
                    buys[i] = port_open / params.k
            desired = float(sum(buys.values()))
            scale = min(1.0, cash / desired) if desired > EPS and cash > 0 else 0.0
            filled: set[int] = set()
            for i, amount in buys.items():
                actual = amount * scale
                if actual <= EPS:
                    continue
                fee = actual * buy_cost()
                v[i] += actual
                traded += actual
                cost += fee
                entry_i[i] = t
                entry_px[i] = O[t, i]
                entry_values[i] = actual
                entry_weights[i] = actual / port_open
                entry_costs[i] = fee
                entry_signal[i] = pending_entries[i]["signal_date"]
                pos_high[i] = np.nan
                pending_entries[i].update({
                    "status": "filled", "entry_date": idx[t], "entry_open": float(O[t, i]),
                    "entry_value": float(actual), "entry_weight": float(actual / port_open),
                    "entry_cost": float(fee), "note": "",
                })
                filled.add(i)
            cash -= sum(a * scale for a in buys.values())
            for i, order in pending_entries.items():
                if i in filled:
                    continue
                if i in buys:
                    note = "insufficient_cash"
                elif v[i] > EPS:
                    note = "already_held"
                elif halted[t, i]:
                    note = "suspension"
                elif not valid_open[i]:
                    note = "missing_open"
                elif LU[t, i]:
                    note = "limit_up"
                else:
                    note = "not_filled"
                order.update({"status": "skipped", "note": note})
            pending_entries = {}

            held_for_value = v > EPS
            oc = held_for_value & valid_open & _finite_positive(Cf[t])
            v[oc] *= Cf[t, oc] / O[t, oc]
            cc = held_for_value & ~oc & _finite_positive(Cf[t]) & _finite_positive(Cf[t - 1])
            v[cc] *= Cf[t, cc] / Cf[t - 1, cc]

        cash -= cost
        port_net = cash + float(v.sum())
        if port_net <= 0:
            raise RuntimeError(f"组合净值非正数: {idx[t]}")
        held = v > EPS
        high_update = held & np.isfinite(C[t])
        pos_high[high_update] = np.fmax(pos_high[high_update], C[t, high_update])
        out[t] = ((port_net / port_prev - 1.0), ((port_net + cost) / port_prev - 1.0),
                  traded / port_prev, cost / port_prev, int(held.sum()), cash / port_net,
                  port_net, port_net - port_prev, cash, cost, traded)
        weights[t] = v / port_net

        for i in np.flatnonzero(held):
            if i in pending_exits:
                continue
            reason = None
            if params.fixed_days is not None and t - entry_i[i] + 1 >= params.fixed_days:
                reason = params.exit_arm
            else:
                if params.uses_trend_exit and trend_exit[t, i]:
                    reason = "trend"
                elif (params.uses_atr_exit and atr_values is not None and np.isfinite(C[t, i])
                      and np.isfinite(pos_high[i]) and np.isfinite(atr_values[t, i])
                      and C[t, i] <= pos_high[i] - params.atr_multiple * atr_values[t, i] + EPS):
                    reason = "atr"
            if reason is not None:
                pending_exits[i] = (reason, t)

        if t % params.entry_every == 0:
            exiting = sum(1 for i in pending_exits if held[i])
            free = max(params.k - int(held.sum()) + exiting, 0)
            pool = np.flatnonzero(candidates[t] & ~held & np.isfinite(momentum[t]))
            order = pool[np.argsort(-momentum[t, pool], kind="stable")]
            chosen = order[:free]
            pending_entries = {}
            ranks = {int(i): rank for rank, i in enumerate(order, start=1)}
            for i in chosen:
                selection = {"signal_date": idx[t], "code": cols[i], "rank": ranks[int(i)],
                             "momentum": float(momentum[t, i]), "status": "pending", "entry_date": pd.NaT,
                             "entry_open": np.nan, "entry_value": np.nan, "entry_weight": np.nan,
                             "entry_cost": np.nan, "note": ""}
                selections.append(selection)
                pending_entries[int(i)] = selection

    for order in pending_entries.values():
        order.update({"status": "skipped", "note": "end_of_data"})
    for i in np.flatnonzero(entry_i >= 0):
        pending_reason, pending_signal_i = pending_exits.get(i, ("", None))
        trades.append({
            "code": cols[i], "signal_date": entry_signal[i], "entry_date": idx[entry_i[i]],
            "entry_open": float(entry_px[i]), "entry_value": float(entry_values[i]),
            "entry_weight": float(entry_weights[i]), "entry_cost": float(entry_costs[i]),
            "exit_signal_date": idx[pending_signal_i] if pending_signal_i is not None else pd.NaT,
            "exit_date": pd.NaT, "exit_open": np.nan, "exit_value": np.nan, "exit_cost": np.nan,
            "exit_reason": "open", "pending_exit_reason": pending_reason, "exit_delay_days": np.nan,
            "holding_days": int(n_days - entry_i[i]), "gross_pnl": np.nan, "net_pnl": np.nan,
            "gross_ret": np.nan, "net_ret": np.nan, "mark_date": idx[-1], "mark_close": float(Cf[-1, i]),
            "market_value": float(v[i]), "mark_pnl": float(v[i] - entry_values[i]),
            "mark_ret": float(Cf[-1, i] / entry_px[i] - 1.0),
        })
    daily = pd.DataFrame(out, index=idx, columns=DAILY_COLS)
    return BacktestResult(
        daily,
        pd.DataFrame(weights, index=idx, columns=cols),
        pd.DataFrame(trades, columns=TRADE_COLS),
        pd.DataFrame(selections, columns=SELECTION_COLS),
    )


__all__ = ["EPS", "EXIT_ARMS", "DAILY_COLS", "TRADE_COLS", "SELECTION_COLS",
           "RuleParams", "BacktestResult", "run_backtest"]
