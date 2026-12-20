"""90-Trading-Day Causal Walk-Forward Simulation: Kronos + LightGBM vs Buy-and-Hold & Benchmark.

Strictly causal (zero-lookahead) simulation replicating the production Kronos + LightGBM
architecture in ``web/kronos_lgbm_service.py`` over the most recent ``D`` (default 90) trading days:

1. Feature Extraction (Zero Lookahead):
   - At each historical cutoff bar ``t``, feeds strictly ``klines[:t+1]`` (lookback=240) into
     Kronos (default ``kronos-base``) to forecast ``H`` (default 5) future K-lines and extracts
     the 14 dimensionless structural factors, sharing the disk cache in ``data/cache/kronos_features/``.
   - Combines them with the 27 causal traditional price-volume & regime factors.

2. Daily Purged Walk-Forward Training (H-bar Embargo):
   - On decision day ``t`` (market close) for trading day ``tau = t + 1``:
     LightGBM Huber Regressor + Binary Direction Classifier are trained ONLY on historical samples
     ``s <= t - H``, whose ``H``-bar forward label ``close[s + H] / close[s] - 1`` is already
     100% realized by day ``t`` close. Samples ``t - H < s <= t`` are strictly embargoed.

3. Trading Rules & Realistic T+1 Execution:
   - Rule 1 (终端三态择时 / Hybrid-Stance):
     * Bullish (``pred_ret >= +0.6%`` & ``bull_prob >= 55%``) -> Long 100%
     * Bearish (``pred_ret <= -0.6%`` & ``bull_prob <= 45%``) -> Cash 0%
     * Neutral -> Hold previous position (hysteresis filter)
   - Rule 2 (正收益择时 / Hybrid-PosRet):
     * ``pred_ret > pos_threshold`` (default ``0.0%``) -> Long 100%, else Cash 0%
   - Rule 2b (扣费缓冲正收益择时 / Hybrid-CostBuffer):
     * ``pred_ret > +0.30%`` (covers round-trip friction) -> Long 100%, else Cash 0%
   - Ablation Controls: Pure Kronos direct forecast & Traditional-only LightGBM (without Kronos).
   - Default execution ``next_open``: Signal at ``t`` close executes at ``t+1`` open (checking
     A-share suspension & open limit-up/down blocks) with ``strategies.cn_a_trend_base.costs``
     commission + slippage + stamp tax, marked-to-market at daily close.

Usage:
    .venv/bin/python scripts/simulate_kronos_lgbm_90d.py
    .venv/bin/python scripts/simulate_kronos_lgbm_90d.py --symbol 300866 --test-days 90 --model-key kronos-base
    .venv/bin/python scripts/simulate_kronos_lgbm_90d.py --market crypto --symbol BTC/USDT --test-days 90
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strategies.cn_a_trend_base.costs import (  # noqa: E402
    buy_cost as cn_buy_cost,
    limit_threshold as cn_limit_threshold,
    sell_cost as cn_sell_cost,
)
from utils.db import get_contract_engine, read_cnstock_kline_day  # noqa: E402
from web.crypto_service import (  # noqa: E402
    SUPPORTED_TIMEFRAMES,
    _enrich_crypto_specific_indicators,
    _load_crypto_kline_and_derivatives,
)
from web.kronos_lgbm_service import (  # noqa: E402
    KRONOS_FEATURE_META,
    TRAD_FEATURE_META,
    KronosClient,
    _cache_file_path,
    _eval_predictions_metrics,
    _format_bar_iso,
    _generate_future_timestamps,
    _load_json_cache,
    _make_lgb_regressor,
    _save_json_cache,
    build_traditional_feature_frame,
    extract_kronos_features_from_preds,
)
from web.service import (  # noqa: E402
    _load_security_metadata,
    compute_full_indicators_from_frame,
    prepare_clean_kline_frame,
)

CRYPTO_ONE_WAY_COST = 0.001  # 10 bps single-side fee + slippage for spot/perp simulation


@dataclass
class WalkForwardStepPrediction:
    """Single causal forecast produced at decision bar `t` close for trading bar `t + 1`."""

    decision_idx: int
    decision_date: str
    train_samples: int
    kronos_ret_pct: float
    trad_ret_pct: float
    hybrid_ret_pct: float
    hybrid_bull_prob_pct: float
    trad_bull_prob_pct: float
    hybrid_stance: str
    trad_stance: str
    kronos_stance: str


def classify_stance(
    pred_ret_pct: float,
    bull_prob_pct: float,
    ret_thr: float = 0.6,
    prob_thr: float = 55.0,
) -> str:
    """Production 3-state stance classification matching ``web/kronos_lgbm_service.py``."""
    bear_prob_thr = 100.0 - prob_thr
    if pred_ret_pct >= ret_thr and bull_prob_pct >= prob_thr:
        return "bullish"
    if pred_ret_pct <= -ret_thr and bull_prob_pct <= bear_prob_thr:
        return "bearish"
    return "neutral"


def classify_ret_only_stance(pred_ret_pct: float, ret_thr: float = 0.6) -> str:
    """3-state stance for deterministic point forecasts without a separate classifier (Pure Kronos)."""
    if pred_ret_pct >= ret_thr:
        return "bullish"
    if pred_ret_pct <= -ret_thr:
        return "bearish"
    return "neutral"


def build_stance_hysteresis_targets(stances: list[str], initial_pos: float = 0.0) -> np.ndarray:
    """Convert 3-state stance sequence at decision bars into target positions in {0.0, 1.0}.

    - bullish -> 1.0 (enter / stay long)
    - bearish -> 0.0 (exit to cash)
    - neutral -> maintain previous target position (hysteresis filter)
    """
    targets = np.zeros(len(stances), dtype=float)
    curr = float(initial_pos)
    for i, st in enumerate(stances):
        if st == "bullish":
            curr = 1.0
        elif st == "bearish":
            curr = 0.0
        targets[i] = curr
    return targets


def build_threshold_targets(pred_rets_pct: np.ndarray, threshold_pct: float = 0.0) -> np.ndarray:
    """Convert point return forecasts into binary target positions {0.0, 1.0}."""
    arr = np.asarray(pred_rets_pct, dtype=float)
    return np.where(np.isfinite(arr) & (arr > threshold_pct), 1.0, 0.0)


def compute_causal_ema(series: np.ndarray | pd.Series, span: int = 2) -> np.ndarray:
    """Strictly causal exponential moving average (`adjust=False`, zero lookahead) to damp MC sampling jitter."""
    s = pd.Series(np.asarray(series, dtype=float))
    if span <= 1:
        return s.to_numpy(dtype=float)
    return s.ewm(span=int(span), adjust=False).mean().to_numpy(dtype=float)


def build_asymmetric_hysteresis_targets(
    signal_arr: np.ndarray,
    *,
    entry_thr: float = 0.50,
    exit_thr: float = -0.80,
    initial_pos: float = 0.0,
) -> np.ndarray:
    """Convert a continuous forecast signal into low-turnover {0.0, 1.0} targets via asymmetric deadband.

    - Enter / stay long (`1.0`) when `signal >= entry_thr`
    - Exit to cash (`0.0`) when `signal <= exit_thr`
    - Inside `(exit_thr, entry_thr)`: maintain previous target position
    """
    arr = np.asarray(signal_arr, dtype=float)
    targets = np.zeros(len(arr), dtype=float)
    curr = float(initial_pos)
    for i, val in enumerate(arr):
        if np.isfinite(val):
            if val >= entry_thr:
                curr = 1.0
            elif val <= exit_thr:
                curr = 0.0
        targets[i] = curr
    return targets


def _fit_binary_bull_prob(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_pred: pd.DataFrame,
) -> float:
    """Fit the exact production LightGBM binary direction classifier P(ret_H > 0)."""
    y_bin = (y_train > 0.0).astype(int)
    if len(np.unique(y_bin)) < 2:
        return 100.0 if int(y_bin[0]) == 1 else 0.0
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=75,
        learning_rate=0.045,
        num_leaves=7,
        max_depth=3,
        min_child_samples=max(5, min(16, len(y_bin) // 10)),
        subsample=0.82,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.45,
        reg_lambda=1.25,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
    clf.fit(x_train, y_bin)
    return float(clf.predict_proba(x_pred)[0, 1] * 100.0)


def run_causal_walkforward_predictions(
    feature_df: pd.DataFrame,
    closes: np.ndarray,
    date_strs: list[str],
    *,
    decision_indices: list[int],
    horizon: int = 5,
    train_window_mode: str = "expanding",
    rolling_train_size: int = 135,
    retrain_every: int = 1,
    stance_ret_thr: float = 0.6,
    stance_prob_thr: float = 55.0,
) -> tuple[list[WalkForwardStepPrediction], dict[str, Any]]:
    """Produce strictly causal out-of-sample predictions at each `t` in `decision_indices`.

    CRITICAL CAUSALITY INVARIANT:
    At decision index `t`, any training sample `s` has label `closes[s + horizon] / closes[s] - 1`.
    Therefore `s + horizon <= t` <=> `s <= t - horizon` is enforced unconditionally.
    """
    kronos_cols = [c for c in KRONOS_FEATURE_META if c in feature_df.columns]
    trad_cols = [c for c in TRAD_FEATURE_META if c in feature_df.columns]
    hybrid_cols = kronos_cols + trad_cols

    m_total = len(feature_df)
    if len(closes) != m_total or len(date_strs) != m_total:
        raise ValueError("feature_df, closes, and date_strs must have identical length")

    # Precompute forward H-bar return labels; entry s uses closes[s + horizon]
    y_all = np.full(m_total, np.nan, dtype=float)
    for s in range(m_total - horizon):
        y_all[s] = (closes[s + horizon] / closes[s] - 1.0) * 100.0

    x_hybrid_all = feature_df[hybrid_cols]
    x_trad_all = feature_df[trad_cols]
    kronos_direct_arr = feature_df["kronos_ret_h_pct"].to_numpy(dtype=float)

    steps: list[WalkForwardStepPrediction] = []
    cached_models: dict[str, Any] = {}
    last_fit_step = -999999

    for step_num, t in enumerate(decision_indices):
        max_train_idx = t - horizon
        if max_train_idx < 24:
            raise ValueError(
                f"决策日索引 t={t} ({date_strs[t]}) 可用无未来训练样本不足 (max_train_idx={max_train_idx} < 24)"
            )

        if train_window_mode == "rolling":
            min_train_idx = max(0, max_train_idx - rolling_train_size + 1)
        else:
            min_train_idx = 0

        # Double-check zero-lookahead invariant explicitly
        assert max_train_idx + horizon <= t, f"Lookahead violation: {max_train_idx} + {horizon} > {t}"

        tr_slice = slice(min_train_idx, max_train_idx + 1)
        y_tr = y_all[tr_slice]
        valid_mask = np.isfinite(y_tr)
        if int(np.sum(valid_mask)) < 25:
            raise ValueError(f"决策日 {date_strs[t]} 有效标签样本数不足 ({int(np.sum(valid_mask))})")

        need_refit = (step_num - last_fit_step) >= max(1, retrain_every) or not cached_models
        if need_refit:
            xh_tr = x_hybrid_all.iloc[tr_slice].loc[valid_mask]
            xt_tr = x_trad_all.iloc[tr_slice].loc[valid_mask]
            yt_clean = y_tr[valid_mask]

            reg_hyb = _make_lgb_regressor(len(yt_clean), objective="huber", alpha=1.0)
            reg_hyb.fit(xh_tr, yt_clean)

            reg_trd = _make_lgb_regressor(len(yt_clean), objective="huber", alpha=1.0)
            reg_trd.fit(xt_tr, yt_clean)

            cached_models = {
                "reg_hyb": reg_hyb,
                "reg_trd": reg_trd,
                "xh_tr": xh_tr,
                "xt_tr": xt_tr,
                "yt_clean": yt_clean,
            }
            last_fit_step = step_num

        xh_live = x_hybrid_all.iloc[[t]]
        xt_live = x_trad_all.iloc[[t]]

        hyb_ret = float(cached_models["reg_hyb"].predict(xh_live)[0])
        trd_ret = float(cached_models["reg_trd"].predict(xt_live)[0])
        kr_ret = float(kronos_direct_arr[t])

        hyb_prob = _fit_binary_bull_prob(cached_models["xh_tr"], cached_models["yt_clean"], xh_live)
        trd_prob = _fit_binary_bull_prob(cached_models["xt_tr"], cached_models["yt_clean"], xt_live)

        steps.append(
            WalkForwardStepPrediction(
                decision_idx=t,
                decision_date=date_strs[t],
                train_samples=len(cached_models["yt_clean"]),
                kronos_ret_pct=kr_ret,
                trad_ret_pct=trd_ret,
                hybrid_ret_pct=hyb_ret,
                hybrid_bull_prob_pct=hyb_prob,
                trad_bull_prob_pct=trd_prob,
                hybrid_stance=classify_stance(hyb_ret, hyb_prob, stance_ret_thr, stance_prob_thr),
                trad_stance=classify_stance(trd_ret, trd_prob, stance_ret_thr, stance_prob_thr),
                kronos_stance=classify_ret_only_stance(kr_ret, stance_ret_thr),
            )
        )

    # Compute H-bar forecast accuracy on decision bars whose H-bar outcome is already realized
    realized_y = np.array([y_all[s.decision_idx] for s in steps], dtype=float)
    hyb_preds = np.array([s.hybrid_ret_pct for s in steps], dtype=float)
    trd_preds = np.array([s.trad_ret_pct for s in steps], dtype=float)
    kr_preds = np.array([s.kronos_ret_pct for s in steps], dtype=float)

    # Feature importance from the final refitted Hybrid model
    final_reg: lgb.LGBMRegressor = cached_models["reg_hyb"]
    gains = final_reg.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    kronos_share = sum(
        float(g) / total_gain * 100.0 for col, g in zip(hybrid_cols, gains) if col in KRONOS_FEATURE_META
    )
    top_feats = sorted(
        [
            {
                "name": col,
                "label": KRONOS_FEATURE_META.get(col) or TRAD_FEATURE_META.get(col, col),
                "group": "kronos" if col in KRONOS_FEATURE_META else "traditional",
                "importance_pct": round(float(g) / total_gain * 100.0, 2),
            }
            for col, g in zip(hybrid_cols, gains)
        ],
        key=lambda item: item["importance_pct"],
        reverse=True,
    )

    forecast_diagnostics = {
        "hybrid_lgbm": _eval_predictions_metrics(realized_y, hyb_preds),
        "pure_kronos": _eval_predictions_metrics(realized_y, kr_preds),
        "trad_lgbm": _eval_predictions_metrics(realized_y, trd_preds),
        "kronos_gain_share_pct": round(kronos_share, 1),
        "top_features": top_feats[:10],
    }
    return steps, forecast_diagnostics


def simulate_execution(
    *,
    dates: list[pd.Timestamp],
    opens: np.ndarray,
    closes: np.ndarray,
    prev_close_anchor: float,
    target_positions: np.ndarray,
    market: str = "cnstock",
    symbol: str = "002594",
    suspensions: np.ndarray | None = None,
    exec_mode: str = "next_open",
    apply_costs: bool = True,
    initial_pos: float = 0.0,
) -> pd.DataFrame:
    """Simulate daily portfolio equity over `D` trading days with zero lookahead.

    `target_positions[k]` MUST be determined at `k - 1` close (T close -> T+1 execution).
    - `next_open`: Executes position changes at day `k` open (`opens[k]`), checking A-share
      suspension and open limit-up/limit-down blocks, and marks equity to market at `closes[k]`.
    - `close_to_close`: Standard daily close-to-close approximation where position `k` earns
      `closes[k] / closes[k - 1] - 1` less turnover costs.
    """
    n_days = len(dates)
    if not (len(opens) == len(closes) == len(target_positions) == n_days):
        raise ValueError("dates, opens, closes, and target_positions must have matching lengths")

    susp = np.zeros(n_days, dtype=int) if suspensions is None else np.asarray(suspensions, dtype=int)
    lim_thr = cn_limit_threshold(symbol) if market == "cnstock" else 999.0

    actual_pos = np.zeros(n_days, dtype=float)
    turnover_arr = np.zeros(n_days, dtype=float)
    cost_arr = np.zeros(n_days, dtype=float)
    gross_ret_arr = np.zeros(n_days, dtype=float)
    net_ret_arr = np.zeros(n_days, dtype=float)
    blocked_arr = np.zeros(n_days, dtype=int)

    w_prev = float(initial_pos)
    c_prev = float(prev_close_anchor)

    for k in range(n_days):
        d_ts = pd.Timestamp(dates[k])
        o_k = float(opens[k])
        c_k = float(closes[k])
        w_want = float(np.clip(target_positions[k], 0.0, 1.0))

        c_buy = (cn_buy_cost() if market == "cnstock" else CRYPTO_ONE_WAY_COST) if apply_costs else 0.0
        c_sell = (cn_sell_cost(d_ts) if market == "cnstock" else CRYPTO_ONE_WAY_COST) if apply_costs else 0.0

        w_curr = w_want
        if market == "cnstock" and abs(w_want - w_prev) > 1e-9:
            if susp[k] != 0:
                w_curr = w_prev
                blocked_arr[k] = 1
            elif exec_mode == "next_open":
                open_gap = o_k / max(c_prev, 1e-8) - 1.0
                if w_want > w_prev and open_gap >= lim_thr:
                    w_curr = w_prev
                    blocked_arr[k] = 1
                elif w_want < w_prev and open_gap <= -lim_thr:
                    w_curr = w_prev
                    blocked_arr[k] = 1

        delta_w = w_curr - w_prev
        if delta_w > 0:
            cost_rate = delta_w * c_buy
        elif delta_w < 0:
            cost_rate = abs(delta_w) * c_sell
        else:
            cost_rate = 0.0

        if exec_mode == "next_open":
            r_overnight = w_prev * (o_k / max(c_prev, 1e-8) - 1.0)
            r_intraday = w_curr * (c_k / max(o_k, 1e-8) - 1.0)
            gross_factor = (1.0 + r_overnight) * (1.0 + r_intraday)
            net_factor = (1.0 + r_overnight) * (1.0 - cost_rate) * (1.0 + r_intraday)
        elif exec_mode == "close_to_close":
            r_cc = w_curr * (c_k / max(c_prev, 1e-8) - 1.0)
            gross_factor = 1.0 + r_cc
            net_factor = 1.0 + r_cc - cost_rate
        else:
            raise ValueError(f"Unsupported exec_mode: {exec_mode}")

        actual_pos[k] = w_curr
        turnover_arr[k] = abs(delta_w)
        cost_arr[k] = cost_rate
        gross_ret_arr[k] = gross_factor - 1.0
        net_ret_arr[k] = net_factor - 1.0

        w_prev = w_curr
        c_prev = c_k

    eq_gross = np.cumprod(1.0 + gross_ret_arr)
    eq_net = np.cumprod(1.0 + net_ret_arr)
    peak_net = np.maximum.accumulate(np.concatenate([[1.0], eq_net]))[1:]
    dd_net = eq_net / peak_net - 1.0

    return pd.DataFrame(
        {
            "date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates],
            "open": opens,
            "close": closes,
            "target_pos": target_positions,
            "pos": actual_pos,
            "turnover": turnover_arr,
            "cost": cost_arr,
            "ret_gross": gross_ret_arr,
            "ret_net": net_ret_arr,
            "equity_gross": eq_gross,
            "equity_net": eq_net,
            "drawdown_net": dd_net,
            "trade_blocked": blocked_arr,
        }
    )


def summarize_simulation(sim_df: pd.DataFrame, *, ann_factor: float = 252.0) -> dict[str, Any]:
    """Compute comprehensive return, risk, turnover, and win-rate statistics."""
    n = len(sim_df)
    if n == 0:
        raise ValueError("Empty simulation frame")

    eq_net = sim_df["equity_net"].to_numpy(dtype=float)
    eq_gross = sim_df["equity_gross"].to_numpy(dtype=float)
    r_net = sim_df["ret_net"].to_numpy(dtype=float)
    dd_net = sim_df["drawdown_net"].to_numpy(dtype=float)
    pos = sim_df["pos"].to_numpy(dtype=float)
    turnover = sim_df["turnover"].to_numpy(dtype=float)

    total_net = float(eq_net[-1] - 1.0)
    total_gross = float(eq_gross[-1] - 1.0)
    years = max(n / ann_factor, 1e-6)
    ann_net = float(eq_net[-1] ** (1.0 / years) - 1.0) if eq_net[-1] > 0 else -1.0
    mdd_net = float(np.min(dd_net))

    vol_daily = float(np.std(r_net, ddof=1)) if n > 1 else 0.0
    ann_vol = vol_daily * math.sqrt(ann_factor)
    mean_daily = float(np.mean(r_net))
    sharpe = (mean_daily / vol_daily * math.sqrt(ann_factor)) if vol_daily > 1e-12 else 0.0
    calmar = (ann_net / abs(mdd_net)) if abs(mdd_net) > 1e-12 else 0.0

    active_mask = pos > 0.01
    active_days = int(np.sum(active_mask))
    exposure_pct = active_days / n * 100.0
    active_win_rate = float(np.mean(r_net[active_mask] > 0.0) * 100.0) if active_days > 0 else 0.0

    trade_events = int(np.sum(turnover > 1e-6))
    cost_drag = total_gross - total_net

    # Count closed/mark-to-market long round-trips
    roundtrip_rets: list[float] = []
    in_trade = False
    entry_eq = 1.0
    for k in range(n):
        prev_eq = 1.0 if k == 0 else float(eq_net[k - 1])
        if not in_trade and pos[k] > 0.5:
            in_trade = True
            entry_eq = prev_eq
        elif in_trade and pos[k] <= 0.5:
            # Exited at today's open; eq_net[k] reflects the exit
            roundtrip_rets.append(float(eq_net[k] / entry_eq - 1.0))
            in_trade = False
    if in_trade:
        roundtrip_rets.append(float(eq_net[-1] / entry_eq - 1.0))

    rt_count = len(roundtrip_rets)
    rt_win_rate = (sum(1 for r in roundtrip_rets if r > 0.0) / rt_count * 100.0) if rt_count > 0 else None

    return {
        "days": n,
        "net_return_pct": round(total_net * 100.0, 2),
        "gross_return_pct": round(total_gross * 100.0, 2),
        "cost_drag_pct": round(cost_drag * 100.0, 2),
        "ann_return_pct": round(ann_net * 100.0, 2),
        "max_drawdown_pct": round(mdd_net * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "active_days": active_days,
        "exposure_pct": round(exposure_pct, 1),
        "trade_count": trade_events,
        "roundtrips": rt_count,
        "roundtrip_win_rate_pct": round(rt_win_rate, 1) if rt_win_rate is not None else None,
        "active_day_win_rate_pct": round(active_win_rate, 1),
    }


def _load_cn_benchmark_index(
    index_code: str,
    target_dates: list[pd.Timestamp],
    anchor_prev_date: pd.Timestamp,
) -> tuple[str, pd.DataFrame] | None:
    """Load broad-market A-share benchmark aligned to the stock's trading dates without missing-gap cliffs.

    Supports ``ALL_A_EW`` (live All-A Equal-Weight daily benchmark across 4,300+ unsuspended stocks
    in ``cnstock_kline_day``, matching ``strategies/cn_a_trend_base``) as well as index codes in
    ``cnstock_index_kline_day`` (automatically falling back to ``ALL_A_EW`` if index table coverage < 95%).
    """
    norm_targets = [pd.Timestamp(d).normalize() for d in target_dates]
    q_start = (pd.Timestamp(anchor_prev_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    q_end = (pd.Timestamp(target_dates[-1]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    if index_code.upper() not in {"ALL_A_EW", "EW", "BM"}:
        sql_idx = """
            SELECT trade_date, index_name, open, close
            FROM public.cnstock_index_kline_day
            WHERE index_code = :code AND trade_date >= :start AND trade_date <= :end
            ORDER BY trade_date ASC
        """
        try:
            with get_contract_engine().connect() as conn:
                df_idx = pd.read_sql(text(sql_idx), conn, params={"code": index_code, "start": q_start, "end": q_end})
        except Exception:
            df_idx = pd.DataFrame()

        if not df_idx.empty:
            idx_name = str(df_idx["index_name"].iloc[-1] or index_code)
            df_idx["trade_date"] = pd.to_datetime(df_idx["trade_date"]).dt.normalize()
            df_idx = df_idx.drop_duplicates(subset=["trade_date"], keep="last").set_index("trade_date")
            present_ratio = sum(1 for d in norm_targets if d in df_idx.index) / max(1, len(norm_targets))
            if present_ratio >= 0.95:
                all_needed = [pd.Timestamp(anchor_prev_date).normalize()] + norm_targets
                aligned = df_idx.reindex(all_needed).ffill().bfill()
                if not aligned["close"].isna().any():
                    prev_c = float(aligned["close"].iloc[0])
                    sub = aligned.iloc[1:]
                    sim = simulate_execution(
                        dates=[pd.Timestamp(d) for d in target_dates],
                        opens=sub["open"].astype(float).to_numpy(),
                        closes=sub["close"].astype(float).to_numpy(),
                        prev_close_anchor=prev_c,
                        target_positions=np.ones(len(target_dates), dtype=float),
                        market="index",
                        symbol=index_code,
                        exec_mode="close_to_close",
                        apply_costs=False,
                        initial_pos=1.0,
                    )
                    return f"{idx_name}({index_code})", sim

    # Complete gap-free daily All-A Equal-Weight benchmark from cnstock_kline_day
    sql_ew = """
        SELECT (trade_time AT TIME ZONE 'Asia/Shanghai')::date AS trade_date,
               COUNT(*) AS n_stocks,
               AVG(close_price / pre_close - 1.0) AS ew_ret
        FROM public.cnstock_kline_day
        WHERE trade_time >= :start AND trade_time <= :end
          AND suspension = 0 AND pre_close > 0 AND close_price > 0
          AND ABS(close_price / pre_close - 1.0) <= 0.22
        GROUP BY 1
        ORDER BY 1 ASC
    """
    try:
        with get_contract_engine().connect() as conn:
            df_ew = pd.read_sql(text(sql_ew), conn, params={"start": q_start, "end": q_end})
    except Exception:
        return None
    if df_ew.empty:
        return None

    df_ew["trade_date"] = pd.to_datetime(df_ew["trade_date"]).dt.normalize()
    df_ew = df_ew.set_index("trade_date")
    rets = df_ew["ew_ret"].reindex(norm_targets).fillna(0.0).astype(float).to_numpy()
    synth_closes = 1000.0 * np.cumprod(1.0 + rets)
    synth_opens = np.concatenate([[1000.0], synth_closes[:-1]])
    sim_ew = simulate_execution(
        dates=[pd.Timestamp(d) for d in target_dates],
        opens=synth_opens,
        closes=synth_closes,
        prev_close_anchor=1000.0,
        target_positions=np.ones(len(target_dates), dtype=float),
        market="index",
        symbol="ALL_A_EW",
        exec_mode="close_to_close",
        apply_costs=False,
        initial_pos=1.0,
    )
    return "全A等权指数(BM)", sim_ew


def extract_or_load_kronos_window(
    *,
    full_df: pd.DataFrame,
    target_indices: list[int],
    market: str,
    symbol: str,
    timeframe: str,
    horizon: int,
    lookback: int,
    model_key: str,
    sample_count: int = 2,
    temperature: float = 0.6,
    force_reextract: bool = False,
    kronos_url: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cached Kronos causal features for `target_indices`, calling LAN Kronos server only for misses."""
    n_bars = len(full_df)
    idx_timestamps = pd.to_datetime(full_df.index)
    iso_timestamps = [_format_bar_iso(ts, market) for ts in idx_timestamps]

    opens_arr = full_df["open"].to_numpy(dtype=float)
    highs_arr = full_df["high"].to_numpy(dtype=float)
    lows_arr = full_df["low"].to_numpy(dtype=float)
    closes_arr = full_df["close"].to_numpy(dtype=float)
    vols_arr = full_df["volume"].to_numpy(dtype=float)
    amts_arr = (
        pd.to_numeric(full_df["amount"], errors="coerce")
        .fillna(full_df["close"] * full_df["volume"])
        .to_numpy(dtype=float)
        if "amount" in full_df.columns
        else (closes_arr * vols_arr)
    )
    vol_ma20_arr = pd.to_numeric(full_df["vol_ma20"], errors="coerce").to_numpy(dtype=float)

    # Resolve model key & context limit; check cache before connecting if model_key != "auto"
    client = KronosClient(base_url=kronos_url)
    resolved_key = model_key if model_key != "auto" else "kronos-base"
    ctx_limit = 2048 if "mini" in resolved_key else 512
    eff_lookback = max(60, min(int(lookback), ctx_limit - horizon - 4, 400))

    cache_path = _cache_file_path(resolved_key, market, symbol, timeframe, eff_lookback, horizon)
    cache_map: dict[str, Any] = {} if force_reextract else _load_json_cache(cache_path)

    missing_positions = [
        bar_i
        for bar_i in target_indices
        if not (isinstance(cache_map.get(iso_timestamps[bar_i], {}).get("features"), dict))
    ]

    active_model_info: dict[str, Any] = {"key": resolved_key, "device": "cache", "context_length": ctx_limit}
    if missing_positions or model_key == "auto":
        st = client.ensure_ready(preferred_model=None if model_key == "auto" else model_key)
        active_model_info = st.get("current_model") or active_model_info
        resolved_key = str(active_model_info.get("key") or resolved_key)
        ctx_limit = int(active_model_info.get("context_length") or ctx_limit)
        eff_lookback = max(60, min(int(lookback), ctx_limit - horizon - 4, 400))
        cache_path = _cache_file_path(resolved_key, market, symbol, timeframe, eff_lookback, horizon)
        cache_map = {} if force_reextract else _load_json_cache(cache_path)

    all_kline_records: list[dict[str, Any]] | None = None
    newly_extracted = 0
    cached_hits = 0
    kronos_rows: list[dict[str, float]] = []

    t0 = time.perf_counter()
    total_targets = len(target_indices)
    for pos, bar_i in enumerate(target_indices):
        bar_key = iso_timestamps[bar_i]
        entry = cache_map.get(bar_key)
        if entry and isinstance(entry.get("features"), dict):
            kronos_rows.append(entry["features"])
            cached_hits += 1
            continue

        if all_kline_records is None:
            all_kline_records = [
                {
                    "timestamp": iso_timestamps[i],
                    "open": float(opens_arr[i]),
                    "high": float(highs_arr[i]),
                    "low": float(lows_arr[i]),
                    "close": float(closes_arr[i]),
                    "volume": float(vols_arr[i]),
                    "amount": float(amts_arr[i]),
                }
                for i in range(n_bars)
            ]

        lb_start = max(0, bar_i - eff_lookback + 1)
        hist_slice = all_kline_records[lb_start : bar_i + 1]
        fut_ts = _generate_future_timestamps(idx_timestamps[bar_i], market, timeframe, horizon)

        res = client.predict_klines(
            hist_slice,
            lookback=len(hist_slice),
            pred_len=horizon,
            interval=timeframe if market == "crypto" else "1d",
            future_timestamps=fut_ts,
            temperature=temperature,
            top_p=0.9,
            sample_count=sample_count,
        )
        preds = res.get("prediction_results") or []
        vma_i = float(vol_ma20_arr[bar_i]) if math.isfinite(vol_ma20_arr[bar_i]) else None
        feats = extract_kronos_features_from_preds(closes_arr[bar_i], vma_i, preds)
        cache_map[bar_key] = {"features": feats, "pred_klines": preds}
        kronos_rows.append(feats)
        newly_extracted += 1

        if newly_extracted == 1 or newly_extracted % 15 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  [Kronos {resolved_key}] 已提取无未来滚动特征 {pos + 1}/{total_targets} "
                f"(新增 {newly_extracted}, 缓存命中 {cached_hits}, 耗时 {elapsed:.1f}s) · {bar_key[:10]}",
                flush=True,
            )
        if newly_extracted % 20 == 0:
            _save_json_cache(cache_path, cache_map)

    if newly_extracted > 0:
        _save_json_cache(cache_path, cache_map)

    meta = {
        "model_key": resolved_key,
        "model_info": active_model_info,
        "lookback": eff_lookback,
        "cache_path": str(cache_path),
        "cached_hits": cached_hits,
        "newly_extracted": newly_extracted,
    }
    return pd.DataFrame(kronos_rows), meta


def plot_simulation_curves(
    *,
    symbol: str,
    display_name: str,
    model_key: str,
    curves: dict[str, pd.DataFrame],
    out_png: Path,
) -> None:
    """Render a high-DPI 2-panel equity & drawdown comparison chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "Droid Sans Fallback",
        "AR PL UMing CN",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax_eq, ax_dd) = plt.subplots(
        2,
        1,
        figsize=(13.5, 8.2),
        dpi=160,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax_eq, ax_dd):
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.28, color="#64748b")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    palette = [
        ("单用 Kronos 低换手② EMA2非对称(净)", "#22c55e", 2.6, "-"),
        ("单用 Kronos 低换手① EMA2三态(净)", "#14b8a6", 2.1, "-."),
        ("单用 Kronos 三态择时(净)", "#fb7185", 1.8, ":"),
        ("Kronos+LightGBM 规则① 三态择时(净)", "#38bdf8", 2.0, "-"),
        ("Kronos+LightGBM 规则② 正收益择时(净)", "#a78bfa", 1.6, "--"),
        ("一直持有标的 Buy&Hold(净)", "#f59e0b", 2.2, "-"),
    ]

    sample_df = next(iter(curves.values()))
    x = np.arange(len(sample_df))
    dates = sample_df["date"].tolist()

    # Add broad-market benchmark if present
    for k_name in curves:
        if k_name.startswith("宽基基准 "):
            palette.append((k_name, "#94a3b8", 1.7, "--"))

    for name, color, lw, ls in palette:
        if name not in curves:
            continue
        df_c = curves[name]
        ret_pct = (df_c["equity_net"].to_numpy(dtype=float) - 1.0) * 100.0
        dd_pct = df_c["drawdown_net"].to_numpy(dtype=float) * 100.0
        final_ret = ret_pct[-1]
        ax_eq.plot(x, ret_pct, label=f"{name} ({final_ret:+.2f}%)", color=color, linewidth=lw, linestyle=ls)
        ax_dd.plot(x, dd_pct, color=color, linewidth=max(1.2, lw * 0.75), linestyle=ls, alpha=0.9)

    # Shade active position intervals for Low-Turnover Pure Kronos (Asymmetric EMA)
    primary_key = "单用 Kronos 低换手② EMA2非对称(净)"
    if primary_key in curves:
        pos = curves[primary_key]["pos"].to_numpy(dtype=float)
        for i in range(len(pos)):
            if pos[i] > 0.5:
                ax_eq.axvspan(i - 0.5, i + 0.5, color="#22c55e", alpha=0.06, lw=0)

    ax_eq.axhline(0.0, color="#475569", linewidth=1.0)
    ax_eq.set_title(
        f"{display_name} ({symbol}) · 过去 {len(dates)} 个交易日模拟收益对比 ({dates[0]} → {dates[-1]}) · {model_key} + LightGBM",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax_eq.set_ylabel("累计净收益率 (%)", color="#e2e8f0", fontsize=10.5)
    leg = ax_eq.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9.2)
    for txt in leg.get_texts():
        txt.set_color("#f1f5f9")

    ax_dd.axhline(0.0, color="#475569", linewidth=0.8)
    ax_dd.set_ylabel("净值回撤 (%)", color="#e2e8f0", fontsize=10.5)

    tick_step = max(1, len(dates) // 10)
    tick_idxs = list(range(0, len(dates), tick_step))
    if tick_idxs[-1] != len(dates) - 1:
        tick_idxs.append(len(dates) - 1)
    ax_dd.set_xticks(tick_idxs)
    ax_dd.set_xticklabels([dates[i] for i in tick_idxs], rotation=25, ha="right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_single_symbol_simulation(
    *,
    market: str = "cnstock",
    symbol: str = "002594",
    timeframe: str = "1d",
    test_days: int = 90,
    train_init_bars: int = 105,
    horizon: int = 5,
    lookback: int = 240,
    model_key: str = "kronos-base",
    train_window_mode: str = "expanding",
    rolling_train_size: int = 135,
    retrain_every: int = 1,
    exec_mode: str = "next_open",
    pos_ret_threshold: float = 0.0,
    cost_buffer_threshold: float = 0.30,
    stance_ret_threshold: float = 0.60,
    stance_prob_threshold: float = 55.0,
    kronos_ema_span: int = 2,
    kronos_asym_entry: float = 0.50,
    kronos_asym_exit: float = -0.80,
    benchmark_index: str = "000300",
    sample_count: int = 2,
    temperature: float = 0.6,
    force_reextract: bool = False,
    kronos_url: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run end-to-end 90-trading-day causal simulation for one symbol and write Markdown/CSV/PNG."""
    mkt = "crypto" if market.strip().lower() == "crypto" else "cnstock"
    tf = timeframe.strip().lower() if mkt == "crypto" else "1d"
    sym = symbol.strip().upper() if mkt == "crypto" else symbol.strip()
    ann_factor = 365.0 if mkt == "crypto" else 252.0

    # 1. Load clean K-line & compute full causal indicator frame
    if mkt == "cnstock":
        raw = read_cnstock_kline_day(sym)
        clean_df, qc = prepare_clean_kline_frame(raw, sym)
        if clean_df.empty:
            raise ValueError(qc.get("reason") or f"未找到 A 股 {sym} 的有效前复权日线数据")
        meta = _load_security_metadata([sym]).get(sym, {})
        display_name = meta.get("stock_name") or sym
        full_df, _ = compute_full_indicators_from_frame(clean_df)
        date_fmt = "%Y-%m-%d"
    else:
        clean_df, qc = _load_crypto_kline_and_derivatives(sym, tf)
        if clean_df.empty:
            raise ValueError(qc.get("reason") or f"未找到加密交易对 {sym} ({tf}) 的有效 K 线数据")
        display_name = sym
        base_df, _ = compute_full_indicators_from_frame(clean_df)
        full_df = _enrich_crypto_specific_indicators(base_df, tf)
        date_fmt = SUPPORTED_TIMEFRAMES[tf]["date_fmt"]

    n_bars = len(full_df)
    # Total Kronos feature bars needed:
    # train_init_bars (purged samples at first decision day) + horizon (embargo) + test_days (90 return days)
    # Plus latest bar (n_bars - 1) is automatically the 90th return day, while decision bars are [n_bars - test_days - 1 .. n_bars - 2].
    total_window = train_init_bars + horizon + test_days
    min_warmup_idx = 60
    if n_bars < min_warmup_idx + total_window:
        raise ValueError(
            f"{sym} 历史 K 线总数 ({n_bars}) 不足以支撑 {min_warmup_idx} 指标预热 + {total_window} 滚动特征与测试窗口"
        )

    start_idx = n_bars - total_window
    target_indices = list(range(start_idx, n_bars))

    print(
        f"\n▶ 开始模拟 {display_name} ({sym}, {mkt}/{tf}) · 测试区间={test_days}个交易日 · "
        f"初始无未来训练样本={train_init_bars} · 隔离带H={horizon} · 总特征窗口={total_window}根",
        flush=True,
    )

    # 2. Extract / load causal Kronos features across target_indices
    kronos_df, kr_meta = extract_or_load_kronos_window(
        full_df=full_df,
        target_indices=target_indices,
        market=mkt,
        symbol=sym,
        timeframe=tf,
        horizon=horizon,
        lookback=lookback,
        model_key=model_key,
        sample_count=sample_count,
        temperature=temperature,
        force_reextract=force_reextract,
        kronos_url=kronos_url,
    )
    resolved_model = kr_meta["model_key"]
    print(
        f"  [特征就绪] 模型={resolved_model} · 缓存命中={kr_meta['cached_hits']} · 新增推理={kr_meta['newly_extracted']}",
        flush=True,
    )

    trad_full = build_traditional_feature_frame(full_df, is_crypto=(mkt == "crypto"))
    trad_sub = trad_full.iloc[target_indices].reset_index(drop=True)
    combined_features = pd.concat([kronos_df, trad_sub], axis=1)

    idx_timestamps = pd.to_datetime(full_df.index)
    window_timestamps = [idx_timestamps[i] for i in target_indices]
    window_date_strs = [ts.strftime(date_fmt) for ts in window_timestamps]
    window_opens = full_df["open"].to_numpy(dtype=float)[target_indices]
    window_closes = full_df["close"].to_numpy(dtype=float)[target_indices]
    window_susp = (
        pd.to_numeric(full_df["suspension"], errors="coerce").fillna(0).to_numpy(dtype=int)[target_indices]
        if "suspension" in full_df.columns
        else np.zeros(total_window, dtype=int)
    )

    # Local indices within [0 .. total_window - 1]:
    # Test return bars tau: [total_window - test_days .. total_window - 1]  (length = test_days = 90)
    # Decision bars t = tau - 1: [total_window - test_days - 1 .. total_window - 2] (length = 90)
    # We also evaluate t_latest = total_window - 1 for live next-day stance display.
    first_test_local = total_window - test_days
    decision_local_indices = list(range(first_test_local - 1, total_window - 1))
    all_eval_indices = decision_local_indices + [total_window - 1]

    all_steps, forecast_diag = run_causal_walkforward_predictions(
        combined_features,
        window_closes,
        window_date_strs,
        decision_indices=all_eval_indices,
        horizon=horizon,
        train_window_mode=train_window_mode,
        rolling_train_size=rolling_train_size,
        retrain_every=retrain_every,
        stance_ret_thr=stance_ret_threshold,
        stance_prob_thr=stance_prob_threshold,
    )
    sim_steps = all_steps[:-1]  # Exact 90 decision steps for the 90 test return days
    live_step = all_steps[-1]   # Today's post-close forecast for upcoming trading day

    test_dates = window_timestamps[first_test_local:]
    test_opens = window_opens[first_test_local:]
    test_closes = window_closes[first_test_local:]
    test_susp = window_susp[first_test_local:]
    prev_close_anchor = float(window_closes[first_test_local - 1])
    prev_date_anchor = window_timestamps[first_test_local - 1]

    hyb_rets = np.array([s.hybrid_ret_pct for s in sim_steps], dtype=float)
    hyb_probs = np.array([s.hybrid_bull_prob_pct for s in sim_steps], dtype=float)
    hyb_stances = [s.hybrid_stance for s in sim_steps]

    trd_rets = np.array([s.trad_ret_pct for s in sim_steps], dtype=float)
    trd_stances = [s.trad_stance for s in sim_steps]

    kr_rets = np.array([s.kronos_ret_pct for s in sim_steps], dtype=float)
    kr_stances = [s.kronos_stance for s in sim_steps]

    # Causal EMA over the entire 200-bar Kronos forecast series so decision bar 0 already has causal warmup
    kr_all_rets = combined_features["kronos_ret_h_pct"].to_numpy(dtype=float)
    kr_all_ema = compute_causal_ema(kr_all_rets, span=kronos_ema_span)
    kr_ema_sim = kr_all_ema[decision_local_indices]
    kr_ema_live = float(kr_all_ema[total_window - 1])

    # 3. Build Target Position Vectors (decided at t = tau - 1 close, zero lookahead)
    pos_bh = np.ones(test_days, dtype=float)
    pos_hyb_stance = build_stance_hysteresis_targets(hyb_stances, initial_pos=0.0)
    pos_hyb_posret = build_threshold_targets(hyb_rets, threshold_pct=pos_ret_threshold)
    pos_hyb_costbuf = build_threshold_targets(hyb_rets, threshold_pct=cost_buffer_threshold)
    pos_kr_posret = build_threshold_targets(kr_rets, threshold_pct=pos_ret_threshold)
    pos_kr_stance = build_stance_hysteresis_targets(kr_stances, initial_pos=0.0)
    pos_kr_ema_sym = build_asymmetric_hysteresis_targets(
        kr_ema_sim,
        entry_thr=stance_ret_threshold,
        exit_thr=-stance_ret_threshold,
        initial_pos=0.0,
    )
    pos_kr_ema_asym = build_asymmetric_hysteresis_targets(
        kr_ema_sim,
        entry_thr=kronos_asym_entry,
        exit_thr=kronos_asym_exit,
        initial_pos=0.0,
    )
    pos_trd_stance = build_stance_hysteresis_targets(trd_stances, initial_pos=0.0)
    pos_trd_posret = build_threshold_targets(trd_rets, threshold_pct=pos_ret_threshold)

    def _run_sim(targets: np.ndarray, *, init_p: float = 0.0, mode: str = exec_mode, costs: bool = True) -> pd.DataFrame:
        return simulate_execution(
            dates=test_dates,
            opens=test_opens,
            closes=test_closes,
            prev_close_anchor=prev_close_anchor,
            target_positions=targets,
            market=mkt,
            symbol=sym,
            suspensions=test_susp,
            exec_mode=mode,
            apply_costs=costs,
            initial_pos=init_p,
        )

    # Buy & Hold:
    # - Net realistic entry at Day 1 open (initial_pos=0 -> buys at Day 1 open paying 1x buy_cost, holds to Day 90 close)
    # - Pure passive quote return (initial_pos=1, close_to_close, no cost: close[N-1]/close[N-91] - 1)
    curves: dict[str, pd.DataFrame] = {
        "一直持有标的 Buy&Hold(净)": _run_sim(pos_bh, init_p=0.0, mode=exec_mode, costs=True),
        "一直持有标的(区间收盘涨跌·无成本)": _run_sim(pos_bh, init_p=1.0, mode="close_to_close", costs=False),
        "单用 Kronos 低换手② EMA2非对称(净)": _run_sim(pos_kr_ema_asym),
        "单用 Kronos 低换手① EMA2三态(净)": _run_sim(pos_kr_ema_sym),
        "单用 Kronos 三态择时(净)": _run_sim(pos_kr_stance),
        "单用 Kronos 直出择时(净)": _run_sim(pos_kr_posret),
        "Kronos+LightGBM 规则① 三态择时(净)": _run_sim(pos_hyb_stance),
        "Kronos+LightGBM 规则② 正收益择时(净)": _run_sim(pos_hyb_posret),
        "Kronos+LightGBM 规则②b 扣费缓冲择时(净)": _run_sim(pos_hyb_costbuf),
        "单用传统因子 LightGBM 三态(净)": _run_sim(pos_trd_stance),
        "单用传统因子 LightGBM 正收益(净)": _run_sim(pos_trd_posret),
    }

    idx_benchmark_label: str | None = None
    if mkt == "cnstock" and benchmark_index:
        bm_loaded = _load_cn_benchmark_index(benchmark_index, test_dates, prev_date_anchor)
        if bm_loaded is not None:
            idx_benchmark_label, bm_sim = bm_loaded
            curves[f"宽基基准 {idx_benchmark_label}"] = bm_sim

    summaries: dict[str, dict[str, Any]] = {
        name: summarize_simulation(df_c, ann_factor=ann_factor) for name, df_c in curves.items()
    }
    bh_net_ret = summaries["一直持有标的 Buy&Hold(净)"]["net_return_pct"]
    idx_net_ret = summaries[f"宽基基准 {idx_benchmark_label}"]["net_return_pct"] if idx_benchmark_label else None

    for name, st in summaries.items():
        st["excess_vs_bh_pct"] = round(st["net_return_pct"] - bh_net_ret, 2)
        st["excess_vs_idx_pct"] = round(st["net_return_pct"] - idx_net_ret, 2) if idx_net_ret is not None else None

    # 4. Build Daily Ledger DataFrame (90 rows)
    c_r1 = curves["Kronos+LightGBM 规则① 三态择时(净)"]
    c_r2 = curves["Kronos+LightGBM 规则② 正收益择时(净)"]
    c_kr_low1 = curves["单用 Kronos 低换手① EMA2三态(净)"]
    c_kr_low2 = curves["单用 Kronos 低换手② EMA2非对称(净)"]
    c_bh = curves["一直持有标的 Buy&Hold(净)"]
    ledger_df = pd.DataFrame(
        {
            "trade_date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in test_dates],
            "signal_from_date": [s.decision_date for s in sim_steps],
            "train_samples": [s.train_samples for s in sim_steps],
            "open": np.round(test_opens, 4),
            "close": np.round(test_closes, 4),
            "stock_cc_ret_pct": np.round(
                (test_closes / np.concatenate([[prev_close_anchor], test_closes[:-1]]) - 1.0) * 100.0, 3
            ),
            "kronos_pred_h_ret_pct": np.round(kr_rets, 3),
            "kronos_ema_h_ret_pct": np.round(kr_ema_sim, 3),
            "trad_pred_h_ret_pct": np.round(trd_rets, 3),
            "hybrid_pred_h_ret_pct": np.round(hyb_rets, 3),
            "hybrid_bull_prob_pct": np.round(hyb_probs, 2),
            "hybrid_stance": hyb_stances,
            "kronos_low1_pos": c_kr_low1["pos"].to_numpy(dtype=float),
            "kronos_low1_equity_net": np.round(c_kr_low1["equity_net"].to_numpy(dtype=float), 5),
            "kronos_low2_pos": c_kr_low2["pos"].to_numpy(dtype=float),
            "kronos_low2_daily_net_ret_pct": np.round(c_kr_low2["ret_net"].to_numpy(dtype=float) * 100.0, 3),
            "kronos_low2_equity_net": np.round(c_kr_low2["equity_net"].to_numpy(dtype=float), 5),
            "rule1_stance_pos": c_r1["pos"].to_numpy(dtype=float),
            "rule1_daily_net_ret_pct": np.round(c_r1["ret_net"].to_numpy(dtype=float) * 100.0, 3),
            "rule1_equity_net": np.round(c_r1["equity_net"].to_numpy(dtype=float), 5),
            "rule2_posret_pos": c_r2["pos"].to_numpy(dtype=float),
            "rule2_daily_net_ret_pct": np.round(c_r2["ret_net"].to_numpy(dtype=float) * 100.0, 3),
            "rule2_equity_net": np.round(c_r2["equity_net"].to_numpy(dtype=float), 5),
            "bh_equity_net": np.round(c_bh["equity_net"].to_numpy(dtype=float), 5),
        }
    )

    # 5. Save Report, CSV, and Plot
    report_dir = out_dir or (REPO_ROOT / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    safe_sym = sym.replace("/", "_")
    stem = f"kronos_lgbm_{test_days}d_sim_{safe_sym}_{resolved_model}"
    out_md = report_dir / f"{stem}.md"
    out_csv = report_dir / f"{stem}.csv"
    out_png = report_dir / f"{stem}.png"

    ledger_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    plot_simulation_curves(
        symbol=sym,
        display_name=display_name,
        model_key=resolved_model,
        curves=curves,
        out_png=out_png,
    )

    md_text = _render_markdown_report(
        symbol=sym,
        display_name=display_name,
        market=mkt,
        timeframe=tf,
        test_days=test_days,
        horizon=horizon,
        lookback=kr_meta["lookback"],
        model_key=resolved_model,
        train_window_mode=train_window_mode,
        train_init_bars=train_init_bars,
        exec_mode=exec_mode,
        pos_ret_threshold=pos_ret_threshold,
        cost_buffer_threshold=cost_buffer_threshold,
        stance_ret_threshold=stance_ret_threshold,
        stance_prob_threshold=stance_prob_threshold,
        kronos_ema_span=kronos_ema_span,
        kronos_asym_entry=kronos_asym_entry,
        kronos_asym_exit=kronos_asym_exit,
        kr_ema_live=kr_ema_live,
        prev_date_anchor=pd.Timestamp(prev_date_anchor).strftime("%Y-%m-%d"),
        prev_close_anchor=prev_close_anchor,
        start_date=pd.Timestamp(test_dates[0]).strftime("%Y-%m-%d"),
        end_date=pd.Timestamp(test_dates[-1]).strftime("%Y-%m-%d"),
        start_open=float(test_opens[0]),
        end_close=float(test_closes[-1]),
        summaries=summaries,
        idx_benchmark_label=idx_benchmark_label,
        forecast_diag=forecast_diag,
        ledger_df=ledger_df,
        live_step=live_step,
        out_csv=out_csv,
        out_png=out_png,
    )
    out_md.write_text(md_text, encoding="utf-8")

    return {
        "symbol": sym,
        "display_name": display_name,
        "model_key": resolved_model,
        "period": f"{pd.Timestamp(test_dates[0]).strftime('%Y-%m-%d')} -> {pd.Timestamp(test_dates[-1]).strftime('%Y-%m-%d')}",
        "summaries": summaries,
        "forecast_diagnostics": forecast_diag,
        "live_next_signal": live_step,
        "files": {
            "markdown": str(out_md),
            "csv": str(out_csv),
            "png": str(out_png),
        },
    }


def _extract_trade_segments(ledger_df: pd.DataFrame, pos_col: str, eq_col: str) -> list[dict[str, Any]]:
    """Extract contiguous long holding intervals for human-readable trade inspection."""
    segs: list[dict[str, Any]] = []
    in_pos = False
    start_i = 0
    entry_eq = 1.0
    n = len(ledger_df)
    pos_arr = ledger_df[pos_col].to_numpy(dtype=float)
    eq_arr = ledger_df[eq_col].to_numpy(dtype=float)

    for i in range(n):
        prev_eq = 1.0 if i == 0 else float(eq_arr[i - 1])
        if not in_pos and pos_arr[i] > 0.5:
            in_pos = True
            start_i = i
            entry_eq = prev_eq
        elif in_pos and pos_arr[i] <= 0.5:
            segs.append(
                {
                    "entry_date": str(ledger_df["trade_date"].iloc[start_i]),
                    "exit_date": str(ledger_df["trade_date"].iloc[i]),
                    "hold_days": i - start_i,
                    "entry_open": float(ledger_df["open"].iloc[start_i]),
                    "exit_open": float(ledger_df["open"].iloc[i]),
                    "net_ret_pct": round((float(eq_arr[i]) / entry_eq - 1.0) * 100.0, 2),
                    "status": "已平仓",
                }
            )
            in_pos = False
    if in_pos:
        segs.append(
            {
                "entry_date": str(ledger_df["trade_date"].iloc[start_i]),
                "exit_date": str(ledger_df["trade_date"].iloc[-1]),
                "hold_days": n - start_i,
                "entry_open": float(ledger_df["open"].iloc[start_i]),
                "exit_open": float(ledger_df["close"].iloc[-1]),
                "net_ret_pct": round((float(eq_arr[-1]) / entry_eq - 1.0) * 100.0, 2),
                "status": "期末持仓中(按收盘计)",
            }
        )
    return segs


def _render_markdown_report(
    *,
    symbol: str,
    display_name: str,
    market: str,
    timeframe: str,
    test_days: int,
    horizon: int,
    lookback: int,
    model_key: str,
    train_window_mode: str,
    train_init_bars: int,
    exec_mode: str,
    pos_ret_threshold: float,
    cost_buffer_threshold: float,
    stance_ret_threshold: float,
    stance_prob_threshold: float,
    kronos_ema_span: int,
    kronos_asym_entry: float,
    kronos_asym_exit: float,
    kr_ema_live: float,
    prev_date_anchor: str,
    prev_close_anchor: float,
    start_date: str,
    end_date: str,
    start_open: float,
    end_close: float,
    summaries: dict[str, dict[str, Any]],
    idx_benchmark_label: str | None,
    forecast_diag: dict[str, Any],
    ledger_df: pd.DataFrame,
    live_step: WalkForwardStepPrediction,
    out_csv: Path,
    out_png: Path,
) -> str:
    exec_desc = (
        "T 日收盘出信号 → T+1 次日开盘价撮合成交（含停牌/开盘涨跌停不可成交检查），日终按收盘价盯市"
        if exec_mode == "next_open"
        else "T 日收盘出信号 → T+1 收盘对收盘日收益计价"
    )
    cost_desc = (
        "买入 0.125%（万2.5佣金 + 千1滑点），卖出 0.175%（万2.5佣金 + 千1滑点 + 万5印花税）"
        if market == "cnstock"
        else "单边 0.10%（千1手续费+滑点）"
    )

    lines: list[str] = [
        f"# {display_name} (`{symbol}`) · 过去 {test_days} 个交易日 Kronos + LightGBM 模拟收益对比报告",
        "",
        f"- **生成时间**：`{datetime.now().isoformat(timespec='seconds')}`",
        f"- **测算区间**：`{start_date}` → `{end_date}`（共 **{test_days}** 个交易日；锚定前收盘 `{prev_date_anchor}` = `{prev_close_anchor:.2f}`，首日开盘 `{start_open:.2f}`，期末收盘 `{end_close:.2f}`）",
        f"- **预测架构**：`{model_key}`（无未来滚动回看 `{lookback}` 根，前瞻步长 `H={horizon}` 根，提取 14 维形态因子） + `LightGBM`（融合 27 维因果传统量价/状态因子，Huber 回归 + 二分类方向概率）",
        f"- **严格防未来函数（Zero-Lookahead）**：每个决策日 `t` 收盘重训模型时，仅使用 `s <= t - {horizon}` 的已完全兑现样本（初始 `{train_init_bars}` 样本，`{train_window_mode}` 滚动重训），严格隔离最近 `{horizon}` 根未到期标签",
        f"- **撮合与成本口径**：{exec_desc}；交易成本按 `{cost_desc}` 扣除",
        "",
        "## 一、 核心收益与风险指标对比（90 个交易日）",
        "",
    ]

    has_idx = idx_benchmark_label is not None
    if has_idx:
        lines.append(
            f"| 策略 / 基准 | 净收益率 | 毛收益率 | 超额(vs一直持有) | 超额(vs{idx_benchmark_label}) | 年化净收益 | 最大回撤 | 夏普 | 卡玛 | 持仓率(天数) | 调仓次数 | 波段胜率(段数) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append(
            "| 策略 / 基准 | 净收益率 | 毛收益率 | 超额(vs一直持有) | 年化净收益 | 最大回撤 | 夏普 | 卡玛 | 持仓率(天数) | 调仓次数 | 波段胜率(段数) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    ordered_keys = [
        "一直持有标的 Buy&Hold(净)",
        "一直持有标的(区间收盘涨跌·无成本)",
    ]
    if has_idx:
        ordered_keys.append(f"宽基基准 {idx_benchmark_label}")
    ordered_keys += [
        "单用 Kronos 低换手② EMA2非对称(净)",
        "单用 Kronos 低换手① EMA2三态(净)",
        "单用 Kronos 三态择时(净)",
        "单用 Kronos 直出择时(净)",
        "Kronos+LightGBM 规则① 三态择时(净)",
        "Kronos+LightGBM 规则② 正收益择时(净)",
        "Kronos+LightGBM 规则②b 扣费缓冲择时(净)",
        "单用传统因子 LightGBM 三态(净)",
        "单用传统因子 LightGBM 正收益(净)",
    ]

    highlight_keys = {
        "一直持有标的 Buy&Hold(净)",
        "单用 Kronos 低换手② EMA2非对称(净)",
        "单用 Kronos 低换手① EMA2三态(净)",
        "Kronos+LightGBM 规则① 三态择时(净)",
    }

    for name in ordered_keys:
        if name not in summaries:
            continue
        s = summaries[name]
        rt_str = (
            f"{s['roundtrip_win_rate_pct']:.1f}% ({s['roundtrips']}段)"
            if s["roundtrip_win_rate_pct"] is not None
            else "0段"
        )
        exp_str = f"{s['exposure_pct']:.1f}% ({s['active_days']}d)"
        bold = "**" if name in highlight_keys else ""
        if has_idx:
            lines.append(
                f"| {bold}{name}{bold} | {bold}{s['net_return_pct']:+.2f}%{bold} | {s['gross_return_pct']:+.2f}% | "
                f"{bold}{s['excess_vs_bh_pct']:+.2f}%{bold} | {s['excess_vs_idx_pct']:+.2f}% | "
                f"{s['ann_return_pct']:+.2f}% | {s['max_drawdown_pct']:.2f}% | {s['sharpe']:.2f} | {s['calmar']:.2f} | "
                f"{exp_str} | {s['trade_count']} | {rt_str} |"
            )
        else:
            lines.append(
                f"| {bold}{name}{bold} | {bold}{s['net_return_pct']:+.2f}%{bold} | {s['gross_return_pct']:+.2f}% | "
                f"{bold}{s['excess_vs_bh_pct']:+.2f}%{bold} | "
                f"{s['ann_return_pct']:+.2f}% | {s['max_drawdown_pct']:.2f}% | {s['sharpe']:.2f} | {s['calmar']:.2f} | "
                f"{exp_str} | {s['trade_count']} | {rt_str} |"
            )

    lines += [
        "",
        "> **规则说明**：",
        f"> - **单用 Kronos 低换手② EMA2非对称**：对 Kronos 预测未来 `{horizon}` 日涨幅做因果 `EMA(span={kronos_ema_span})` 指数降噪（抑制单日随机采样抖动），`≥ {kronos_asym_entry:+.2f}%` 看多建仓、`≤ {kronos_asym_exit:+.2f}%` 看空清仓（含非对称摩擦成本缓冲带），中间维持原仓位。",
        f"> - **单用 Kronos 低换手① EMA2三态**：仅做因果 `EMA(span={kronos_ema_span})` 降噪，阈值保持原版对称 `±{stance_ret_threshold:.2f}%`（零阈值改动纯降噪对照）。",
        f"> - **规则① 终端三态择时（Kronos+LightGBM）**：预测涨幅 `≥ +{stance_ret_threshold:.2f}%` 且上涨概率 `≥ {stance_prob_threshold:.1f}%` 建仓；`≤ -{stance_ret_threshold:.2f}%` 且概率 `≤ {100.0 - stance_prob_threshold:.1f}%` 清仓。",
        f"> - **规则② 正收益择时**：预测未来 `{horizon}` 日涨幅 `> {pos_ret_threshold:+.2f}%` 即持仓，否则空仓。",
        f"> - **规则②b 扣费缓冲择时**：预测未来 `{horizon}` 日涨幅 `> {cost_buffer_threshold:+.2f}%` 即持仓，否则空仓。",
        "",
        f"## 二、 预测层样本外精度对比（未来 H={horizon} 日涨幅预测质量）",
        "",
        "| 预测模型 | 已兑现评估样本 | 方向命中率 (Hit Rate) | MAE (%) | RMSE (%) | Pearson IC | Spearman Rank IC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for label, key in [
        ("**Kronos + LightGBM 融合模型**", "hybrid_lgbm"),
        ("单用 Kronos 大模型直出", "pure_kronos"),
        ("单用传统量价因子 LightGBM", "trad_lgbm"),
    ]:
        m = forecast_diag[key]
        lines.append(
            f"| {label} | {m['samples']} | {m['hit_rate_pct'] if m['hit_rate_pct'] is not None else '--'}% | "
            f"{m['mae_pct'] if m['mae_pct'] is not None else '--'} | "
            f"{m['rmse_pct'] if m['rmse_pct'] is not None else '--'} | "
            f"{m['ic'] if m['ic'] is not None else '--'} | "
            f"{m['rank_ic'] if m['rank_ic'] is not None else '--'} |"
        )

    lines += [
        "",
        f"- **树模型特征增益占比**：Kronos 前瞻因子组贡献 **{forecast_diag['kronos_gain_share_pct']:.1f}%** 分裂增益，传统量价/状态因子组贡献 **{100.0 - forecast_diag['kronos_gain_share_pct']:.1f}%**。",
        "- **Top 8 核心驱动特征**："
        + "、".join(
            f"`{f['name']}` ({f['label']}, {f['importance_pct']:.1f}%)" for f in forecast_diag["top_features"][:8]
        ),
        "",
        "## 三、 核心策略波段进出场明细",
        "",
        f"### 3.0 单用 Kronos 低换手②（EMA{kronos_ema_span} + 非对称阈值 `{kronos_asym_entry:+.2f}% / {kronos_asym_exit:+.2f}%`）持仓波段",
        "",
    ]

    segs_kr2 = _extract_trade_segments(ledger_df, "kronos_low2_pos", "kronos_low2_equity_net")
    if segs_kr2:
        lines.append("| 波段 | 建仓执行日 | 平仓/截止日 | 持仓天数 | 建仓开盘价 | 平仓开盘/期末收盘 | 波段净收益 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|")
        for idx_s, sg in enumerate(segs_kr2, start=1):
            lines.append(
                f"| #{idx_s} | {sg['entry_date']} | {sg['exit_date']} | {sg['hold_days']} | "
                f"{sg['entry_open']:.2f} | {sg['exit_open']:.2f} | {sg['net_ret_pct']:+.2f}% | {sg['status']} |"
            )
    else:
        lines.append("- 过去 90 个交易日内未触发看多建仓阈值（全程空仓避险）。")

    lines += [
        "",
        "### 3.1 Kronos + LightGBM 规则①（终端三态择时）持仓波段",
        "",
    ]

    segs_r1 = _extract_trade_segments(ledger_df, "rule1_stance_pos", "rule1_equity_net")
    if segs_r1:
        lines.append("| 波段 | 建仓执行日 | 平仓/截止日 | 持仓天数 | 建仓开盘价 | 平仓开盘/期末收盘 | 波段净收益 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|")
        for idx_s, sg in enumerate(segs_r1, start=1):
            lines.append(
                f"| #{idx_s} | {sg['entry_date']} | {sg['exit_date']} | {sg['hold_days']} | "
                f"{sg['entry_open']:.2f} | {sg['exit_open']:.2f} | {sg['net_ret_pct']:+.2f}% | {sg['status']} |"
            )
    else:
        lines.append("- 过去 90 个交易日内未触发看多建仓阈值（全程空仓避险）。")

    lines += [
        "",
        "### 3.2 规则②（正收益择时）持仓波段",
        "",
    ]
    segs_r2 = _extract_trade_segments(ledger_df, "rule2_posret_pos", "rule2_equity_net")
    if segs_r2:
        lines.append("| 波段 | 建仓执行日 | 平仓/截止日 | 持仓天数 | 建仓开盘价 | 平仓开盘/期末收盘 | 波段净收益 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|")
        for idx_s, sg in enumerate(segs_r2, start=1):
            lines.append(
                f"| #{idx_s} | {sg['entry_date']} | {sg['exit_date']} | {sg['hold_days']} | "
                f"{sg['entry_open']:.2f} | {sg['exit_open']:.2f} | {sg['net_ret_pct']:+.2f}% | {sg['status']} |"
            )
    else:
        lines.append("- 过去 90 个交易日内未触发正收益建仓信号（全程空仓避险）。")

    lines += [
        "",
        f"## 四、 最新收盘（`{live_step.decision_date}`）对下一交易日的实时预测参考",
        "",
        f"- **单用 Kronos 直出未来 {horizon} 日涨幅**：`{live_step.kronos_ret_pct:+.2f}%`（`EMA{kronos_ema_span}` 平滑值：`{kr_ema_live:+.2f}%`）",
        f"- **Kronos+LightGBM 融合预测涨幅**：`{live_step.hybrid_ret_pct:+.2f}%`（纯传统 LightGBM：`{live_step.trad_ret_pct:+.2f}%`，上涨概率 `{live_step.hybrid_bull_prob_pct:.1f}%`，三态 `{live_step.hybrid_stance}`）",
        "",
        "## 五、 产出文件",
        "",
        f"- 逐日信号与净值台账 CSV：`{out_csv}`",
        f"- 净值与回撤对比图 PNG：`{out_png}`",
        "",
    ]
    return "\n".join(lines)


def _write_multi_stock_summary(results: list[dict[str, Any]], out_dir: Path, test_days: int) -> Path:
    """Write a cross-stock multi-regime comparison summary Markdown report."""
    model_key = results[0]["model_key"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"kronos_lgbm_{test_days}d_summary_{len(results)}stocks_{model_key}.md"

    strat_order = [
        "一直持有标的 Buy&Hold(净)",
        "单用 Kronos 低换手② EMA2非对称(净)",
        "单用 Kronos 低换手① EMA2三态(净)",
        "单用 Kronos 三态择时(净)",
        "单用 Kronos 直出择时(净)",
        "Kronos+LightGBM 规则① 三态择时(净)",
        "Kronos+LightGBM 规则② 正收益择时(净)",
        "Kronos+LightGBM 规则②b 扣费缓冲择时(净)",
        "单用传统因子 LightGBM 三态(净)",
        "单用传统因子 LightGBM 正收益(净)",
    ]

    lines: list[str] = [
        f"# 多标的跨牛熊 {test_days} 交易日模拟汇总对比（`{model_key}` 主引擎降换手 vs `Kronos+LightGBM` vs 一直持有）",
        "",
        f"- **生成时间**：`{datetime.now().isoformat(timespec='seconds')}`",
        f"- **覆盖标的（{len(results)} 只）**："
        + "、".join(f"{r['display_name']}(`{r['symbol']}`)" for r in results),
        "",
        "## 一、 等权组合平均指标汇总（跨牛熊整体稳健度）",
        "",
        "| 策略 / 基准 | 平均净收益 | 平均毛收益 | 平均成本损耗 | 平均超额(vs一直持有) | 平均最大回撤 | 平均夏普 | 平均持仓率 | 平均调仓次数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    highlight = {
        "一直持有标的 Buy&Hold(净)",
        "单用 Kronos 低换手② EMA2非对称(净)",
        "单用 Kronos 低换手① EMA2三态(净)",
        "单用 Kronos 三态择时(净)",
    }

    for sk in strat_order:
        items = [r["summaries"][sk] for r in results if sk in r["summaries"]]
        if not items:
            continue
        avg_net = float(np.mean([x["net_return_pct"] for x in items]))
        avg_gross = float(np.mean([x["gross_return_pct"] for x in items]))
        avg_drag = float(np.mean([x["cost_drag_pct"] for x in items]))
        avg_ex = float(np.mean([x["excess_vs_bh_pct"] for x in items]))
        avg_mdd = float(np.mean([x["max_drawdown_pct"] for x in items]))
        avg_shp = float(np.mean([x["sharpe"] for x in items]))
        avg_exp = float(np.mean([x["exposure_pct"] for x in items]))
        avg_trd = float(np.mean([x["trade_count"] for x in items]))
        b = "**" if sk in highlight else ""
        lines.append(
            f"| {b}{sk}{b} | {b}{avg_net:+.2f}%{b} | {avg_gross:+.2f}% | {avg_drag:.2f}% | "
            f"{b}{avg_ex:+.2f}%{b} | {b}{avg_mdd:.2f}%{b} | {avg_shp:.2f} | {avg_exp:.1f}% | {avg_trd:.1f} |"
        )

    lines += [
        "",
        "## 二、 逐只股票净收益率 / 最大回撤 / 调仓次数明细",
        "",
        "| 标的 | 一直持有(净/回撤) | **Kronos低换手② EMA2非对称(净/回撤/调仓)** | **Kronos低换手① EMA2三态(净/回撤/调仓)** | 原版Kronos三态(净/回撤/调仓) | Kronos+LGBM三态(净/回撤/调仓) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for r in results:
        s = r["summaries"]
        bh = s["一直持有标的 Buy&Hold(净)"]
        k2 = s["单用 Kronos 低换手② EMA2非对称(净)"]
        k1 = s["单用 Kronos 低换手① EMA2三态(净)"]
        k0 = s["单用 Kronos 三态择时(净)"]
        h1 = s["Kronos+LightGBM 规则① 三态择时(净)"]
        lines.append(
            f"| **{r['display_name']} (`{r['symbol']}`)** | `{bh['net_return_pct']:+.2f}%` / `{bh['max_drawdown_pct']:.2f}%` | "
            f"**`{k2['net_return_pct']:+.2f}%`** / `{k2['max_drawdown_pct']:.2f}%` / `{k2['trade_count']}次` | "
            f"`{k1['net_return_pct']:+.2f}%` / `{k1['max_drawdown_pct']:.2f}%` / `{k1['trade_count']}次` | "
            f"`{k0['net_return_pct']:+.2f}%` / `{k0['max_drawdown_pct']:.2f}%` / `{k0['trade_count']}次` | "
            f"`{h1['net_return_pct']:+.2f}%` / `{h1['max_drawdown_pct']:.2f}%` / `{h1['trade_count']}次` |"
        )

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Kronos + LightGBM 过去 N(默认90) 个交易日无未来滚动模拟回测程序",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--market", choices=["cnstock", "crypto"], default="cnstock", help="市场类型")
    ap.add_argument("--symbol", default="002594", help="单只标的代码（如 002594、300866、BTC/USDT）")
    ap.add_argument("--symbols", nargs="*", default=None, help="可选：批量指定多只标的代码，依次测算并输出汇总表")
    ap.add_argument("--timeframe", default="1d", help="K线周期（A股固定1d，加密货币支持 1d/4h/1h）")
    ap.add_argument("--test-days", type=int, default=90, help="回测测算交易日数量")
    ap.add_argument("--train-init-bars", type=int, default=105, help="首日决策前可用的无未来已兑现训练样本数")
    ap.add_argument("--horizon", type=int, default=5, help="Kronos 与 LightGBM 预测前瞻步长 H")
    ap.add_argument("--lookback", type=int, default=240, help="Kronos 单步历史回看 K 线根数")
    ap.add_argument(
        "--model-key",
        default="kronos-base",
        help="Kronos 特征提取模型规格（如 kronos-base、kronos-base-cn 微调版、kronos-small、auto）",
    )
    ap.add_argument(
        "--train-window-mode",
        choices=["expanding", "rolling"],
        default="expanding",
        help="LightGBM 历史训练窗口模式",
    )
    ap.add_argument("--rolling-train-size", type=int, default=135, help="rolling 模式下的滑动训练样本数")
    ap.add_argument("--retrain-every", type=int, default=1, help="每隔多少个交易日重训一次 LightGBM（1=每日重训）")
    ap.add_argument(
        "--exec-mode",
        choices=["next_open", "close_to_close"],
        default="next_open",
        help="信号撮合方式：next_open=次日开盘成交+收盘盯市；close_to_close=次日收盘对收盘",
    )
    ap.add_argument("--pos-ret-threshold", type=float, default=0.0, help="规则② 正收益择时的预测涨幅阈值(%)")
    ap.add_argument("--cost-buffer-threshold", type=float, default=0.30, help="规则②b 扣费缓冲择时的预测涨幅阈值(%)")
    ap.add_argument("--stance-ret-threshold", type=float, default=0.60, help="规则① 三态择时的多空预测涨幅阈值(%)")
    ap.add_argument("--stance-prob-threshold", type=float, default=55.0, help="规则① 三态择时的看多概率阈值(%)")
    ap.add_argument("--kronos-ema-span", type=int, default=2, help="单用 Kronos 低换手滤波的因果 EMA 周期")
    ap.add_argument("--kronos-asym-entry", type=float, default=0.50, help="单用 Kronos 低换手② 的看多建仓阈值(%)")
    ap.add_argument("--kronos-asym-exit", type=float, default=-0.80, help="单用 Kronos 低换手② 的看空清仓阈值(%)")
    ap.add_argument("--benchmark-index", default="000300", help="A 股宽基对比指数代码（如 000300 沪深300、ALL_A_EW 全A等权）")
    ap.add_argument("--sample-count", type=int, default=2, help="Kronos 采样路径平均次数")
    ap.add_argument("--temperature", type=float, default=0.6, help="Kronos 采样温度")
    ap.add_argument("--force-reextract", action="store_true", help="忽略本地 Kronos 特征缓存，强制重新调用服务提取")
    ap.add_argument("--kronos-url", default=None, help="覆盖默认局域网 Kronos API 地址")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports", help="报告、CSV 与图表输出目录")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    symbols = args.symbols if args.symbols else [args.symbol]

    results: list[dict[str, Any]] = []
    for sym in symbols:
        res = run_single_symbol_simulation(
            market=args.market,
            symbol=sym,
            timeframe=args.timeframe,
            test_days=args.test_days,
            train_init_bars=args.train_init_bars,
            horizon=args.horizon,
            lookback=args.lookback,
            model_key=args.model_key,
            train_window_mode=args.train_window_mode,
            rolling_train_size=args.rolling_train_size,
            retrain_every=args.retrain_every,
            exec_mode=args.exec_mode,
            pos_ret_threshold=args.pos_ret_threshold,
            cost_buffer_threshold=args.cost_buffer_threshold,
            stance_ret_threshold=args.stance_ret_threshold,
            stance_prob_threshold=args.stance_prob_threshold,
            kronos_ema_span=args.kronos_ema_span,
            kronos_asym_entry=args.kronos_asym_entry,
            kronos_asym_exit=args.kronos_asym_exit,
            benchmark_index=args.benchmark_index,
            sample_count=args.sample_count,
            temperature=args.temperature,
            force_reextract=args.force_reextract,
            kronos_url=args.kronos_url,
            out_dir=args.out_dir,
        )
        results.append(res)

        s = res["summaries"]
        bh = s["一直持有标的 Buy&Hold(净)"]
        r1 = s["Kronos+LightGBM 规则① 三态择时(净)"]
        r2 = s["Kronos+LightGBM 规则② 正收益择时(净)"]
        r2b = s["Kronos+LightGBM 规则②b 扣费缓冲择时(净)"]
        print("\n" + "=" * 92)
        print(f"📊 {res['display_name']} ({res['symbol']}) · {res['period']} ({args.test_days} 个交易日) · {res['model_key']}")
        print("-" * 92)
        print(f"{'策略 / 基准':<34} {'净收益':>9} {'毛收益':>9} {'超额vs持有':>11} {'最大回撤':>9} {'夏普':>6} {'持仓率':>8} {'调仓':>5}")
        print("-" * 92)
        for k_show in [
            "一直持有标的 Buy&Hold(净)",
            *[k for k in s if k.startswith("宽基基准 ")],
            "单用 Kronos 低换手② EMA2非对称(净)",
            "单用 Kronos 低换手① EMA2三态(净)",
            "单用 Kronos 三态择时(净)",
            "单用 Kronos 直出择时(净)",
            "Kronos+LightGBM 规则① 三态择时(净)",
            "Kronos+LightGBM 规则② 正收益择时(净)",
            "Kronos+LightGBM 规则②b 扣费缓冲择时(净)",
        ]:
            m = s[k_show]
            print(
                f"{k_show:<34} {m['net_return_pct']:>+8.2f}% {m['gross_return_pct']:>+8.2f}% "
                f"{m['excess_vs_bh_pct']:>+10.2f}% {m['max_drawdown_pct']:>8.2f}% {m['sharpe']:>6.2f} "
                f"{m['exposure_pct']:>7.1f}% {m['trade_count']:>5d}"
            )
        print("-" * 92)
        print(f"📄 详细报告: {res['files']['markdown']}")
        print(f"📈 净值图表: {res['files']['png']}")
        print(f"📋 逐日台账: {res['files']['csv']}")
        print("=" * 92)

    if len(results) > 1:
        summary_md = _write_multi_stock_summary(results, args.out_dir, args.test_days)
        print(f"\n📑 多标的跨牛熊汇总报告已生成: {summary_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
