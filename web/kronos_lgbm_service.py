"""Kronos Foundation Model Feature Extractor + LightGBM Hybrid Price Forecasting Service.

Implements the "Foundation Model as Feature Extractor + GBDT" ensemble architecture:
1. Connects to the LAN Kronos Web API server (default ``http://192.168.1.69:7070``) bypassing local HTTP proxies.
2. At each historical cutoff bar ``t`` (using strictly ``klines[:t+1]``, zero lookahead), calls Kronos
   to forecast the next ``H`` K-lines and extracts 14 dimensionless structural factors:
   - Future return & trajectory slope factors (1-step return, H-step return, OLS slope, bullish bar ratio)
   - Future volatility & asymmetry factors (step return std, H-bar range %, upside room %, downside risk %, skew)
   - Future candle body & wick ratio factors (unsigned body ratio, signed body ratio, upper/lower wick ratios, volume ratio)
3. Caches immutable historical Kronos extractions on disk under ``data/cache/kronos_features/`` so repeat
   runs and incremental daily updates finish in <0.5s.
4. Combines Kronos factors with 27 causal traditional price-volume & regime factors from ``indicator_research``.
5. Evaluates 3 models out-of-sample via expanding-window walk-forward with a strict ``H``-bar purge embargo
   (Pure Kronos vs Traditional-Only LightGBM vs Kronos + LightGBM Hybrid), then fits the production
   Huber + Quantile (P15/P85) + Binary Direction LightGBM ensemble on all realized labels up to today.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from strategies.cn_a_trend_base.costs import (
    buy_cost as cn_buy_cost,
    limit_threshold as cn_limit_threshold,
    sell_cost as cn_sell_cost,
)
from utils.db import read_cnstock_kline_day
from web.crypto_service import (
    SUPPORTED_TIMEFRAMES,
    _enrich_crypto_specific_indicators,
    _load_crypto_kline_and_derivatives,
)
from web.service import (
    _clean_num,
    _load_security_metadata,
    compute_full_indicators_from_frame,
    prepare_clean_kline_frame,
)

DEFAULT_KRONOS_URL = os.environ.get("KRONOS_API_URL", "http://192.168.1.69:7070").rstrip("/")
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "kronos_features"

# Primary Recommended Signal Hyperparameters (Pure Kronos-base + Causal EMA2 Asymmetric Hysteresis)
KRONOS_EMA_SPAN = 2
KRONOS_ASYM_ENTRY_PCT = 0.50
KRONOS_ASYM_EXIT_PCT = -0.80
CRYPTO_ONE_WAY_COST = 0.001

# Human-readable Chinese labels & factor family metadata
KRONOS_FEATURE_META: dict[str, str] = {
    "kronos_ret_h_pct": "Kronos预测H期累计涨幅(%)",
    "kronos_ret_1_pct": "Kronos预测下一根涨幅(%)",
    "kronos_slope_pct": "Kronos预测序列趋势斜率(%/根)",
    "kronos_up_bar_ratio": "Kronos预测未来阳线占比",
    "kronos_ret_std_pct": "Kronos预测逐根波动率(%)",
    "kronos_range_pct": "Kronos预测区间总振幅(%)",
    "kronos_upside_pct": "Kronos预测最大上冲空间(%)",
    "kronos_downside_pct": "Kronos预测最大回撤风险(%)",
    "kronos_skew_ratio": "Kronos预测上下行偏度比",
    "kronos_body_ratio": "Kronos预测K线实体比例均值",
    "kronos_signed_body": "Kronos预测带方向实体比例",
    "kronos_upper_wick_ratio": "Kronos预测上影线比例均值",
    "kronos_lower_wick_ratio": "Kronos预测下影线比例均值",
    "kronos_vol_ratio": "Kronos预测未来均量比",
}

TRAD_FEATURE_META: dict[str, str] = {
    "trad_ret_1_pct": "过去1期收益率(%)",
    "trad_ret_3_pct": "过去3期累计收益率(%)",
    "trad_ret_5_pct": "过去5期累计收益率(%)",
    "trad_roc20_pct": "20期变动率 ROC20(%)",
    "trad_body_ratio_1": "当期K线带方向实体比例",
    "trad_body_ratio_5": "近5期K线绝对实体比例均值",
    "trad_close_vs_sma20_pct": "收盘偏离SMA20(%)",
    "trad_close_vs_sma50_pct": "收盘偏离SMA50(%)",
    "trad_close_vs_sma200_pct": "收盘偏离SMA200(%)",
    "trad_macd_hist_norm": "归一化MACD柱(Hist/Close%)",
    "trad_donchian_pos_pct": "唐奇安20通道位置(%)",
    "trad_rsi14": "RSI14相对强弱指标",
    "trad_kdj_k": "KDJ随机指标K值",
    "trad_kdj_j_minus_d": "KDJ动量差(J−D)",
    "trad_cci20": "CCI20顺势统计偏离",
    "trad_bb_pct_b": "布林带百分比位置(%B)",
    "trad_bb_width_rank126": "布林带宽126期分位(Squeeze)",
    "trad_natr14": "相对真实波幅 NATR14(%)",
    "trad_realized_vol20_pct": "近20期实现波动率(%)",
    "trad_volume_ratio20": "20期成交量放大倍数",
    "trad_mfi14": "MFI14资金流量指标",
    "trad_adx14": "ADX14趋势强度",
    "trad_di_spread": "多空动向差(+DI − −DI)",
    "trad_chop14": "CHOP14震荡指数",
    "trad_er10": "Kaufman路径效率 ER10",
    "trad_reg_slope20_bp": "20期对数回归斜率(bp)",
    "trad_reg_r2_20": "20期对数回归拟合度 R²",
    "trad_funding_bp": "币安永续预测资金费率(bp)",
    "trad_fear_greed": "加密市场恐慌与贪婪指数",
}


class KronosClient:
    """Direct HTTP client to LAN Kronos Web API server (bypasses local HTTP proxies)."""

    def __init__(self, base_url: str | None = None, timeout: float = 35.0) -> None:
        self.base_url = (base_url or DEFAULT_KRONOS_URL).rstrip("/")
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {"error": str(exc)}
            except json.JSONDecodeError:
                parsed = {"error": raw or str(exc)}
            return exc.code, parsed

    def get_status(self) -> dict[str, Any]:
        """Inspect Kronos server connectivity, loaded model, device, and available models."""
        try:
            code_st, st = self._request_json("GET", "/api/model-status", timeout=5.0)
            code_av, av = self._request_json("GET", "/api/available-models", timeout=5.0)
            if code_st != 200:
                return {
                    "online": False,
                    "base_url": self.base_url,
                    "loaded": False,
                    "current_model": None,
                    "available_models": {},
                    "message": st.get("error") or f"HTTP {code_st}",
                }
            models = av.get("models", {}) if code_av == 200 else {}
            cur = st.get("current_model")
            cur_key = cur.get("key") if isinstance(cur, dict) else None
            ctx_len = models.get(cur_key, {}).get("context_length", 512) if cur_key else 512
            return {
                "online": True,
                "base_url": self.base_url,
                "loaded": bool(st.get("loaded")),
                "current_model": {**(cur or {}), "context_length": ctx_len} if cur else None,
                "available_models": models,
                "message": st.get("message", "OK"),
            }
        except Exception as exc:
            return {
                "online": False,
                "base_url": self.base_url,
                "loaded": False,
                "current_model": None,
                "available_models": {},
                "message": f"无法连接局域网 Kronos 服务 ({self.base_url}): {exc}",
            }

    def load_model(self, model_key: str = "kronos-base", device: str = "cuda:0") -> dict[str, Any]:
        code, res = self._request_json(
            "POST",
            "/api/load-model",
            {"model_key": model_key, "device": device},
            timeout=90.0,
        )
        if code != 200 and device.startswith("cuda"):
            code, res = self._request_json(
                "POST",
                "/api/load-model",
                {"model_key": model_key, "device": "cpu"},
                timeout=90.0,
            )
        if code != 200 or res.get("success") is False:
            raise RuntimeError(res.get("error") or f"Kronos load-model failed (HTTP {code})")
        return res

    def ensure_ready(self, preferred_model: str | None = None) -> dict[str, Any]:
        st = self.get_status()
        if not st["online"]:
            raise RuntimeError(st["message"])
        cur_key = (st.get("current_model") or {}).get("key")
        if not st["loaded"] or (preferred_model and preferred_model != "auto" and cur_key != preferred_model):
            target_model = preferred_model if (preferred_model and preferred_model != "auto") else "kronos-base"
            self.load_model(model_key=target_model, device="cuda:0")
            st = self.get_status()
        return st

    def predict_klines(
        self,
        klines: list[dict[str, Any]],
        *,
        lookback: int,
        pred_len: int,
        interval: str | None = None,
        future_timestamps: list[str] | None = None,
        temperature: float = 0.6,
        top_p: float = 0.9,
        sample_count: int = 2,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "klines": klines,
            "lookback": int(lookback),
            "pred_len": int(pred_len),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": 0,
            "sample_count": int(sample_count),
        }
        if future_timestamps:
            payload["future_timestamps"] = future_timestamps
        elif interval:
            payload["interval"] = interval

        code, res = self._request_json("POST", "/api/v1/predict", payload)
        if code == 409:
            self.load_model("kronos-base", "cuda:0")
            code, res = self._request_json("POST", "/api/v1/predict", payload)
        if code != 200 or not res.get("success"):
            raise RuntimeError(res.get("error") or f"Kronos /api/v1/predict HTTP {code}")
        return res


def extract_kronos_features_from_preds(
    anchor_close: float,
    anchor_vol_ma20: float | None,
    pred_klines: list[dict[str, Any]],
) -> dict[str, float]:
    """Convert Kronos predicted future ``H`` K-lines into 14 dimensionless quantitative factors."""
    eps = 1e-8
    c0 = max(float(anchor_close), eps)
    if not pred_klines:
        return {k: 0.0 for k in KRONOS_FEATURE_META}

    opens = np.array([float(x["open"]) for x in pred_klines], dtype=float)
    highs = np.array([float(x["high"]) for x in pred_klines], dtype=float)
    lows = np.array([float(x["low"]) for x in pred_klines], dtype=float)
    closes = np.array([float(x["close"]) for x in pred_klines], dtype=float)
    vols = np.array([max(0.0, float(x.get("volume", 0.0) or 0.0)) for x in pred_klines], dtype=float)

    # Enforce OHLC geometric sanity on sampled tokens
    highs = np.maximum.reduce([highs, opens, closes, lows])
    lows = np.minimum.reduce([lows, opens, closes, highs])

    h_len = len(closes)
    ret_1_pct = (closes[0] / c0 - 1.0) * 100.0
    ret_h_pct = (closes[-1] / c0 - 1.0) * 100.0

    prev_c = np.concatenate([[c0], closes[:-1]])
    step_rets_pct = (closes / np.maximum(prev_c, eps) - 1.0) * 100.0
    ret_std_pct = float(np.std(step_rets_pct, ddof=0)) if h_len > 1 else abs(ret_1_pct)

    if h_len >= 2:
        xs = np.arange(1, h_len + 1, dtype=float)
        ys = (closes / c0 - 1.0) * 100.0
        x_mean = xs.mean()
        denom = float(np.sum((xs - x_mean) ** 2))
        slope_pct = float(np.sum((xs - x_mean) * (ys - ys.mean())) / denom) if denom > 0 else 0.0
    else:
        slope_pct = float(ret_1_pct)

    up_bar_ratio = float(np.mean(closes > opens))
    max_hi = float(np.max(highs))
    min_lo = float(np.min(lows))
    range_pct = (max_hi - min_lo) / c0 * 100.0
    upside_pct = (max_hi / c0 - 1.0) * 100.0
    downside_pct = (min_lo / c0 - 1.0) * 100.0

    up_room = max(0.0, max_hi - c0)
    dn_room = max(0.0, c0 - min_lo)
    skew_ratio = (up_room - dn_room) / max(max_hi - min_lo, eps)

    bar_span = np.maximum(highs - lows, c0 * 1e-5)
    body_abs = np.abs(closes - opens)
    body_signed = closes - opens
    upper_wick = np.maximum(0.0, highs - np.maximum(opens, closes))
    lower_wick = np.maximum(0.0, np.minimum(opens, closes) - lows)

    body_ratio = float(np.mean(np.clip(body_abs / bar_span, 0.0, 1.0)))
    signed_body = float(np.mean(np.clip(body_signed / bar_span, -1.0, 1.0)))
    upper_wick_ratio = float(np.mean(np.clip(upper_wick / bar_span, 0.0, 1.0)))
    lower_wick_ratio = float(np.mean(np.clip(lower_wick / bar_span, 0.0, 1.0)))

    vma = float(anchor_vol_ma20) if (anchor_vol_ma20 is not None and anchor_vol_ma20 > 0) else float(np.mean(vols))
    vol_ratio = float(np.mean(vols) / max(vma, eps)) if vma > 0 else 1.0
    vol_ratio = float(np.clip(vol_ratio, 0.0, 20.0))

    return {
        "kronos_ret_h_pct": round(float(ret_h_pct), 5),
        "kronos_ret_1_pct": round(float(ret_1_pct), 5),
        "kronos_slope_pct": round(float(slope_pct), 5),
        "kronos_up_bar_ratio": round(float(up_bar_ratio), 5),
        "kronos_ret_std_pct": round(float(ret_std_pct), 5),
        "kronos_range_pct": round(float(range_pct), 5),
        "kronos_upside_pct": round(float(upside_pct), 5),
        "kronos_downside_pct": round(float(downside_pct), 5),
        "kronos_skew_ratio": round(float(skew_ratio), 5),
        "kronos_body_ratio": round(float(body_ratio), 5),
        "kronos_signed_body": round(float(signed_body), 5),
        "kronos_upper_wick_ratio": round(float(upper_wick_ratio), 5),
        "kronos_lower_wick_ratio": round(float(lower_wick_ratio), 5),
        "kronos_vol_ratio": round(float(vol_ratio), 5),
    }


def build_traditional_feature_frame(full_df: pd.DataFrame, is_crypto: bool = False) -> pd.DataFrame:
    """Extract strictly causal, scale-invariant traditional price-volume & regime features."""
    eps = 1e-8
    cl = full_df["close"].astype(float)
    op = full_df["open"].astype(float)
    hi = full_df["high"].astype(float)
    lo = full_df["low"].astype(float)
    span = (hi - lo).clip(lower=cl * 1e-5)

    feat = pd.DataFrame(index=full_df.index)
    feat["trad_ret_1_pct"] = cl.pct_change(1) * 100.0
    feat["trad_ret_3_pct"] = cl.pct_change(3) * 100.0
    feat["trad_ret_5_pct"] = cl.pct_change(5) * 100.0
    feat["trad_roc20_pct"] = pd.to_numeric(full_df.get("roc20"), errors="coerce")

    signed_body = ((cl - op) / span).clip(-1.0, 1.0)
    abs_body = ((cl - op).abs() / span).clip(0.0, 1.0)
    feat["trad_body_ratio_1"] = signed_body
    feat["trad_body_ratio_5"] = abs_body.rolling(5, min_periods=2).mean()

    sma20 = pd.to_numeric(full_df.get("sma20"), errors="coerce")
    sma50 = pd.to_numeric(full_df.get("sma50"), errors="coerce")
    feat["trad_close_vs_sma20_pct"] = (cl / sma20.clip(lower=eps) - 1.0) * 100.0
    feat["trad_close_vs_sma50_pct"] = (cl / sma50.clip(lower=eps) - 1.0) * 100.0
    feat["trad_close_vs_sma200_pct"] = pd.to_numeric(full_df.get("close_vs_sma200_pct"), errors="coerce")
    feat["trad_macd_hist_norm"] = pd.to_numeric(full_df.get("macd_hist"), errors="coerce") / cl.clip(lower=eps) * 100.0
    feat["trad_donchian_pos_pct"] = pd.to_numeric(full_df.get("donchian_pos_pct"), errors="coerce")

    feat["trad_rsi14"] = pd.to_numeric(full_df.get("rsi14"), errors="coerce")
    feat["trad_kdj_k"] = pd.to_numeric(full_df.get("kdj_k"), errors="coerce")
    feat["trad_kdj_j_minus_d"] = pd.to_numeric(full_df.get("kdj_j"), errors="coerce") - pd.to_numeric(
        full_df.get("kdj_d"), errors="coerce"
    )
    feat["trad_cci20"] = pd.to_numeric(full_df.get("cci20"), errors="coerce")

    feat["trad_bb_pct_b"] = pd.to_numeric(full_df.get("bb_pct_b"), errors="coerce")
    feat["trad_bb_width_rank126"] = pd.to_numeric(full_df.get("bb_width_rank126"), errors="coerce")
    feat["trad_natr14"] = pd.to_numeric(full_df.get("natr14"), errors="coerce")
    feat["trad_realized_vol20_pct"] = (cl.pct_change(1) * 100.0).rolling(20, min_periods=5).std()

    feat["trad_volume_ratio20"] = pd.to_numeric(full_df.get("volume_ratio20"), errors="coerce")
    feat["trad_mfi14"] = pd.to_numeric(full_df.get("mfi14"), errors="coerce")
    feat["trad_adx14"] = pd.to_numeric(full_df.get("adx14"), errors="coerce")
    feat["trad_di_spread"] = pd.to_numeric(full_df.get("plus_di"), errors="coerce") - pd.to_numeric(
        full_df.get("minus_di"), errors="coerce"
    )
    feat["trad_chop14"] = pd.to_numeric(full_df.get("chop14"), errors="coerce")
    feat["trad_er10"] = pd.to_numeric(full_df.get("er10"), errors="coerce")
    feat["trad_reg_slope20_bp"] = pd.to_numeric(full_df.get("reg_slope20_bp"), errors="coerce")
    feat["trad_reg_r2_20"] = pd.to_numeric(full_df.get("reg_r2_20"), errors="coerce")

    if is_crypto:
        if "funding_bp" in full_df.columns and full_df["funding_bp"].notna().mean() > 0.35:
            feat["trad_funding_bp"] = pd.to_numeric(full_df["funding_bp"], errors="coerce")
        if "fear_greed" in full_df.columns and full_df["fear_greed"].notna().mean() > 0.35:
            feat["trad_fear_greed"] = pd.to_numeric(full_df["fear_greed"], errors="coerce")

    return feat.replace([np.inf, -np.inf], np.nan)


def _cache_file_path(
    model_key: str,
    market: str,
    symbol: str,
    timeframe: str,
    lookback: int,
    horizon: int,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_sym = symbol.replace("/", "_").replace(" ", "")
    raw_id = f"{model_key}|{market}|{safe_sym}|{timeframe}|lb{lookback}|h{horizon}"
    digest = hashlib.md5(raw_id.encode("utf-8")).hexdigest()[:8]
    return CACHE_DIR / f"{market}_{safe_sym}_{timeframe}_{model_key}_lb{lookback}_h{horizon}_{digest}.json"


def _load_json_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_json_cache(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _format_bar_iso(ts: pd.Timestamp, market: str) -> str:
    if market == "cnstock":
        return ts.strftime("%Y-%m-%dT15:00:00+08:00")
    return ts.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def _generate_future_timestamps(last_ts: pd.Timestamp, market: str, timeframe: str, horizon: int) -> list[str]:
    """Generate deterministic causal future bar timestamps (weekday business days for A-shares)."""
    if market == "cnstock":
        bdays = pd.bdate_range(start=last_ts.normalize() + pd.Timedelta(days=1), periods=horizon)
        return [d.strftime("%Y-%m-%dT15:00:00+08:00") for d in bdays]
    delta = SUPPORTED_TIMEFRAMES.get(timeframe, SUPPORTED_TIMEFRAMES["1d"])["pandas_delta"]
    return [(last_ts + delta * j).strftime("%Y-%m-%dT%H:%M:%S+08:00") for j in range(1, horizon + 1)]


def _format_display_ts(iso_str: str, market: str, timeframe: str) -> str:
    if market == "cnstock" or timeframe == "1d":
        return iso_str[:10]
    return iso_str[:16].replace("T", " ")


def _eval_predictions_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    n = len(yt)
    if n == 0:
        return {"samples": 0, "hit_rate_pct": None, "mae_pct": None, "rmse_pct": None, "ic": None, "rank_ic": None}

    non_zero = yt != 0
    if np.any(non_zero):
        hits = np.sign(yp[non_zero]) == np.sign(yt[non_zero])
        hit_rate = float(np.mean(hits) * 100.0)
    else:
        hit_rate = 50.0

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    ic: float | None = None
    rank_ic: float | None = None
    if n >= 5 and np.std(yp) > 1e-9 and np.std(yt) > 1e-9:
        c_val = float(np.corrcoef(yt, yp)[0, 1])
        ic = round(c_val, 4) if math.isfinite(c_val) else None
        sp_val = float(spearmanr(yt, yp).statistic)
        rank_ic = round(sp_val, 4) if math.isfinite(sp_val) else None

    return {
        "samples": int(n),
        "hit_rate_pct": round(hit_rate, 2),
        "mae_pct": round(mae, 3),
        "rmse_pct": round(rmse, 3),
        "ic": ic,
        "rank_ic": rank_ic,
    }


def _make_lgb_regressor(
    n_samples: int,
    *,
    objective: str = "huber",
    alpha: float = 1.0,
) -> lgb.LGBMRegressor:
    min_leaf = max(5, min(18, n_samples // 10))
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": 85,
        "learning_rate": 0.045,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": min_leaf,
        "subsample": 0.82,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.45,
        "reg_lambda": 1.25,
        "random_state": 42,
        "n_jobs": 2,
        "verbose": -1,
    }
    if objective in {"huber", "quantile"}:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params)


def _make_lgb_binary_classifier(n_samples: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=75,
        learning_rate=0.045,
        num_leaves=7,
        max_depth=3,
        min_child_samples=max(5, min(16, n_samples // 10)),
        subsample=0.82,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.45,
        reg_lambda=1.25,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )


def compute_causal_ema(arr: np.ndarray, span: int = KRONOS_EMA_SPAN) -> np.ndarray:
    """Strictly causal exponential moving average (`adjust=False`, zero lookahead)."""
    s = pd.Series(np.asarray(arr, dtype=float))
    if span <= 1:
        return s.to_numpy(dtype=float)
    return s.ewm(span=int(span), adjust=False).mean().to_numpy(dtype=float)


def build_asymmetric_hysteresis_positions(
    signal_arr: np.ndarray,
    *,
    entry_thr: float = KRONOS_ASYM_ENTRY_PCT,
    exit_thr: float = KRONOS_ASYM_EXIT_PCT,
    initial_pos: float = 0.0,
) -> np.ndarray:
    """Stateful asymmetric deadband filter: >= entry_thr -> 1.0, <= exit_thr -> 0.0, middle -> hold."""
    vals = np.asarray(signal_arr, dtype=float)
    out = np.zeros(len(vals), dtype=float)
    cur = float(initial_pos)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            if v >= entry_thr:
                cur = 1.0
            elif v <= exit_thr:
                cur = 0.0
        out[i] = cur
    return out


def _simulate_t1_strategy_curve(
    *,
    date_strs: list[str],
    opens: np.ndarray | None,
    closes: np.ndarray,
    prev_close_anchor: float,
    target_positions: np.ndarray,
    market: str,
    symbol: str,
    suspensions: np.ndarray | None = None,
    initial_pos: float = 0.0,
    apply_costs: bool = True,
) -> dict[str, Any]:
    """Simulate realistic T+1 next-open execution (or close-to-close fallback) net of transaction costs."""
    n = len(closes)
    use_next_open = opens is not None and len(opens) == n
    susp = np.zeros(n, dtype=int) if suspensions is None else np.asarray(suspensions, dtype=int)
    lim_thr = cn_limit_threshold(symbol) if market == "cnstock" else 999.0
    ann_factor = 365.0 if market == "crypto" else 252.0

    actual_pos = np.zeros(n, dtype=float)
    gross_rets = np.zeros(n, dtype=float)
    net_rets = np.zeros(n, dtype=float)
    turnovers = np.zeros(n, dtype=float)

    w_prev = float(initial_pos)
    c_prev = float(prev_close_anchor)

    for k in range(n):
        c_k = float(closes[k])
        o_k = float(opens[k]) if use_next_open else c_prev
        w_want = float(np.clip(target_positions[k], 0.0, 1.0))

        if apply_costs:
            c_buy = cn_buy_cost() if market == "cnstock" else CRYPTO_ONE_WAY_COST
            try:
                c_sell = cn_sell_cost(pd.Timestamp(date_strs[k][:10])) if market == "cnstock" else CRYPTO_ONE_WAY_COST
            except Exception:
                c_sell = 0.00175 if market == "cnstock" else CRYPTO_ONE_WAY_COST
        else:
            c_buy = 0.0
            c_sell = 0.0

        w_curr = w_want
        if market == "cnstock" and abs(w_want - w_prev) > 1e-9:
            if susp[k] != 0:
                w_curr = w_prev
            elif use_next_open:
                gap = o_k / max(c_prev, 1e-8) - 1.0
                if (w_want > w_prev and gap >= lim_thr) or (w_want < w_prev and gap <= -lim_thr):
                    w_curr = w_prev

        dw = w_curr - w_prev
        cost_rate = (dw * c_buy) if dw > 0 else (abs(dw) * c_sell if dw < 0 else 0.0)

        if use_next_open:
            r_ov = w_prev * (o_k / max(c_prev, 1e-8) - 1.0)
            r_id = w_curr * (c_k / max(o_k, 1e-8) - 1.0)
            gross_f = (1.0 + r_ov) * (1.0 + r_id)
            net_f = (1.0 + r_ov) * (1.0 - cost_rate) * (1.0 + r_id)
        else:
            r_cc = w_curr * (c_k / max(c_prev, 1e-8) - 1.0)
            gross_f = 1.0 + r_cc
            net_f = 1.0 + r_cc - cost_rate

        actual_pos[k] = w_curr
        turnovers[k] = abs(dw)
        gross_rets[k] = gross_f - 1.0
        net_rets[k] = net_f - 1.0
        w_prev = w_curr
        c_prev = c_k

    eq_gross = np.cumprod(1.0 + gross_rets)
    eq_net = np.cumprod(1.0 + net_rets)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq_net]))[1:]
    dd = eq_net / peak - 1.0

    vol_d = float(np.std(net_rets, ddof=1)) if n > 1 else 0.0
    sharpe = (float(np.mean(net_rets)) / vol_d * math.sqrt(ann_factor)) if vol_d > 1e-12 else 0.0
    total_net = float(eq_net[-1] - 1.0)
    total_gross = float(eq_gross[-1] - 1.0)
    mdd = float(np.min(dd))
    active_days = int(np.sum(actual_pos > 0.5))
    trades = int(np.sum(turnovers > 1e-6))

    return {
        "days": int(n),
        "net_return_pct": round(total_net * 100.0, 2),
        "gross_return_pct": round(total_gross * 100.0, 2),
        "cost_drag_pct": round((total_gross - total_net) * 100.0, 2),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "exposure_pct": round(active_days / max(1, n) * 100.0, 1),
        "active_days": active_days,
        "trade_count": trades,
        "nav_net": [round(float(v), 4) for v in eq_net],
        "drawdown_pct": [round(float(v * 100.0), 2) for v in dd],
        "positions": [int(round(v)) for v in actual_pos],
    }


def train_and_forecast_hybrid_lgbm(
    feature_df: pd.DataFrame,
    close_series: pd.Series,
    date_strs: list[str],
    live_kronos_preds: list[dict[str, Any]],
    *,
    horizon: int,
    market: str,
    timeframe: str,
    price_digits: int = 3,
    open_series: pd.Series | None = None,
    susp_series: pd.Series | None = None,
    symbol: str = "002594",
) -> dict[str, Any]:
    """Run causal Kronos+EMA2 asymmetric signal + purged walk-forward LightGBM ensemble & T+1 backtest."""
    kronos_cols = [c for c in KRONOS_FEATURE_META if c in feature_df.columns]
    trad_cols = [c for c in TRAD_FEATURE_META if c in feature_df.columns]
    hybrid_cols = kronos_cols + trad_cols

    m_total = len(feature_df)
    if m_total <= horizon + 30:
        raise ValueError(f"有效特征样本数 ({m_total}) 不足，需至少 {horizon + 31} 根 K 线用于训练与评估")

    closes = close_series.to_numpy(dtype=float)
    opens = open_series.to_numpy(dtype=float) if open_series is not None and len(open_series) == m_total else None
    susps = susp_series.to_numpy(dtype=int) if susp_series is not None and len(susp_series) == m_total else None

    # Realized H-bar forward return (%) for rows 0 .. m_total - 1 - horizon
    y_all = np.full(m_total, np.nan, dtype=float)
    for i in range(m_total - horizon):
        y_all[i] = (closes[i + horizon] / closes[i] - 1.0) * 100.0

    labeled_len = m_total - horizon
    x_hybrid_all = feature_df[hybrid_cols]
    x_trad_all = feature_df[trad_cols]
    kr_raw_all = feature_df["kronos_ret_h_pct"].to_numpy(dtype=float)
    kr_ema2_all = compute_causal_ema(kr_raw_all, span=KRONOS_EMA_SPAN)

    # ── 1. Expanding-Window Walk-Forward Out-of-Sample Evaluation & T+1 Trading Backtest ──
    # When m_total == 200 and horizon == 5, sim_days == 90 (decision bars 109..198 -> trade days 110..199).
    min_train_bars = min(105, max(25, int((m_total - horizon) * 0.52)))
    sim_days = min(90, max(12, m_total - min_train_bars - horizon))
    decision_start = max(24 + horizon, m_total - sim_days - 1)
    sim_days = (m_total - 1) - decision_start

    wf_hybrid_ret = np.full(m_total, np.nan, dtype=float)
    wf_trad_ret = np.full(m_total, np.nan, dtype=float)
    wf_hybrid_prob = np.full(m_total, 50.0, dtype=float)

    for k in range(decision_start, m_total - 1):
        # STRICT CAUSAL PURGE: training row s has label using closes[s + horizon],
        # so s + horizon <= k  <=>  s <= k - horizon!
        train_end_inclusive = k - horizon
        if train_end_inclusive < 24:
            continue
        tr_slice = slice(0, train_end_inclusive + 1)
        y_tr = y_all[tr_slice]

        reg_hyb = _make_lgb_regressor(len(y_tr), objective="huber", alpha=1.0)
        reg_hyb.fit(x_hybrid_all.iloc[tr_slice], y_tr)
        wf_hybrid_ret[k] = float(reg_hyb.predict(x_hybrid_all.iloc[[k]])[0])

        reg_trd = _make_lgb_regressor(len(y_tr), objective="huber", alpha=1.0)
        reg_trd.fit(x_trad_all.iloc[tr_slice], y_tr)
        wf_trad_ret[k] = float(reg_trd.predict(x_trad_all.iloc[[k]])[0])

        y_bin_tr = (y_tr > 0.0).astype(int)
        if len(np.unique(y_bin_tr)) >= 2:
            clf_k = _make_lgb_binary_classifier(len(y_bin_tr))
            clf_k.fit(x_hybrid_all.iloc[tr_slice], y_bin_tr)
            wf_hybrid_prob[k] = float(clf_k.predict_proba(x_hybrid_all.iloc[[k]])[0, 1] * 100.0)
        else:
            wf_hybrid_prob[k] = 100.0 if int(y_bin_tr[0]) == 1 else 0.0

    oos_hybrid = wf_hybrid_ret[:labeled_len]
    oos_trad = wf_trad_ret[:labeled_len]
    oos_kronos = kr_raw_all[:labeled_len]
    oos_kronos_ema2 = kr_ema2_all[:labeled_len]

    valid_oos_mask = np.isfinite(oos_hybrid) & np.isfinite(y_all[:labeled_len])
    oos_indices = np.flatnonzero(valid_oos_mask)

    ablation = {
        "kronos_ema2": _eval_predictions_metrics(y_all[:labeled_len][valid_oos_mask], oos_kronos_ema2[valid_oos_mask]),
        "pure_kronos": _eval_predictions_metrics(y_all[:labeled_len][valid_oos_mask], oos_kronos[valid_oos_mask]),
        "trad_lgbm": _eval_predictions_metrics(y_all[:labeled_len][valid_oos_mask], oos_trad[valid_oos_mask]),
        "hybrid_lgbm": _eval_predictions_metrics(y_all[:labeled_len][valid_oos_mask], oos_hybrid[valid_oos_mask]),
        "embargo_bars": int(horizon),
        "train_total_samples": int(labeled_len),
        "oos_eval_samples": int(len(oos_indices)),
        "oos_period": (
            f"{date_strs[int(oos_indices[0])]} → {date_strs[int(oos_indices[-1])]}"
            if len(oos_indices) > 0
            else "--"
        ),
    }

    oos_curve = {
        "dates": [date_strs[int(i)] for i in oos_indices],
        "actual_ret_pct": [round(float(y_all[int(i)]), 3) for i in oos_indices],
        "kronos_ema2_ret_pct": [round(float(oos_kronos_ema2[int(i)]), 3) for i in oos_indices],
        "kronos_ret_pct": [round(float(oos_kronos[int(i)]), 3) for i in oos_indices],
        "trad_ret_pct": [round(float(oos_trad[int(i)]), 3) for i in oos_indices],
        "hybrid_ret_pct": [round(float(oos_hybrid[int(i)]), 3) for i in oos_indices],
    }

    # ── 2. Final Production Fit on All Realized Labels (0 .. m_total - 1 - horizon) ──
    x_prod_train = x_hybrid_all.iloc[:labeled_len]
    y_prod_train = y_all[:labeled_len]
    x_live = x_hybrid_all.iloc[[m_total - 1]]

    prod_mean = _make_lgb_regressor(labeled_len, objective="huber", alpha=1.0)
    prod_mean.fit(x_prod_train, y_prod_train)
    pred_hybrid_ret_pct = float(prod_mean.predict(x_live)[0])

    prod_q15 = _make_lgb_regressor(labeled_len, objective="quantile", alpha=0.15)
    prod_q15.fit(x_prod_train, y_prod_train)
    pred_q15_ret_pct = float(prod_q15.predict(x_live)[0])

    prod_q85 = _make_lgb_regressor(labeled_len, objective="quantile", alpha=0.85)
    prod_q85.fit(x_prod_train, y_prod_train)
    pred_q85_ret_pct = float(prod_q85.predict(x_live)[0])

    # Enforce quantile ordering cleanly
    q_low = min(pred_q15_ret_pct, pred_hybrid_ret_pct - 0.15)
    q_high = max(pred_q85_ret_pct, pred_hybrid_ret_pct + 0.15)

    # Also fit Traditional-only production prediction for live comparison
    prod_trad = _make_lgb_regressor(labeled_len, objective="huber", alpha=1.0)
    prod_trad.fit(x_trad_all.iloc[:labeled_len], y_prod_train)
    pred_trad_ret_pct = float(prod_trad.predict(x_trad_all.iloc[[m_total - 1]])[0])

    # Binary direction classifier P(ret_H > 0)
    y_bin = (y_prod_train > 0).astype(int)
    if len(np.unique(y_bin)) >= 2:
        clf = _make_lgb_binary_classifier(labeled_len)
        clf.fit(x_prod_train, y_bin)
        bull_prob_pct = float(clf.predict_proba(x_live)[0, 1] * 100.0)
    else:
        bull_prob_pct = 100.0 if y_bin[0] == 1 else 0.0

    wf_hybrid_ret[m_total - 1] = pred_hybrid_ret_pct
    wf_hybrid_prob[m_total - 1] = bull_prob_pct

    # ── 2b. Realistic T+1 Trading Backtest & Live Causal State for Primary Signal ──
    dec_slice = slice(decision_start, m_total - 1)       # Decisions at t = tau - 1 close
    trd_slice = slice(decision_start + 1, m_total)       # Realized trade days tau (up to Today)
    dec_with_today_slice = slice(decision_start, m_total)

    pos_ema2_with_today = build_asymmetric_hysteresis_positions(
        kr_ema2_all[dec_with_today_slice],
        entry_thr=KRONOS_ASYM_ENTRY_PCT,
        exit_thr=KRONOS_ASYM_EXIT_PCT,
        initial_pos=0.0,
    )
    pos_ema2_sim = pos_ema2_with_today[:-1]
    pos_kr_sym_sim = build_asymmetric_hysteresis_positions(
        kr_raw_all[dec_slice],
        entry_thr=0.60,
        exit_thr=-0.60,
        initial_pos=0.0,
    )

    pos_hyb_with_today = np.zeros(len(pos_ema2_with_today), dtype=float)
    cur_h = 0.0
    for idx_rel, abs_i in enumerate(range(decision_start, m_total)):
        hr = wf_hybrid_ret[abs_i]
        hp = wf_hybrid_prob[abs_i]
        if hr >= 0.60 and hp >= 55.0:
            cur_h = 1.0
        elif hr <= -0.60 and hp <= 45.0:
            cur_h = 0.0
        pos_hyb_with_today[idx_rel] = cur_h
    pos_hyb_sim = pos_hyb_with_today[:-1]

    sim_dates = date_strs[trd_slice]
    sim_closes = closes[trd_slice]
    sim_opens = opens[trd_slice] if opens is not None else None
    sim_susps = susps[trd_slice] if susps is not None else None
    prev_c_anchor = float(closes[decision_start])

    bt_bh = _simulate_t1_strategy_curve(
        date_strs=sim_dates,
        opens=sim_opens,
        closes=sim_closes,
        prev_close_anchor=prev_c_anchor,
        target_positions=np.ones(len(sim_closes), dtype=float),
        market=market,
        symbol=symbol,
        suspensions=sim_susps,
        initial_pos=0.0,
        apply_costs=True,
    )
    bt_ema2 = _simulate_t1_strategy_curve(
        date_strs=sim_dates,
        opens=sim_opens,
        closes=sim_closes,
        prev_close_anchor=prev_c_anchor,
        target_positions=pos_ema2_sim,
        market=market,
        symbol=symbol,
        suspensions=sim_susps,
        initial_pos=0.0,
        apply_costs=True,
    )
    bt_kr_sym = _simulate_t1_strategy_curve(
        date_strs=sim_dates,
        opens=sim_opens,
        closes=sim_closes,
        prev_close_anchor=prev_c_anchor,
        target_positions=pos_kr_sym_sim,
        market=market,
        symbol=symbol,
        suspensions=sim_susps,
        initial_pos=0.0,
        apply_costs=True,
    )
    bt_hyb = _simulate_t1_strategy_curve(
        date_strs=sim_dates,
        opens=sim_opens,
        closes=sim_closes,
        prev_close_anchor=prev_c_anchor,
        target_positions=pos_hyb_sim,
        market=market,
        symbol=symbol,
        suspensions=sim_susps,
        initial_pos=0.0,
        apply_costs=True,
    )
    for bt_item in (bt_bh, bt_ema2, bt_kr_sym, bt_hyb):
        bt_item["excess_vs_bh_pct"] = round(bt_item["net_return_pct"] - bt_bh["net_return_pct"], 2)

    strategy_sim = {
        "days": int(len(sim_dates)),
        "period": f"{sim_dates[0]} → {sim_dates[-1]}" if sim_dates else "--",
        "exec_mode": "next_open" if sim_opens is not None else "close_to_close",
        "dates": sim_dates,
        "kronos_ema2_asym": bt_ema2,
        "pure_kronos_stance": bt_kr_sym,
        "hybrid_stance": bt_hyb,
        "buy_and_hold": bt_bh,
    }

    # ── 3. Feature Importance Breakdown (Gain-based) ──
    gains = prod_mean.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    live_row_dict = x_live.iloc[0].to_dict()

    kronos_gain_sum = 0.0
    trad_gain_sum = 0.0
    feat_items: list[dict[str, Any]] = []
    for col, g in zip(hybrid_cols, gains):
        pct = float(g) / total_gain * 100.0
        is_kr = col in KRONOS_FEATURE_META
        if is_kr:
            kronos_gain_sum += pct
        else:
            trad_gain_sum += pct
        raw_v = live_row_dict.get(col)
        feat_items.append(
            {
                "name": col,
                "label": KRONOS_FEATURE_META.get(col) or TRAD_FEATURE_META.get(col, col),
                "group": "kronos" if is_kr else "traditional",
                "importance_pct": round(pct, 2),
                "live_value": _clean_num(raw_v, 4),
            }
        )
    feat_items.sort(key=lambda x: x["importance_pct"], reverse=True)

    # ── 4. Build Step-by-Step Future Trajectory (1 .. H) ──
    latest_close = float(closes[-1])
    pred_kronos_ret_pct = float(x_live["kronos_ret_h_pct"].iloc[0])
    pred_kronos_ema2_ret_pct = float(kr_ema2_all[-1])
    prev_kronos_ema2_ret_pct = float(kr_ema2_all[-2]) if m_total >= 2 else pred_kronos_ema2_ret_pct

    denom_kr = max(1e-4, 1.0 + pred_kronos_ret_pct / 100.0)
    gamma_h = max(0.25, (1.0 + pred_hybrid_ret_pct / 100.0) / denom_kr)
    gamma_ema = max(0.25, (1.0 + pred_kronos_ema2_ret_pct / 100.0) / denom_kr)

    down_spread_pct = pred_hybrid_ret_pct - q_low
    up_spread_pct = q_high - pred_hybrid_ret_pct

    future_bars: list[dict[str, Any]] = []
    for idx_step, kp in enumerate(live_kronos_preds, start=1):
        frac = idx_step / max(1, horizon)
        sqrt_frac = math.sqrt(frac)
        drift_mult = gamma_h ** frac
        ema_mult = gamma_ema ** frac

        kr_o = float(kp["open"])
        kr_h = float(kp["high"])
        kr_l = float(kp["low"])
        kr_c = float(kp["close"])

        ema_c = kr_c * ema_mult
        hyb_c = kr_c * drift_mult
        hyb_o = kr_o * (gamma_h ** ((idx_step - 0.5) / max(1, horizon)))
        hyb_h = max(kr_h * drift_mult, hyb_o, hyb_c)
        hyb_l = min(kr_l * drift_mult, hyb_o, hyb_c)

        band_lo = hyb_c * max(0.1, 1.0 - (down_spread_pct * sqrt_frac) / 100.0)
        band_hi = hyb_c * (1.0 + (up_spread_pct * sqrt_frac) / 100.0)

        kr_span = max(kr_h - kr_l, latest_close * 1e-5)
        kr_body_pct = abs(kr_c - kr_o) / kr_span * 100.0

        future_bars.append(
            {
                "step": idx_step,
                "timestamp": str(kp.get("timestamp", "")),
                "date": _format_display_ts(str(kp.get("timestamp", "")), market, timeframe),
                "kronos_open": round(kr_o, price_digits),
                "kronos_high": round(kr_h, price_digits),
                "kronos_low": round(kr_l, price_digits),
                "kronos_close": round(kr_c, price_digits),
                "kronos_body_pct": round(kr_body_pct, 1),
                "kronos_ret_pct": round((kr_c / latest_close - 1.0) * 100.0, 2),
                "kronos_ema2_close": round(ema_c, price_digits),
                "kronos_ema2_ret_pct": round((ema_c / latest_close - 1.0) * 100.0, 2),
                "hybrid_open": round(hyb_o, price_digits),
                "hybrid_high": round(hyb_h, price_digits),
                "hybrid_low": round(hyb_l, price_digits),
                "hybrid_close": round(hyb_c, price_digits),
                "hybrid_ret_pct": round((hyb_c / latest_close - 1.0) * 100.0, 2),
                "q15_price": round(band_lo, price_digits),
                "q85_price": round(band_hi, price_digits),
            }
        )

    hybrid_target_price = round(latest_close * (1.0 + pred_hybrid_ret_pct / 100.0), price_digits)
    kronos_target_price = round(latest_close * (1.0 + pred_kronos_ret_pct / 100.0), price_digits)
    kronos_ema2_target_price = round(latest_close * (1.0 + pred_kronos_ema2_ret_pct / 100.0), price_digits)
    trad_target_price = round(latest_close * (1.0 + pred_trad_ret_pct / 100.0), price_digits)
    q15_target_price = round(latest_close * (1.0 + q_low / 100.0), price_digits)
    q85_target_price = round(latest_close * (1.0 + q_high / 100.0), price_digits)

    # Primary Signal: Kronos-base + EMA2 Asymmetric Three-State Hysteresis
    if pred_kronos_ema2_ret_pct >= KRONOS_ASYM_ENTRY_PCT:
        kr_zone = "bullish"
        kr_zone_label = f"看多触发区 (≥+{KRONOS_ASYM_ENTRY_PCT:.2f}%)"
    elif pred_kronos_ema2_ret_pct <= KRONOS_ASYM_EXIT_PCT:
        kr_zone = "bearish"
        kr_zone_label = f"看空清仓区 (≤{KRONOS_ASYM_EXIT_PCT:.2f}%)"
    else:
        kr_zone = "neutral"
        kr_zone_label = f"迟滞缓冲带 ({KRONOS_ASYM_EXIT_PCT:.2f}%~+{KRONOS_ASYM_ENTRY_PCT:.2f}%)"

    prev_ema2_pos = int(round(pos_ema2_with_today[-2])) if len(pos_ema2_with_today) >= 2 else 0
    curr_ema2_pos = int(round(pos_ema2_with_today[-1]))
    if prev_ema2_pos == 0 and curr_ema2_pos == 1:
        kr_action, kr_action_label, kr_badge = "BUY_ENTER", "★ 看多建仓 (0%→100%)", "bull"
    elif prev_ema2_pos == 1 and curr_ema2_pos == 1:
        kr_action, kr_action_label, kr_badge = "HOLD_LONG", "● 继续持多 (维持100%)", "bull"
    elif prev_ema2_pos == 1 and curr_ema2_pos == 0:
        kr_action, kr_action_label, kr_badge = "SELL_EXIT", "▼ 看空清仓 (100%→0%)", "bear"
    else:
        kr_action = "WAIT_CASH"
        kr_action_label = "○ 空仓避险 (维持0%)" if kr_zone == "bearish" else "○ 空仓观望 (维持0%)"
        kr_badge = "bear" if kr_zone == "bearish" else "neutral"

    # Compute how many consecutive decision bars the current EMA2 position state has persisted
    streak_bars = 1
    for j in range(len(pos_ema2_with_today) - 2, -1, -1):
        if int(round(pos_ema2_with_today[j])) == curr_ema2_pos:
            streak_bars += 1
        else:
            break
    state_since_idx = max(0, (m_total - 1) - streak_bars + 1)
    state_since_date = date_strs[state_since_idx]

    kronos_ema2_signal = {
        "ema_span": KRONOS_EMA_SPAN,
        "entry_thr_pct": KRONOS_ASYM_ENTRY_PCT,
        "exit_thr_pct": KRONOS_ASYM_EXIT_PCT,
        "raw_ret_pct": round(pred_kronos_ret_pct, 2),
        "prev_ema_ret_pct": round(prev_kronos_ema2_ret_pct, 2),
        "ema_ret_pct": round(pred_kronos_ema2_ret_pct, 2),
        "ema_target_price": kronos_ema2_target_price,
        "zone": kr_zone,
        "zone_label": kr_zone_label,
        "prev_pos": prev_ema2_pos,
        "target_pos": curr_ema2_pos,
        "target_pos_pct": curr_ema2_pos * 100,
        "action": kr_action,
        "action_label": kr_action_label,
        "badge_cls": kr_badge,
        "state_bars": streak_bars,
        "state_since_date": state_since_date,
    }

    if pred_hybrid_ret_pct >= 0.6 and bull_prob_pct >= 55.0:
        stance = "bullish"
        stance_label = "偏多上行预期"
    elif pred_hybrid_ret_pct <= -0.6 and bull_prob_pct <= 45.0:
        stance = "bearish"
        stance_label = "偏空回撤预期"
    else:
        stance = "neutral"
        stance_label = "震荡中性预期"

    curr_hyb_pos = int(round(pos_hyb_with_today[-1]))

    # ── 5. Structured Chinese Quantitative Diagnosis (Dual-Engine: Primary EMA2 + Parallel Hybrid) ──
    calib_delta = pred_hybrid_ret_pct - pred_kronos_ret_pct
    body_r = float(live_row_dict.get("kronos_body_ratio") or 0.0) * 100.0
    up_wick = float(live_row_dict.get("kronos_upper_wick_ratio") or 0.0) * 100.0
    dn_wick = float(live_row_dict.get("kronos_lower_wick_ratio") or 0.0) * 100.0
    kr_rng = float(live_row_dict.get("kronos_range_pct") or 0.0)
    adx_v = _clean_num(live_row_dict.get("trad_adx14"), 1)
    chop_v = _clean_num(live_row_dict.get("trad_chop14"), 1)
    rsi_v = _clean_num(live_row_dict.get("trad_rsi14"), 1)

    consensus_note = (
        "双信号多头共振（主信号与树模型均指向持仓）"
        if curr_ema2_pos == 1 and curr_hyb_pos == 1
        else "双信号防守共振（主信号与树模型均指向空仓）"
        if curr_ema2_pos == 0 and curr_hyb_pos == 0
        else "主副信号分歧（跨牛熊回测建议优先服从零样本 Kronos+EMA2 主信号，警惕单股树模型前期状态偏置）"
    )

    diagnosis = [
        (
            f"★ 主推荐信号（Kronos + EMA2 非对称三态）：当期 Kronos 直出 {horizon} 期涨幅 {pred_kronos_ret_pct:+.2f}%，"
            f"2期因果平滑 EMA2={pred_kronos_ema2_ret_pct:+.2f}%（前值 {prev_kronos_ema2_ret_pct:+.2f}%，处于{kr_zone_label}），"
            f"指令为【{kr_action_label}】（自 {state_since_date} 起连续 {streak_bars} 期维持 {curr_ema2_pos * 100}% 仓位）。"
        ),
        (
            f"并列对照信号（Kronos + LightGBM 融合树）：结合 27 项传统量价校准后预期涨幅 {pred_hybrid_ret_pct:+.2f}% "
            f"（漂移修正 {calib_delta:+.2f}%），上涨概率 {bull_prob_pct:.1f}%（{stance_label}，融合三态仓位 {curr_hyb_pos * 100}%），"
            f"70% 分位扇区 [{q_low:+.2f}%, {q_high:+.2f}%] —— 当前状态：{consensus_note}。"
        ),
        (
            f"实盘级 T+1 扣费模拟验证（近 {strategy_sim['days']} 期）：主推荐 Kronos+EMA2 非对称净收益 {bt_ema2['net_return_pct']:+.2f}% "
            f"（最大回撤 {bt_ema2['max_drawdown_pct']:.2f}%，调仓 {bt_ema2['trade_count']} 次），"
            f"同期一直持有基准 {bt_bh['net_return_pct']:+.2f}%（超额 {bt_ema2['excess_vs_bh_pct']:+.2f}%），"
            f"LightGBM 融合三态净收益 {bt_hyb['net_return_pct']:+.2f}%（调仓 {bt_hyb['trade_count']} 次）。"
        ),
        (
            f"前瞻 K 线形态与量价状态：Kronos 预测未来 {horizon} 根区间总振幅 {kr_rng:.2f}%，实体比 {body_r:.1f}% "
            f"（上影 {up_wick:.0f}% / 下影 {dn_wick:.0f}%）；当前传统 RSI14={rsi_v if rsi_v is not None else '--'}，"
            f"ADX14={adx_v if adx_v is not None else '--'}，CHOP14={chop_v if chop_v is not None else '--'}。"
        ),
    ]

    return {
        "forecast": {
            "latest_date": date_strs[-1],
            "latest_close": round(latest_close, price_digits),
            "horizon_bars": int(horizon),
            "primary_signal": kronos_ema2_signal,
            "kronos_ema2_ret_pct": round(pred_kronos_ema2_ret_pct, 2),
            "kronos_ema2_target_price": kronos_ema2_target_price,
            "hybrid_stance_pos": curr_hyb_pos,
            "stance": stance,
            "stance_label": stance_label,
            "bull_prob_pct": round(bull_prob_pct, 1),
            "hybrid_ret_pct": round(pred_hybrid_ret_pct, 2),
            "hybrid_target_price": hybrid_target_price,
            "kronos_ret_pct": round(pred_kronos_ret_pct, 2),
            "kronos_target_price": kronos_target_price,
            "trad_ret_pct": round(pred_trad_ret_pct, 2),
            "trad_target_price": trad_target_price,
            "q15_ret_pct": round(q_low, 2),
            "q85_ret_pct": round(q_high, 2),
            "q15_target_price": q15_target_price,
            "q85_target_price": q85_target_price,
            "future_bars": future_bars,
        },
        "diagnosis": diagnosis,
        "kronos_live_factors": {k: _clean_num(live_row_dict.get(k), 4) for k in kronos_cols},
        "feature_importance": {
            "kronos_share_pct": round(kronos_gain_sum, 1),
            "traditional_share_pct": round(trad_gain_sum, 1),
            "top_features": feat_items[:16],
            "all_features": feat_items,
            "all_kronos_features": [f for f in feat_items if f["group"] == "kronos"],
        },
        "ablation": ablation,
        "oos_curve": oos_curve,
        "strategy_sim": strategy_sim,
    }


def run_kronos_lgbm_pipeline(
    *,
    market: str = "cnstock",
    symbol: str = "002594",
    timeframe: str = "1d",
    horizon: int = 5,
    window_bars: int = 200,
    lookback: int = 240,
    model_key: str = "kronos-base",
    sample_count: int = 2,
    temperature: float = 0.6,
    force_reextract: bool = False,
    kronos_url: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """End-to-end execution of Kronos rolling feature extraction + EMA2 primary signal + LightGBM ensemble."""
    t_start = time.perf_counter()
    mkt = "crypto" if market.strip().lower() == "crypto" else "cnstock"
    tf = timeframe.strip().lower() if mkt == "crypto" else "1d"
    if mkt == "crypto" and tf not in SUPPORTED_TIMEFRAMES:
        tf = "1d"
    sym = symbol.strip().upper() if mkt == "crypto" else symbol.strip()
    horizon = max(2, min(20, int(horizon)))
    window_bars = max(70, min(300, int(window_bars)))
    sample_count = max(1, min(5, int(sample_count)))
    temperature = max(0.1, min(1.5, float(temperature)))

    if progress_cb:
        progress_cb(3, 100, f"正在加载 {sym} 历史 K 线并检查 Kronos 特征缓存...")

    # 1. Load clean K-line + full causal indicator warmup
    display_name = sym
    if mkt == "cnstock":
        raw = read_cnstock_kline_day(sym)
        clean_df, qc = prepare_clean_kline_frame(raw, sym)
        if clean_df.empty:
            raise ValueError(qc.get("reason") or f"未找到 A 股 {sym} 的有效前复权日线数据")
        meta = _load_security_metadata([sym]).get(sym, {})
        display_name = meta.get("stock_name") or sym
        full_df, _ = compute_full_indicators_from_frame(clean_df)
        date_fmt = "%Y-%m-%d"
        price_digits = 2 if float(full_df["close"].iloc[-1]) >= 5 else 3
    else:
        clean_df, qc = _load_crypto_kline_and_derivatives(sym, tf)
        if clean_df.empty:
            raise ValueError(qc.get("reason") or f"未找到加密交易对 {sym} ({tf}) 的有效 K 线数据")
        base_df, _ = compute_full_indicators_from_frame(clean_df)
        full_df = _enrich_crypto_specific_indicators(base_df, tf)
        date_fmt = SUPPORTED_TIMEFRAMES[tf]["date_fmt"]
        last_p = float(full_df["close"].iloc[-1])
        price_digits = 2 if last_p >= 50 else (4 if last_p >= 1 else 5)

    n_bars = len(full_df)
    min_warmup_idx = min(60, max(20, n_bars // 5))
    if n_bars < min_warmup_idx + horizon + 35:
        raise ValueError(f"{sym} 历史 K 线总数 ({n_bars}) 不足以支撑滚动特征提取与 {horizon} 期样本外训练")

    start_target_idx = max(min_warmup_idx, n_bars - window_bars)
    target_indices = list(range(start_target_idx, n_bars))
    total_targets = len(target_indices)

    idx_timestamps = pd.to_datetime(full_df.index)
    iso_timestamps = [_format_bar_iso(ts, mkt) for ts in idx_timestamps]
    opens_arr = full_df["open"].to_numpy(dtype=float)
    highs_arr = full_df["high"].to_numpy(dtype=float)
    lows_arr = full_df["low"].to_numpy(dtype=float)
    closes_arr = full_df["close"].to_numpy(dtype=float)
    vols_arr = full_df["volume"].to_numpy(dtype=float)
    amts_arr = (
        pd.to_numeric(full_df["amount"], errors="coerce").fillna(full_df["close"] * full_df["volume"]).to_numpy(dtype=float)
        if "amount" in full_df.columns
        else (closes_arr * vols_arr)
    )
    vol_ma20_arr = pd.to_numeric(full_df["vol_ma20"], errors="coerce").to_numpy(dtype=float)
    susp_arr = (
        pd.to_numeric(full_df["suspension"], errors="coerce").fillna(0).to_numpy(dtype=int)
        if "suspension" in full_df.columns
        else np.zeros(n_bars, dtype=int)
    )

    # Check local cache first when an explicit model_key is requested so 100%-cached runs finish in <0.6s
    client = KronosClient(base_url=kronos_url)
    resolved_key = model_key if (model_key and model_key != "auto") else "kronos-base"
    ctx_limit = 2048 if "mini" in resolved_key else 512
    eff_lookback = max(60, min(int(lookback), ctx_limit - horizon - 4, 400))

    cache_path = _cache_file_path(resolved_key, mkt, sym, tf, eff_lookback, horizon)
    cache_map: dict[str, Any] = {} if force_reextract else _load_json_cache(cache_path)

    need_remote_extract = force_reextract or model_key == "auto"
    if not need_remote_extract:
        for bar_i in target_indices:
            entry = cache_map.get(iso_timestamps[bar_i])
            is_last = bar_i == n_bars - 1
            if not (entry and isinstance(entry.get("features"), dict) and (not is_last or entry.get("pred_klines"))):
                need_remote_extract = True
                break

    if need_remote_extract:
        st = client.ensure_ready(preferred_model=model_key if model_key != "auto" else None)
        active_model = st.get("current_model") or {
            "key": resolved_key,
            "name": resolved_key,
            "device": "cuda:0",
            "context_length": ctx_limit,
        }
        active_model_key = str(active_model.get("key") or resolved_key)
        ctx_limit = int(active_model.get("context_length") or ctx_limit)
        eff_lookback = max(60, min(int(lookback), ctx_limit - horizon - 4, 400))
        cache_path = _cache_file_path(active_model_key, mkt, sym, tf, eff_lookback, horizon)
        cache_map = {} if force_reextract else _load_json_cache(cache_path)
    else:
        active_model_key = resolved_key
        active_model = {
            "key": active_model_key,
            "name": "Kronos-base" if active_model_key == "kronos-base" else active_model_key,
            "device": "cuda:0 (cached)",
            "context_length": ctx_limit,
        }

    all_kline_records: list[dict[str, Any]] | None = None
    newly_extracted = 0
    cached_hits = 0

    kronos_rows: list[dict[str, float]] = []
    live_kronos_preds: list[dict[str, Any]] = []

    for pos, bar_i in enumerate(target_indices):
        bar_key = iso_timestamps[bar_i]
        is_last_live_bar = bar_i == n_bars - 1
        entry = cache_map.get(bar_key)

        if entry and isinstance(entry.get("features"), dict) and (not is_last_live_bar or entry.get("pred_klines")):
            kronos_rows.append(entry["features"])
            if is_last_live_bar:
                live_kronos_preds = entry["pred_klines"]
            cached_hits += 1
        else:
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
            fut_ts = _generate_future_timestamps(idx_timestamps[bar_i], mkt, tf, horizon)

            pct = 8 + int(round((pos / max(1, total_targets)) * 78))
            if progress_cb:
                progress_cb(
                    pct,
                    100,
                    f"Kronos ({active_model_key} @ {active_model.get('device', 'gpu')}) 正在提取无未来滚动特征 [{pos + 1}/{total_targets}] · {bar_key[:16]}",
                )

            res = client.predict_klines(
                hist_slice,
                lookback=len(hist_slice),
                pred_len=horizon,
                interval=tf if mkt == "crypto" else "1d",
                future_timestamps=fut_ts,
                temperature=temperature,
                top_p=0.9,
                sample_count=sample_count,
            )
            preds = res.get("prediction_results") or []
            vma_i = float(vol_ma20_arr[bar_i]) if math.isfinite(vol_ma20_arr[bar_i]) else None
            feats = extract_kronos_features_from_preds(closes_arr[bar_i], vma_i, preds)
            cache_map[bar_key] = {
                "features": feats,
                "pred_klines": preds,
            }
            kronos_rows.append(feats)
            if is_last_live_bar:
                live_kronos_preds = preds
            newly_extracted += 1

            if newly_extracted % 20 == 0:
                _save_json_cache(cache_path, cache_map)

    if newly_extracted > 0:
        _save_json_cache(cache_path, cache_map)

    if progress_cb:
        progress_cb(90, 100, f"Kronos 特征提取就绪（新增推理 {newly_extracted} 根 / 命中缓存 {cached_hits} 根），正在计算 EMA2 主信号与 LightGBM 融合回测...")

    # 3. Combine with traditional price-volume & regime features on target_indices
    trad_full = build_traditional_feature_frame(full_df, is_crypto=(mkt == "crypto"))
    trad_sub = trad_full.iloc[target_indices].reset_index(drop=True)
    kronos_df = pd.DataFrame(kronos_rows)
    combined_features = pd.concat([kronos_df, trad_sub], axis=1)

    target_closes = pd.Series(closes_arr[target_indices])
    target_opens = pd.Series(opens_arr[target_indices])
    target_susps = pd.Series(susp_arr[target_indices])
    target_date_strs = [idx_timestamps[i].strftime(date_fmt) for i in target_indices]

    model_out = train_and_forecast_hybrid_lgbm(
        combined_features,
        target_closes,
        target_date_strs,
        live_kronos_preds,
        horizon=horizon,
        market=mkt,
        timeframe=tf,
        price_digits=price_digits,
        open_series=target_opens,
        susp_series=target_susps,
        symbol=sym,
    )

    # 4. Recent 130 historical bars for the zoomable 4K interactive forecast chart
    hist_tail_count = min(130, n_bars)
    hist_slice_df = full_df.iloc[n_bars - hist_tail_count :]
    history_chart = [
        {
            "date": ts.strftime(date_fmt),
            "open": round(float(r["open"]), price_digits),
            "high": round(float(r["high"]), price_digits),
            "low": round(float(r["low"]), price_digits),
            "close": round(float(r["close"]), price_digits),
            "volume": round(float(r["volume"]), 2),
            "sma20": _clean_num(r.get("sma20"), price_digits),
            "sma50": _clean_num(r.get("sma50"), price_digits),
            "bb_upper": _clean_num(r.get("bb_upper"), price_digits),
            "bb_lower": _clean_num(r.get("bb_lower"), price_digits),
        }
        for ts, r in hist_slice_df.iterrows()
    ]

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    if progress_cb:
        progress_cb(100, 100, f"预测完成！总耗时 {elapsed_sec}s")

    return {
        "meta": {
            "market": mkt,
            "symbol": sym,
            "display_name": display_name,
            "timeframe": tf,
            "timeframe_label": "日线 1D" if mkt == "cnstock" else SUPPORTED_TIMEFRAMES[tf]["label"],
            "price_digits": price_digits,
            "currency": "CNY" if mkt == "cnstock" else "USDT",
            "currency_symbol": "¥" if mkt == "cnstock" else "$",
            "kronos_server": client.base_url,
            "kronos_model": active_model,
            "lookback_bars": eff_lookback,
            "window_bars": total_targets,
            "cached_bars": cached_hits,
            "newly_extracted_bars": newly_extracted,
            "elapsed_seconds": elapsed_sec,
        },
        "history_bars": history_chart,
        **model_out,
    }


# ── Asynchronous Background Job Manager for Smooth Progress UI ───────────────
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
MAX_KEEP_JOBS = 30


def start_prediction_job(params: dict[str, Any]) -> dict[str, Any]:
    """Start a background Kronos + LightGBM prediction job and return its initial job record."""
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    job_rec: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "percent": 2,
        "message": "任务已创建，准备调用局域网 Kronos 特征提取器...",
        "created_at": now,
        "updated_at": now,
        "params": params,
        "result": None,
        "error": None,
    }
    with _JOBS_LOCK:
        if len(_JOBS) >= MAX_KEEP_JOBS:
            oldest_key = min(_JOBS, key=lambda k: _JOBS[k]["created_at"])
            _JOBS.pop(oldest_key, None)
        _JOBS[job_id] = job_rec

    def _update_progress(pct: int, _total: int, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["percent"] = int(max(1, min(100, pct)))
                _JOBS[job_id]["message"] = msg
                _JOBS[job_id]["updated_at"] = time.time()

    def _worker() -> None:
        try:
            res = run_kronos_lgbm_pipeline(
                market=str(params.get("market", "cnstock")),
                symbol=str(params.get("symbol", "002594")),
                timeframe=str(params.get("timeframe", "1d")),
                horizon=int(params.get("horizon", 5)),
                window_bars=int(params.get("window_bars", 200)),
                lookback=int(params.get("lookback", 240)),
                model_key=str(params.get("model_key", "kronos-base")),
                sample_count=int(params.get("sample_count", 2)),
                temperature=float(params.get("temperature", 0.6)),
                force_reextract=bool(params.get("force_reextract", False)),
                kronos_url=params.get("kronos_url") or None,
                progress_cb=_update_progress,
            )
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["status"] = "done"
                    _JOBS[job_id]["percent"] = 100
                    _JOBS[job_id]["message"] = "预测与样本外验证已完成"
                    _JOBS[job_id]["result"] = res
                    _JOBS[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["status"] = "failed"
                    _JOBS[job_id]["error"] = str(exc)
                    _JOBS[job_id]["message"] = f"预测失败：{exc}"
                    _JOBS[job_id]["updated_at"] = time.time()

    t = threading.Thread(target=_worker, name=f"kronos-lgbm-{job_id}", daemon=True)
    t.start()
    return {
        "job_id": job_id,
        "status": "running",
        "percent": 2,
        "message": job_rec["message"],
    }


def get_prediction_job(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if not rec:
            return None
        return dict(rec)
