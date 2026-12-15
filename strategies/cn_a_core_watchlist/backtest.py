"""复用 v3 撮合与退出的核心池研究适配，不改变旧策略默认行为。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend_v2.features import FeaturePanel as V2FeaturePanel
from strategies.cn_a_uptrend_v3.backtest import BacktestResult, RuleParams, run_backtest as run_v3_backtest
from strategies.cn_a_uptrend_v3.features import FeaturePanel as V3FeaturePanel

from .features import CoreFeaturePanel

EVIDENCE_FRAMES = {
    "stable_score": "stable_score", "return252": "return252", "downside_vol252": "downside_vol252",
    "excess_consistency": "excess_consistency", "amount20": "amount20", "pool_rank": "pool_rank",
    "previous_high20": "previous_high20", "vol10_before": "vol10_before", "vol60_before": "vol60_before",
    "amount_ratio": "amount_ratio", "return20": "return20", "bias20": "bias20", "sma60": "sma60",
    "sma60_slope20": "sma60_slope20",
}
EVIDENCE_FLAGS = {
    "pool_member": "pool", "setup_pass": "setup", "structure_pass": "structure_pass",
    "contraction_pass": "contraction_pass", "first_breakout": "first_breakout",
    "volume_pass": "volume_pass", "not_extended": "not_extended",
}


def adapt_features(base: V2FeaturePanel, core: CoreFeaturePanel,
                   eligible: pd.DataFrame) -> V3FeaturePanel:
    for frame, name in ((eligible, "候选"), (core.stable_score, "稳定评分")):
        if not base.candidates.index.equals(frame.index) or not base.candidates.columns.equals(frame.columns):
            raise ValueError(f"{name}与退出特征未对齐")
    eligible = eligible.fillna(False).astype(bool)
    score = core.stable_score
    false = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)
    adapted_base = replace(
        base, candidates=eligible, trend_candidates=eligible, momentum=score,
        bias=core.bias20, overheated=false,
    )
    return V3FeaturePanel(
        adapted_base, eligible, core.downside_vol252, core.excess_consistency, eligible, score,
    )


def slice_features(features: V3FeaturePanel, end: str | pd.Timestamp) -> V3FeaturePanel:
    def cut(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[:end]

    base = features.base
    sliced_base = replace(
        base, candidates=cut(base.candidates), trend_candidates=cut(base.trend_candidates),
        momentum=cut(base.momentum), bias=cut(base.bias), overheated=cut(base.overheated),
        crosses={key: cut(value) for key, value in base.crosses.items()},
        short_ma=cut(base.short_ma), long_mas={key: cut(value) for key, value in base.long_mas.items()},
    )
    return replace(
        features, base=sliced_base, candidates=cut(features.candidates),
        volatility=cut(features.volatility), trend_r2=cut(features.trend_r2),
        smooth=cut(features.smooth), score=cut(features.score),
    )


def attach_entry_evidence(result: BacktestResult, core: CoreFeaturePanel, close: pd.DataFrame,
                          entry_mode: str) -> BacktestResult:
    selections = result.selections.copy()
    selections["entry_mode"] = entry_mode
    if selections.empty:
        result.selections = selections
        return result
    selections["signal_date"] = pd.to_datetime(selections["signal_date"])
    selections["entry_date"] = pd.to_datetime(selections["entry_date"])
    date_i = close.index.get_indexer(selections["signal_date"])
    code_i = close.columns.get_indexer(selections["code"].astype(str))
    if (date_i < 0).any() or (code_i < 0).any():
        raise ValueError("进入信号无法映射回行情")
    close_values = close.to_numpy(float)
    selections["signal_close"] = close_values[date_i, code_i]
    selections["entry_gap"] = selections["entry_open"] / selections["signal_close"] - 1.0
    selections["pool_asof"] = core.pool_asof.iloc[date_i].to_numpy()
    for output, name in EVIDENCE_FRAMES.items():
        selections[output] = getattr(core, name).to_numpy()[date_i, code_i]
    for output, name in EVIDENCE_FLAGS.items():
        selections[output] = getattr(core, name).to_numpy(bool)[date_i, code_i]

    evidence_columns = [
        "signal_date", "code", "entry_date", "entry_mode", "signal_close", "entry_gap", "pool_asof",
        *EVIDENCE_FRAMES, *EVIDENCE_FLAGS,
    ]
    positions = result.positions.copy()
    positions["signal_date"] = pd.to_datetime(positions["signal_date"])
    positions["entry_date"] = pd.to_datetime(positions["entry_date"])
    positions = positions.merge(
        selections.loc[selections["status"].eq("filled"), evidence_columns],
        on=["signal_date", "code", "entry_date"], how="left", validate="one_to_one", sort=False)
    if positions["entry_mode"].isna().any():
        raise ValueError("实际持仓缺少对应的入场证据")
    result.selections = selections
    result.positions = positions
    return result


def run_window(close: pd.DataFrame, open_px: pd.DataFrame, pre_close: pd.DataFrame,
               mask: pd.DataFrame, suspension: pd.DataFrame, industry: pd.Series,
               features: V3FeaturePanel, params: RuleParams, *, start: str, end: str,
               core: CoreFeaturePanel | None = None, entry_mode: str | None = None) -> BacktestResult:
    result = run_v3_backtest(
        close.loc[:end], open_px.loc[:end], pre_close.loc[:end], mask.loc[:end], industry, params,
        suspension=suspension.loc[:end], features=slice_features(features, end), start=start,
    )
    if core is not None:
        if entry_mode is None:
            raise ValueError("核心池回测必须提供 entry_mode")
        result = attach_entry_evidence(result, core, close, entry_mode)
    return result


__all__ = ["adapt_features", "attach_entry_evidence", "run_window", "slice_features"]
