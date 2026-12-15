"""v9/v3/BM 对照及包含浮盈保护级别的完整报表。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from strategies.cn_a_uptrend_v3.backtest import BacktestResult
from strategies.cn_a_uptrend_v3.reporting import (
    build_detail_sections as build_v3_detail_sections,
    industry_group_stats,
    stock_group_stats,
    write_report_assets as write_v3_report_assets,
)


def write_report_assets(result: BacktestResult, bm: pd.DataFrame, asset_dir: Path,
                        initial_cash: float, baseline: BacktestResult | None = None) -> dict:
    return write_v3_report_assets(
        result, bm, asset_dir, initial_cash, baseline, version="v9", baseline_version="v3",
        exit_stages=(1, 2, 3, 4),
    )


def build_detail_sections(result: BacktestResult, assets: dict, initial_cash: float) -> str:
    return build_v3_detail_sections(result, assets, initial_cash, version="v9")


__all__ = ["stock_group_stats", "industry_group_stats", "write_report_assets", "build_detail_sections"]
