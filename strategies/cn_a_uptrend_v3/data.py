"""申万一级行业快照读取与可复现缓存。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import text

CACHE_NAME = "sw_l1_constituent.parquet"
REQUIRED_COLUMNS = ["code", "industry_code", "industry_name", "snapshot_date"]


def _validate(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"行业缓存缺少字段: {sorted(missing)}")
    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])
    if frame.empty or frame["code"].duplicated().any():
        raise ValueError("行业数据为空或同一股票存在重复一级行业")
    return frame.sort_values("code", kind="stable").reset_index(drop=True)


def _fetch_industry() -> pd.DataFrame:
    from utils.db import get_contract_engine

    query = text("""
        SELECT c.stock_code AS code, c.index_code AS industry_code,
               i.index_name AS industry_name, c.snapshot_date
        FROM cnstock_sw_index_constituent AS c
        JOIN cnstock_sw_industry AS i ON i.index_code = c.index_code
        WHERE i.level = 1
          AND c.snapshot_date = (
              SELECT max(c2.snapshot_date)
              FROM cnstock_sw_index_constituent AS c2
              JOIN cnstock_sw_industry AS i2 ON i2.index_code = c2.index_code
              WHERE i2.level = 1
          )
    """)
    with get_contract_engine().connect() as conn:
        return pd.read_sql(query, conn, parse_dates=["snapshot_date"])


def load_industry(cache: Path, refresh: bool = False) -> pd.DataFrame:
    path = cache / CACHE_NAME
    if path.exists() and not refresh:
        return _validate(pd.read_parquet(path))
    frame = _validate(_fetch_industry())
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def industry_series(frame: pd.DataFrame) -> pd.Series:
    frame = _validate(frame)
    return frame.set_index("code")["industry_name"].rename("industry")


__all__ = ["CACHE_NAME", "REQUIRED_COLUMNS", "load_industry", "industry_series"]
