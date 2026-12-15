"""Unit and HTTP endpoint tests for the 4K A-share portfolio & indicator web app."""
from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from aiohttp.test_utils import TestClient, TestServer

from web.crypto_service import (
    _enrich_crypto_specific_indicators,
    aggregate_crypto_holdings,
    clear_crypto_caches,
    describe_crypto_derivatives,
)
from web.server import create_app
from web.service import (
    CachedStockComputation,
    _STOCK_CACHE,
    aggregate_holdings,
    align_orders_to_kline_bars,
    build_latest_readings_table,
    clear_caches,
    compute_full_indicators_from_frame,
    extract_latest_summary,
    get_stock_detail_payload,
    prepare_clean_kline_frame,
)


def _make_synthetic_raw_kline(n: int = 340, with_nonpositive_prefix: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-02", periods=n, freq="B", tz="UTC")
    steps = rng.normal(0.0012, 0.018, size=n)
    close = 50.0 * np.exp(np.cumsum(steps))
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=n)))
    low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=n)))
    volume = rng.integers(800_000, 9_000_000, size=n)

    if with_nonpositive_prefix:
        close[:12] = -1.5
        low_p[:12] = -2.0

    return pd.DataFrame(
        {
            "trade_time": dates,
            "open_price": open_p,
            "high_price": high_p,
            "low_price": low_p,
            "close_price": close,
            "volume": volume,
            "amount": close * volume,
            "pre_close": np.roll(close, 1),
            "suspension": np.zeros(n, dtype=int),
        }
    )


def test_prepare_clean_kline_frame_truncates_nonpositive_and_deduplicates():
    raw = _make_synthetic_raw_kline(320, with_nonpositive_prefix=True)
    dup = pd.concat([raw, raw.iloc[[-1]]], ignore_index=True)

    frame, qc = prepare_clean_kline_frame(dup, "600893")
    assert qc["has_kline"] is True
    assert qc["nonpositive_rows"] == 12
    assert qc["excluded_rows"] == 12
    assert qc["duplicate_dates"] == 1
    assert len(frame) == 308
    assert (frame[["open", "high", "low", "close"]] > 0).all().all()
    assert frame.index.is_unique and frame.index.is_monotonic_increasing


def test_prepare_clean_kline_frame_handles_empty_etf():
    frame, qc = prepare_clean_kline_frame(pd.DataFrame(), "159750")
    assert frame.empty
    assert qc["has_kline"] is False


def test_compute_full_indicators_and_summary_produce_finite_json(monkeypatch):
    clear_caches()
    raw = _make_synthetic_raw_kline(340)
    frame, qc = prepare_clean_kline_frame(raw, "002594")
    full_df, indicator_count = compute_full_indicators_from_frame(frame)

    assert indicator_count >= 35
    summary = extract_latest_summary(full_df)
    assert summary["long_direction"] in {"bull", "bear", "neutral"}
    assert summary["adx14"] is not None
    assert summary["chop14"] is not None

    readings = build_latest_readings_table(full_df.reset_index(names="date"))
    assert len(readings) >= 16

    # Populate cache and mock DB calls to verify detail payload serialization
    _STOCK_CACHE["002594"] = CachedStockComputation(
        created_at=1e12,
        full_df=full_df,
        qc=qc,
        indicator_count=indicator_count,
    )
    monkeypatch.setattr("web.service._load_security_metadata", lambda codes=None: {
        "002594": {
            "stock_code": "002594",
            "exchange_code": "SZ",
            "stock_name": "比亚迪",
            "is_active": True,
            "industry_name": "乘用车",
            "snapshot": {"pe_ratio": 18.5, "pb_ratio": 3.4, "turnover_rate": 1.8, "change_pct_ytd": 12.3},
        }
    })
    monkeypatch.setattr("web.service._fetch_raw_ashare_positions", lambda: [])

    payload = get_stock_detail_payload("002594", years=1.0)
    assert payload["has_kline"] is True
    assert payload["stock"]["stock_name"] == "比亚迪"
    assert len(payload["interpretations"]) == 6

    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert len(decoded["series"]["dates"]) == decoded["qc"]["view_trading_days"]


def test_aggregate_holdings_merges_multi_account_and_handles_etf(monkeypatch):
    clear_caches()
    raw = _make_synthetic_raw_kline(320)
    frame, qc = prepare_clean_kline_frame(raw, "300866")
    full_df, indicator_count = compute_full_indicators_from_frame(frame)
    _STOCK_CACHE["300866"] = CachedStockComputation(
        created_at=1e12,
        full_df=full_df,
        qc=qc,
        indicator_count=indicator_count,
    )

    monkeypatch.setattr("web.service._load_security_metadata", lambda codes=None: {})
    monkeypatch.setattr("web.service.warm_stock_cache_batch", lambda codes, force_refresh=False: None)

    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    rows = [
        {
            "id": 39,
            "security_code": "300866",
            "security_name": "安克创新",
            "quantity": 5000.0,
            "cost_price": 110.0,
            "current_price": 120.0,
            "account_name": "平安吕",
            "account_no": "3272****",
            "broker_name": "平安证券",
            "reason": "出海消费电子龙头",
            "target_price": 200.0,
            "strategy": "长线",
            "status": "OPEN",
            "updated_at": now,
        },
        {
            "id": 50,
            "security_code": "300866",
            "security_name": "安克创新",
            "quantity": 1000.0,
            "cost_price": 80.0,
            "current_price": 120.0,
            "account_name": "华泰舒",
            "account_no": "6666****",
            "broker_name": "华泰证券",
            "reason": "低吸加仓",
            "target_price": 170.0,
            "strategy": "中线",
            "status": "OPEN",
            "updated_at": now,
        },
        {
            "id": 26,
            "security_code": "159750",
            "security_name": "港科技50ETF",
            "quantity": 100000.0,
            "cost_price": 1.0,
            "current_price": 0.85,
            "account_name": "平安吕",
            "account_no": "3272****",
            "broker_name": "平安证券",
            "reason": "港股科技配置",
            "target_price": 1.5,
            "strategy": "长线",
            "status": "OPEN",
            "updated_at": now,
        },
        {
            "id": 4,
            "security_code": "688017",
            "security_name": "绿的谐波",
            "quantity": 0.0,
            "cost_price": 130.0,
            "current_price": 170.0,
            "account_name": "华泰舒",
            "account_no": "6666****",
            "broker_name": "华泰证券",
            "reason": "机器人",
            "target_price": 180.0,
            "strategy": "中线",
            "status": "CLOSED",
            "updated_at": now,
        },
    ]

    res_open = aggregate_holdings(rows, scope="OPEN", include_indicators=True)
    assert res_open["counts"] == {"OPEN": 2, "CLOSED": 1, "ALL": 3}
    assert len(res_open["items"]) == 2

    anker = next(x for x in res_open["items"] if x["security_code"] == "300866")
    assert anker["quantity"] == 6000.0
    assert math.isclose(anker["avg_cost_price"], (5000 * 110 + 1000 * 80) / 6000.0, rel_tol=1e-5)
    assert anker["account_count"] == 2
    assert anker["has_kline"] is True
    assert anker["indicators"] is not None

    etf = next(x for x in res_open["items"] if x["security_code"] == "159750")
    assert etf["has_kline"] is False
    assert etf["indicators"] is None
    assert etf["latest_price"] == 0.85


def test_http_routes_serve_index_static_and_json_apis(monkeypatch):
    monkeypatch.setattr(
        "web.server.get_holdings_payload",
        lambda scope, refresh: {
            "scope": scope,
            "counts": {"OPEN": 1, "CLOSED": 0, "ALL": 1},
            "summary": {
                "total_securities": 1,
                "open_securities": 1,
                "kline_ready_securities": 1,
                "total_market_value": 100000.0,
                "total_cost_value": 90000.0,
                "total_pnl_amount": 10000.0,
                "total_pnl_pct": 11.11,
            },
            "items": [],
        },
    )
    monkeypatch.setattr(
        "web.server.get_stock_detail_payload",
        lambda code, years, refresh: {"has_kline": False, "stock": {"stock_code": code, "stock_name": "测试"}, "message": "ok"},
    )
    monkeypatch.setattr(
        "web.server.search_securities",
        lambda q, limit: [{"stock_code": "002594", "stock_name": "比亚迪", "exchange_code": "SZ", "is_active": True, "has_kline": True}],
    )
    monkeypatch.setattr(
        "web.server.get_portal_overview_payload",
        lambda: {
            "cnstock": {"open_count": 7, "closed_count": 22, "total_market_value": 3100000.0, "total_pnl": -600000.0, "total_pnl_pct": -16.2, "top_holdings": []},
            "crypto": {"open_count": 6, "closed_count": 5, "total_market_value": 163000.0, "total_pnl": -230000.0, "total_pnl_pct": -58.5, "top_holdings": []},
            "fear_greed": {"date": "2026-12-08", "value": 7, "classification": "Extreme Fear"},
        },
    )
    monkeypatch.setattr(
        "web.server.get_crypto_holdings_payload",
        lambda scope, tf, refresh: {
            "scope": scope,
            "timeframe": tf,
            "counts": {"OPEN": 6, "CLOSED": 5, "ALL": 11},
            "fear_greed": {"date": "2026-12-08", "value": 7, "classification": "Extreme Fear"},
            "available_symbols": [],
            "summary": {"total_securities": 1, "open_securities": 1, "kline_ready_securities": 1, "total_market_value": 35000.0, "total_cost_value": 75000.0, "total_pnl_amount": -40000.0, "total_pnl_pct": -53.3},
            "items": [],
        },
    )
    monkeypatch.setattr(
        "web.server.get_crypto_detail_payload",
        lambda sym, tf, days, refresh: {"has_kline": False, "crypto": {"symbol": sym, "timeframe": tf}, "message": "ok"},
    )
    monkeypatch.setattr(
        "web.server.list_available_crypto_symbols",
        lambda: [{"symbol": "BTC/USDT", "bars_1d": 2168, "first_date": "2021-01-01", "last_date": "2026-12-08", "has_kline": True}],
    )

    async def _run():
        app = create_app()
        async with TestClient(TestServer(app)) as client:
            r_health = await client.get("/api/health")
            assert r_health.status == 200
            assert (await r_health.json())["status"] == "ok"

            # 1. Home Portal Navigation Page
            r_home = await client.get("/")
            assert r_home.status == 200
            home_html = await r_home.text()
            assert 'href="/cnstock"' in home_html
            assert 'href="/crypto"' in home_html

            # 2. A-share Terminal Page
            r_cn = await client.get("/cnstock")
            assert r_cn.status == 200
            html = await r_cn.text()
            assert "GinkgoBrain" in html
            assert "holdingsTable" in html
            assert "primary-kline-stage" in html
            assert "secondary-categories-stack" in html
            assert 'data-overlay-expand="momentum"' in html
            assert 'data-overlay-close="momentum"' in html
            assert 'data-cat-group="momentum"' in html
            assert 'id="toggleHeroTradesBtn"' in html

            # 3. Crypto Terminal Page & Assets
            r_cc = await client.get("/crypto")
            assert r_cc.status == 200
            cc_html = await r_cc.text()
            assert 'data-cat-group="derivatives"' in cc_html
            assert 'id="toggleHeroFgBtn"' in cc_html
            assert 'id="toggleHeroTradesBtn"' in cc_html
            assert "crypto_charts.js" in cc_html

            r_js = await client.get("/static/charts.js")
            assert r_js.status == 200
            assert "setShowHeroTrades" in (await r_js.text())
            r_app = await client.get("/static/app.js")
            assert r_app.status == 200
            assert "applyHeroTrades" in (await r_app.text())

            r_cjs = await client.get("/static/crypto_charts.js")
            assert r_cjs.status == 200
            cjs_txt = await r_cjs.text()
            assert "setShowHeroFearGreed" in cjs_txt
            assert "setShowHeroTrades" in cjs_txt
            r_capp = await client.get("/static/crypto_app.js")
            assert r_capp.status == 200
            capp_txt = await r_capp.text()
            assert "applyHeroFearGreed" in capp_txt
            assert "applyHeroTrades" in capp_txt

            r_ov = await client.get("/api/overview")
            assert r_ov.status == 200
            assert (await r_ov.json())["crypto"]["open_count"] == 6

            r_hold = await client.get("/api/holdings?scope=OPEN")
            assert r_hold.status == 200
            assert (await r_hold.json())["scope"] == "OPEN"

            r_chold = await client.get("/api/crypto/holdings?scope=OPEN&tf=4h")
            assert r_chold.status == 200
            assert (await r_chold.json())["timeframe"] == "4h"

            r_cdetail = await client.get("/api/crypto/detail?symbol=BTC/USDT&tf=4h&days=180")
            assert r_cdetail.status == 200
            assert (await r_cdetail.json())["crypto"]["symbol"] == "BTC/USDT"

            r_bad = await client.get("/api/holdings?scope=INVALID")
            assert r_bad.status == 400

            r_stock = await client.get("/api/stock/002594?years=2")
            assert r_stock.status == 200
            assert (await r_stock.json())["stock"]["stock_code"] == "002594"

            r_search = await client.get("/api/search?q=002594")
            assert r_search.status == 200
            assert len((await r_search.json())["items"]) == 1

    asyncio.run(_run())


def test_crypto_specific_indicators_and_derivatives_interpretation(monkeypatch):
    clear_crypto_caches()
    raw = _make_synthetic_raw_kline(320)
    frame, _ = prepare_clean_kline_frame(raw, "BTC/USDT")
    frame["funding_rate"] = -0.00045
    frame["oi_coin"] = 100_000.0
    frame["oi_usd"] = 4_800_000_000.0
    frame["liq_long_usd"] = 2_500_000.0
    frame["liq_short_usd"] = 800_000.0
    frame["top_pos_ratio"] = 1.65
    frame["top_acc_ratio"] = 2.40
    frame["global_acc_ratio"] = 2.15
    frame["taker_vol_ratio"] = 1.08
    frame["fear_greed"] = 12.0

    full_df, _ = compute_full_indicators_from_frame(frame)
    enriched = _enrich_crypto_specific_indicators(full_df, "4h")
    assert "drawdown100_pct" in enriched.columns
    assert (enriched["drawdown100_pct"] <= 0.0).all()
    assert math.isclose(float(enriched["funding_bp"].iloc[-1]), -4.5, rel_tol=1e-4)
    assert float(enriched["liq_imbalance"].iloc[-1]) > 0.0

    df_view = enriched.reset_index(names="date")
    df_view["date_str"] = pd.to_datetime(df_view["date"]).dt.strftime("%Y-%m-%d %H:%M")
    interp = describe_crypto_derivatives(df_view)
    assert "合约衍生品与市场情绪解读" in interp
    assert "资金费率" in interp
    assert "恐慌与贪婪指数" in interp

    monkeypatch.setattr("web.crypto_service._load_latest_tickers", lambda syms: {})
    monkeypatch.setattr("web.crypto_service.warm_crypto_cache_batch", lambda syms, tf, force_refresh=False: None)
    monkeypatch.setattr("web.crypto_service.get_latest_fear_greed", lambda: {"date": "2026-12-08", "value": 7, "classification": "Extreme Fear"})
    monkeypatch.setattr("web.crypto_service.list_available_crypto_symbols", lambda: [])

    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    agg = aggregate_crypto_holdings(
        [
            {
                "id": 61,
                "security_code": "HYPE/USDT",
                "security_name": "HYPE",
                "quantity": 18.68,
                "cost_price": -113.55,
                "current_price": 58.0,
                "account_name": "币安合约",
                "broker_name": "币安合约交易所",
                "reason": "合约龙头",
                "target_price": 80.0,
                "strategy": "长线",
                "status": "OPEN",
                "updated_at": now,
            }
        ],
        scope="OPEN",
        timeframe="1d",
        include_indicators=False,
    )
    assert len(agg["items"]) == 1
    assert agg["items"][0]["negative_cost"] is True
    assert agg["items"][0]["pnl_pct"] is None
    assert agg["items"][0]["pnl_amount"] > 0


def test_align_orders_to_kline_bars_ashare_and_crypto_buckets():
    # 1. A-share daily alignment (multi-fill same day + T+0 sell + unadjusted price clamp)
    df_cn = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-04-17", "2026-04-20", "2026-04-21"]),
            "date_str": ["2026-04-17", "2026-04-20", "2026-04-21"],
            "low": [103.0, 102.5, 104.0],
            "high": [105.5, 104.2, 106.5],
            "close": [103.8, 103.0, 105.8],
        }
    )
    cn_orders = [
        {
            "id": 1,
            "side": "BUY",
            "price": 103.8,
            "quantity": 1000.0,
            "fee": 15.0,
            "capital_amount": -103815.0,
            "motive": "建仓",
            "account_name": "华泰舒",
            "trade_time": pd.Timestamp("2026-04-20 09:31:16+08:00"),
        },
        {
            "id": 2,
            "side": "BUY",
            "price": 102.8,
            "quantity": 1000.0,
            "fee": 15.0,
            "capital_amount": -102815.0,
            "motive": "",
            "account_name": "华泰舒",
            "trade_time": pd.Timestamp("2026-04-20 14:40:00+08:00"),
        },
        {
            "id": 3,
            "side": "SELL",
            "price": 140.0,  # Far outside [104.0, 106.5] -> clamped plot_price to close
            "quantity": 500.0,
            "fee": 20.0,
            "capital_amount": 69980.0,
            "motive": "止盈",
            "account_name": "平安吕",
            "trade_time": pd.Timestamp("2026-04-21 10:15:00+08:00"),
        },
    ]
    res_cn = align_orders_to_kline_bars(df_cn, cn_orders, bar_mode="ashare_day", price_digits=3)
    assert res_cn["summary"]["total_orders"] == 3
    assert res_cn["summary"]["view_orders"] == 3
    assert len(res_cn["markers"]) == 2
    m_buy = res_cn["markers"][0]
    assert m_buy["bar_index"] == 1 and m_buy["side"] == "BUY" and m_buy["count"] == 2
    assert math.isclose(m_buy["vwap_price"], 103.3, rel_tol=1e-5)
    m_sell = res_cn["markers"][1]
    assert m_sell["bar_index"] == 2 and m_sell["side"] == "SELL"
    assert m_sell["orders"][0]["unadjusted_price"] is True
    assert math.isclose(m_sell["plot_price"], 105.8, rel_tol=1e-5)

    # 2. Crypto 4H bucket alignment
    df_cc = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-05-14 08:00:00", "2026-05-14 12:00:00", "2026-05-14 16:00:00"]),
            "date_str": ["2026-05-14 08:00", "2026-05-14 12:00", "2026-05-14 16:00"],
            "low": [38.5, 40.0, 41.2],
            "high": [40.2, 42.0, 43.5],
            "close": [39.8, 41.5, 43.0],
        }
    )
    cc_orders = [
        {
            "id": 410,
            "side": "BUY",
            "price": 39.135,
            "quantity": 102.21,
            "fee": 2.0,
            "capital_amount": -4001.99,
            "motive": "",
            "account_name": "币安合约",
            "trade_time": pd.Timestamp("2026-05-14 10:44:25+08:00"),
        }
    ]
    res_cc = align_orders_to_kline_bars(
        df_cc, cc_orders, bar_mode="crypto_bucket", bar_duration=pd.Timedelta(hours=4), price_digits=4
    )
    assert res_cc["summary"]["view_orders"] == 1
    assert res_cc["markers"][0]["bar_index"] == 0
    assert res_cc["by_bar"]["0"][0]["account_name"] == "币安合约"
