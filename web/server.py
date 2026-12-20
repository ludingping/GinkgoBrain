"""Async HTTP server (aiohttp) for the GinkgoBrain 4K Multi-Market Research Portal."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any


from aiohttp import web

from web.crypto_service import (
    clear_crypto_caches,
    get_crypto_detail_payload,
    get_crypto_holdings_payload,
    get_portal_overview_payload,
    list_available_crypto_symbols,
)
from web.kronos_lgbm_service import (
    KronosClient,
    get_prediction_job,
    run_kronos_lgbm_pipeline,
    start_prediction_job,
)
from web.service import (
    _fetch_raw_ashare_positions,
    aggregate_holdings,
    clear_caches,
    get_holdings_payload,
    get_stock_detail_payload,
    search_securities,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _json_response(payload: Any, status: int = 200) -> web.Response:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    resp = web.Response(
        body=body,
        status=status,
        content_type="application/json",
        charset="utf-8",
    )
    resp.enable_compression()
    return resp


def _html_file(filename: str) -> web.FileResponse:
    return web.FileResponse(
        STATIC_DIR / filename,
        headers={"Cache-Control": "no-cache"},
    )


async def handle_health(_request: web.Request) -> web.Response:
    return _json_response({"status": "ok", "app": "ginkgobrain-research-portal-4k"})


async def handle_overview(_request: web.Request) -> web.Response:
    try:
        payload = await asyncio.to_thread(get_portal_overview_payload)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


# ── A-Share (CNStock) API Handlers ───────────────────────────────────────────
async def handle_holdings(request: web.Request) -> web.Response:
    scope = request.query.get("scope", "OPEN").upper()
    if scope not in {"OPEN", "CLOSED", "ALL"}:
        return _json_response({"error": f"invalid scope: {scope}"}, status=400)
    force_refresh = request.query.get("refresh") in {"1", "true", "yes"}
    try:
        if force_refresh:
            clear_caches()
        payload = await asyncio.to_thread(get_holdings_payload, scope, force_refresh)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_stock_detail(request: web.Request) -> web.Response:
    code = request.match_info.get("code", "").strip()
    if not code:
        return _json_response({"error": "missing stock code"}, status=400)

    years_param = request.query.get("years", "2").strip().lower()
    years: float | None
    if years_param in {"0", "all", "max", "full"}:
        years = None
    else:
        try:
            years = float(years_param)
        except ValueError:
            return _json_response({"error": f"invalid years parameter: {years_param}"}, status=400)

    force_refresh = request.query.get("refresh") in {"1", "true", "yes"}
    try:
        payload = await asyncio.to_thread(get_stock_detail_payload, code, years, force_refresh)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_search(request: web.Request) -> web.Response:
    q = request.query.get("q", "").strip()
    limit_raw = request.query.get("limit", "20")
    try:
        limit = int(limit_raw)
    except ValueError:
        limit = 20
    try:
        items = await asyncio.to_thread(search_securities, q, limit)
        return _json_response({"query": q, "items": items})
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


# ── Cryptocurrency API Handlers ──────────────────────────────────────────────
async def handle_crypto_holdings(request: web.Request) -> web.Response:
    scope = request.query.get("scope", "OPEN").upper()
    if scope not in {"OPEN", "CLOSED", "ALL"}:
        return _json_response({"error": f"invalid scope: {scope}"}, status=400)
    tf = request.query.get("tf", "1d").strip().lower()
    if tf not in {"1d", "4h", "1h"}:
        return _json_response({"error": f"invalid timeframe: {tf}"}, status=400)
    force_refresh = request.query.get("refresh") in {"1", "true", "yes"}
    try:
        if force_refresh:
            clear_crypto_caches()
        payload = await asyncio.to_thread(get_crypto_holdings_payload, scope, tf, force_refresh)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_crypto_detail(request: web.Request) -> web.Response:
    symbol = request.query.get("symbol", "").strip()
    if not symbol:
        return _json_response({"error": "missing symbol query parameter"}, status=400)
    tf = request.query.get("tf", "1d").strip().lower()
    if tf not in {"1d", "4h", "1h"}:
        return _json_response({"error": f"invalid timeframe: {tf}"}, status=400)

    days_param = request.query.get("days", "").strip().lower()
    days: int | None
    if not days_param:
        days = None
    elif days_param in {"0", "all", "max"}:
        days = 0
    else:
        try:
            days = int(days_param)
        except ValueError:
            return _json_response({"error": f"invalid days parameter: {days_param}"}, status=400)

    force_refresh = request.query.get("refresh") in {"1", "true", "yes"}
    try:
        payload = await asyncio.to_thread(get_crypto_detail_payload, symbol, tf, days, force_refresh)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_crypto_symbols(_request: web.Request) -> web.Response:
    try:
        items = await asyncio.to_thread(list_available_crypto_symbols)
        return _json_response({"items": items})
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_refresh(_request: web.Request) -> web.Response:
    clear_caches()
    clear_crypto_caches()
    return _json_response({"status": "cleared"})


# ── Kronos Feature Extractor + LightGBM Hybrid Forecast API Handlers ─────────
async def handle_kronos_status(request: web.Request) -> web.Response:
    kronos_url = request.query.get("url", "").strip() or None
    client = KronosClient(base_url=kronos_url)
    st = await asyncio.to_thread(client.get_status)
    return _json_response(st)


async def handle_kronos_load_model(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return _json_response({"error": "invalid JSON payload"}, status=400)
    model_key = str(body.get("model_key", "kronos-base")).strip()
    device = str(body.get("device", "cuda:0")).strip()
    kronos_url = str(body.get("kronos_url", "")).strip() or None
    try:
        client = KronosClient(base_url=kronos_url)
        await asyncio.to_thread(client.load_model, model_key, device)
        st = await asyncio.to_thread(client.get_status)
        return _json_response(st)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


def _load_forecast_targets() -> dict[str, Any]:
    raw_cn = _fetch_raw_ashare_positions()
    agg_cn = aggregate_holdings(raw_cn, scope="ALL", include_indicators=False)
    cn_items = [
        {
            "symbol": it["security_code"],
            "name": it["security_name"],
            "status": it["status"],
        }
        for it in agg_cn.get("items", [])
    ]
    cc_syms = list_available_crypto_symbols()
    return {
        "cnstock": cn_items,
        "crypto": cc_syms,
    }


async def handle_kronos_targets(_request: web.Request) -> web.Response:
    try:
        payload = await asyncio.to_thread(_load_forecast_targets)
        return _json_response(payload)
    except Exception as exc:
        return _json_response({"error": str(exc)}, status=500)


async def handle_kronos_predict(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return _json_response({"error": "invalid JSON payload"}, status=400)

    market = str(body.get("market", "cnstock")).strip().lower()
    if market not in {"cnstock", "crypto"}:
        return _json_response({"error": f"invalid market: {market}"}, status=400)
    symbol = str(body.get("symbol", "")).strip()
    if not symbol:
        return _json_response({"error": "missing symbol"}, status=400)

    params = {
        "market": market,
        "symbol": symbol,
        "timeframe": str(body.get("timeframe", "1d")).strip().lower(),
        "horizon": int(body.get("horizon", 5)),
        "window_bars": int(body.get("window_bars", 200)),
        "lookback": int(body.get("lookback", 240)),
        "model_key": str(body.get("model_key", "kronos-base")).strip(),
        "sample_count": int(body.get("sample_count", 2)),
        "temperature": float(body.get("temperature", 0.6)),
        "force_reextract": bool(body.get("force_reextract", False)),
        "kronos_url": str(body.get("kronos_url", "")).strip() or None,
    }

    if bool(body.get("sync", False)):
        try:
            res = await asyncio.to_thread(run_kronos_lgbm_pipeline, **params)
            return _json_response({"status": "done", "result": res})
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)

    job_info = start_prediction_job(params)
    return _json_response(job_info, status=202)


async def handle_kronos_job_status(request: web.Request) -> web.Response:
    job_id = request.match_info.get("job_id", "").strip()
    job = get_prediction_job(job_id)
    if not job:
        return _json_response({"error": f"job not found: {job_id}"}, status=404)
    return _json_response(job)


# ── HTML Page Routes ─────────────────────────────────────────────────────────
async def handle_home_page(_request: web.Request) -> web.FileResponse:
    return _html_file("home.html")


async def handle_cnstock_page(_request: web.Request) -> web.FileResponse:
    return _html_file("index.html")


async def handle_crypto_page(_request: web.Request) -> web.FileResponse:
    return _html_file("crypto.html")


async def handle_predict_page(_request: web.Request) -> web.FileResponse:
    return _html_file("predict.html")


def create_app() -> web.Application:
    app = web.Application()
    # Pages
    app.router.add_get("/", handle_home_page)
    app.router.add_get("/cnstock", handle_cnstock_page)
    app.router.add_get("/crypto", handle_crypto_page)
    app.router.add_get("/predict", handle_predict_page)
    # Shared APIs
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/overview", handle_overview)
    app.router.add_post("/api/refresh", handle_refresh)
    # A-share APIs
    app.router.add_get("/api/holdings", handle_holdings)
    app.router.add_get("/api/stock/{code}", handle_stock_detail)
    app.router.add_get("/api/search", handle_search)
    # Crypto APIs
    app.router.add_get("/api/crypto/holdings", handle_crypto_holdings)
    app.router.add_get("/api/crypto/detail", handle_crypto_detail)
    app.router.add_get("/api/crypto/symbols", handle_crypto_symbols)
    # Kronos + LightGBM Hybrid Forecast APIs
    app.router.add_get("/api/kronos/status", handle_kronos_status)
    app.router.add_post("/api/kronos/load-model", handle_kronos_load_model)
    app.router.add_get("/api/kronos/targets", handle_kronos_targets)
    app.router.add_post("/api/kronos/predict", handle_kronos_predict)
    app.router.add_get("/api/kronos/jobs/{job_id}", handle_kronos_job_status)

    if STATIC_DIR.is_dir():
        app.router.add_static("/static/", path=STATIC_DIR, name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="GinkgoBrain 4K Multi-Market Indicator Research Portal")
    parser.add_argument(
        "--host",
        default=os.environ.get("WEB_HOST", "0.0.0.0"),
        help="Bind host (default: 0.0.0.0 for localhost + LAN access)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("WEB_PORT", "8050")),
        help="Bind port (default: 8050)",
    )
    args = parser.parse_args()
    app = create_app()
    print(
        f"Starting GinkgoBrain 4K Research Portal on http://{args.host}:{args.port}",
        file=sys.stderr,
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
