/**
 * GinkgoBrain 4K UHD Cryptocurrency Portfolio, Multi-Timeframe & Derivatives Controller
 */
(function () {
  "use strict";

  const STATE = {
    scope: "OPEN",
    tf: "1d",
    days: "730",
    priceScale: "log",
    showPositionLines: true,
    showHeroFearGreed: localStorage.getItem("gb_crypto_hero_fg") === "1",
    showHeroTrades: localStorage.getItem("gb_crypto_hero_trades") !== "0",
    greenUp: localStorage.getItem("gb_crypto_green_up") === "1",
    layout: "split",
    theme: localStorage.getItem("gb_theme") || "dark",
    holdings: [],
    activeSymbol: null,
    activeDetail: null,
    expandedOverlayGroup: null,
    dirSubExpanded: false,
  };

  const collator = new Intl.Collator("zh-CN", { numeric: true, sensitivity: "base" });
  let chartBoard = null;

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtUsd(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const av = Math.abs(v);
    if (av >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (av >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (av >= 1e4) return (v / 1e4).toFixed(2) + "万";
    return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtPrice(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const av = Math.abs(v);
    if (av >= 100) return v.toFixed(2);
    if (av >= 1) return v.toFixed(3);
    return v.toFixed(4);
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    return Number(v).toFixed(digits) + suffix;
  }

  function fmtSigned(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    return (v > 0 ? "+" : "") + Number(v).toFixed(digits) + suffix;
  }

  function clsSigned(v) {
    if (v === null || v === undefined || !Number.isFinite(v) || v === 0) return "txt-muted";
    if (STATE.greenUp) return v > 0 ? "txt-down" : "txt-up";
    return v > 0 ? "txt-up" : "txt-down";
  }

  function dirBadge(state, labels = { bull: "多头参考", bear: "空头参考", neutral: "中性/过渡" }) {
    if (!state || state === "warmup") return `<span class="state-badge neutral">warmup</span>`;
    let cls = "neutral";
    if (state === "bull") cls = STATE.greenUp ? "bear" : "bull";
    if (state === "bear") cls = STATE.greenUp ? "bull" : "bear";
    return `<span class="state-badge ${cls}">${esc(labels[state] || state)}</span>`;
  }

  function applyTheme(theme) {
    STATE.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", STATE.theme);
    localStorage.setItem("gb_theme", STATE.theme);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) btn.textContent = STATE.theme === "dark" ? "亮色主题" : "暗色终端";
    if (chartBoard) chartBoard.setTheme(STATE.theme);
  }

  function applyColorDir(greenUp) {
    STATE.greenUp = Boolean(greenUp);
    localStorage.setItem("gb_crypto_green_up", STATE.greenUp ? "1" : "0");
    const btn = document.getElementById("colorDirBtn");
    if (btn) {
      btn.textContent = STATE.greenUp ? "绿涨红跌" : "红涨绿跌";
      btn.classList.toggle("active", STATE.greenUp);
    }
    if (chartBoard) chartBoard.setGreenUp(STATE.greenUp);
    buildHoldingsRows(STATE.holdings);
    if (STATE.activeDetail?.has_kline) {
      updateLiveInspector(chartBoard.activeInspectIndex());
    }
  }

  // ── Top Summary & 26-Column Crypto Matrix ────────────────────────────────
  function renderPortfolioSummary(summary, counts, fearGreed, availableSymbols) {
    document.getElementById("scopeOpenBtn").textContent = `在持 OPEN (${counts.OPEN ?? 0})`;
    document.getElementById("scopeClosedBtn").textContent = `已平仓 CLOSED (${counts.CLOSED ?? 0})`;
    document.getElementById("scopeAllBtn").textContent = `全部 ALL (${counts.ALL ?? 0})`;

    document.getElementById("kpiCount").textContent = `${summary.open_securities} 币种 (${summary.kline_ready_securities} 有K线)`;
    document.getElementById("kpiMarketVal").textContent = "$" + fmtUsd(summary.total_market_value);
    document.getElementById("kpiCostVal").textContent = "$" + fmtUsd(summary.total_cost_value);

    const pnlEl = document.getElementById("kpiPnl");
    const pnl = summary.total_pnl_amount;
    const pct = summary.total_pnl_pct;
    pnlEl.className = "kpi-val " + clsSigned(pnl);
    pnlEl.textContent =
      (pnl >= 0 ? "+$" : "-$") +
      fmtUsd(Math.abs(pnl)) +
      (pct !== null ? ` (${fmtSigned(pct, 2, "%")})` : "");

    if (fearGreed) {
      document.getElementById("fgTopBadge").textContent =
        `恐慌贪婪 ${fearGreed.value}/100 (${fearGreed.classification})`;
    }

    const sel = document.getElementById("cryptoSymbolSelect");
    if (sel && availableSymbols?.length) {
      const cur = STATE.activeSymbol || "";
      sel.innerHTML =
        `<option value="">快速切换入库币种...</option>` +
        availableSymbols
          .map(
            (s) =>
              `<option value="${esc(s.symbol)}" ${s.symbol === cur ? "selected" : ""}>${esc(s.symbol)} (${s.bars_1d}d)</option>`
          )
          .join("");
    }
  }

  function buildHoldingsRows(items) {
    const tbody = document.getElementById("holdingsTbody");
    tbody.innerHTML = "";
    if (!items.length) {
      tbody.innerHTML = `<tr><td colspan="26" class="empty-cell">当前筛选条件下无加密货币持仓记录</td></tr>`;
      return;
    }

    for (const item of items) {
      const ind = item.indicators;
      const tr = document.createElement("tr");
      tr.dataset.symbol = item.symbol;
      if (item.symbol === STATE.activeSymbol) tr.classList.add("selected");

      const accLabel = item.account_names?.length ? item.account_names.join("+") : "--";
      const stratLabel = item.strategy ? ` · ${item.strategy}` : "";
      const costHtml = item.negative_cost
        ? `<span class="${clsSigned(1)}" title="做T已收回本金 ($${fmtPrice(item.avg_cost_price)})">$${fmtPrice(item.avg_cost_price)} (已回本)</span>`
        : "$" + fmtPrice(item.avg_cost_price);

      const chg = item.ticker?.change_24h_pct ?? ind?.change_pct ?? null;
      const priceHtml = `<span class="${clsSigned(chg)}">$${fmtPrice(item.latest_price)}</span> <small class="${clsSigned(chg)}">${chg !== null ? fmtSigned(chg, 2, "%") : ""}</small>`;

      const pnlHtml =
        item.pnl_amount !== null
          ? `<span class="${clsSigned(item.pnl_amount)}">${item.pnl_amount >= 0 ? "+$" : "-$"}${fmtUsd(Math.abs(item.pnl_amount))}</span>` +
            (item.pnl_pct !== null ? ` <small class="${clsSigned(item.pnl_pct)}">(${fmtSigned(item.pnl_pct, 1, "%")})</small>` : "")
          : `<span class="txt-muted">已平仓</span>`;

      const targetHtml = item.target_price
        ? `$${fmtPrice(item.target_price)} <small class="${clsSigned(item.upside_to_target_pct)}">(${fmtSigned(item.upside_to_target_pct, 1, "%")})</small>`
        : `<span class="txt-muted">--</span>`;

      let extraHtml = "";
      if (!item.has_kline || !ind) {
        extraHtml = Array(18).fill(`<td class="num txt-muted" data-value="-999999">--</td>`).join("");
      } else {
        const divTags = [
          ...ind.mom_bull_divs_20d.map((d) => `<span class="state-badge bull">▲${d}</span>`),
          ...ind.mom_bear_divs_20d.map((d) => `<span class="state-badge bear">▼${d}</span>`),
        ].join(" ");
        const donPct = Math.max(0, Math.min(100, ind.donchian_pos_pct ?? 0));

        extraHtml = `
          <td class="num ${clsSigned(ind.funding_bp)}" data-value="${ind.funding_bp ?? -9999}">
            ${ind.funding_bp !== null ? `${fmtSigned(ind.funding_bp, 2, "bp")} <small class="txt-muted">(${fmtSigned(ind.funding_ann_pct, 1, "%")})</small>` : "--"}
          </td>
          <td class="num" data-value="${ind.oi_usd ?? -9999}">${ind.oi_usd !== null ? "$" + fmtUsd(ind.oi_usd) : "--"}</td>
          <td class="num" data-value="${(ind.liq_long_usd ?? 0) - (ind.liq_short_usd ?? 0)}">
            <span style="color:#f43f5e">${fmtUsd(ind.liq_long_usd || 0)}</span> / <span style="color:#10b981">${fmtUsd(ind.liq_short_usd || 0)}</span>
          </td>
          <td class="num" data-value="${ind.top_pos_ratio ?? -9999}">${fmtNum(ind.top_pos_ratio, 2)}</td>
          <td class="num sep-right" data-value="${ind.global_acc_ratio ?? -9999}">${fmtNum(ind.global_acc_ratio, 2)} / <span class="txt-muted">${fmtNum(ind.taker_vol_ratio, 2)}</span></td>

          <td data-value="${esc(ind.long_direction)}">${dirBadge(ind.long_direction)}</td>
          <td class="num ${clsSigned(ind.close_vs_sma200_pct)}" data-value="${ind.close_vs_sma200_pct ?? -9999}">${fmtSigned(ind.close_vs_sma200_pct, 2, "%")}</td>
          <td class="num ${clsSigned(ind.drawdown100_pct)}" data-value="${ind.drawdown100_pct ?? -9999}">${fmtNum(ind.drawdown100_pct, 1, "%")}</td>
          <td class="num ${clsSigned(ind.macd_hist)}" data-value="${ind.macd_hist ?? -9999}">${fmtSigned(ind.macd_hist, 2)}</td>
          <td class="num sep-right" data-value="${ind.donchian_pos_pct ?? -9999}">
            <span class="mini-bar-wrap">
              <span class="mini-bar"><i style="inline-size:${donPct}%"></i></span>
              <span>${fmtNum(ind.donchian_pos_pct, 0, "%")}</span>
            </span>
          </td>

          <td class="num" data-value="${ind.rsi14 ?? -9999}">${fmtNum(ind.rsi14, 1)} ${divTags}</td>
          <td class="num" data-value="${ind.kdj_k ?? -9999}">${fmtNum(ind.kdj_k, 0)}/${fmtNum(ind.kdj_d, 0)}</td>
          <td class="num ${ind.is_squeeze ? "txt-info" : ""}" data-value="${ind.bb_width_rank126_pct ?? -9999}">${fmtNum(ind.bb_width_rank126_pct, 1, "%")}${ind.is_squeeze ? " Sqz" : ""}</td>
          <td class="num sep-right" data-value="${ind.natr14 ?? -9999}">${fmtNum(ind.natr14, 2, "%")} / ${fmtNum(ind.volume_ratio20, 2, "x")}</td>

          <td class="num ${ind.adx14 >= 25 ? "txt-warn" : ""}" data-value="${ind.adx14 ?? -9999}">${fmtNum(ind.adx14, 1)}</td>
          <td class="num" data-value="${(ind.plus_di ?? 0) - (ind.minus_di ?? 0)}">${fmtNum(ind.plus_di, 1)} / ${fmtNum(ind.minus_di, 1)}</td>
          <td class="num" data-value="${ind.chop14 ?? -9999}">${fmtNum(ind.chop14, 1)}</td>
          <td class="num" data-value="${ind.reg_r2_20 ?? -9999}">${fmtNum(ind.er10, 2)} / R²=${fmtNum(ind.reg_r2_20, 2)}</td>
        `;
      }

      tr.innerHTML = `
        <td class="sticky-col" data-value="${esc(item.symbol)}">
          <div class="code-cell-wrap">
            <span class="code-mono">${esc(item.symbol)}</span>
            ${!item.has_kline ? `<span class="sub-pill">无K线</span>` : ""}
          </div>
        </td>
        <td data-value="${esc(accLabel)}"><span>${esc(accLabel)}</span><small class="txt-muted">${esc(stratLabel)}</small></td>
        <td class="num" data-value="${item.quantity ?? 0}">
          ${item.quantity ? item.quantity.toLocaleString("en-US", { maximumFractionDigits: 4 }) : "0"}
          ${item.weight_pct > 0 ? `<small class="txt-muted">(${fmtNum(item.weight_pct, 1, "%")})</small>` : ""}
        </td>
        <td class="num" data-value="${item.avg_cost_price ?? -999999}">${costHtml}</td>
        <td class="num" data-value="${chg ?? -9999}">${priceHtml}</td>
        <td class="num" data-value="${item.market_value ?? 0}">$${fmtUsd(item.market_value)}</td>
        <td class="num" data-value="${item.pnl_amount ?? -999999999}">${pnlHtml}</td>
        <td class="num sep-right" data-value="${item.upside_to_target_pct ?? -9999}">${targetHtml}</td>
        ${extraHtml}
      `;

      tr.addEventListener("click", () => selectCrypto(item.symbol));
      tbody.appendChild(tr);
    }
  }

  function wireSortableHoldingsTable() {
    const table = document.getElementById("holdingsTable");
    const tbody = document.getElementById("holdingsTbody");
    const status = document.getElementById("tableSortStatus");

    function sortBy(button) {
      const th = button.closest("th");
      if (!th || tbody.rows.length <= 1) return;
      const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const header of document.getElementById("holdingsHeaderRow").cells) header.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", direction);

      const colIdx = th.cellIndex;
      const type = th.dataset.type || "text";
      const factor = direction === "ascending" ? 1 : -1;
      const decorated = [...tbody.rows].map((row) => {
        const raw = row.cells[colIdx]?.dataset.value ?? row.cells[colIdx]?.textContent.trim() ?? "";
        return { row, val: type === "number" ? Number(raw) : raw };
      });

      decorated.sort((a, b) => {
        if (type === "number") {
          return factor * ((Number.isFinite(a.val) ? a.val : -Infinity) - (Number.isFinite(b.val) ? b.val : -Infinity));
        }
        return factor * collator.compare(String(a.val), String(b.val));
      });

      for (const item of decorated) {
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(item.row, null);
        else tbody.appendChild(item.row);
      }
      status.textContent = `已按 ${button.textContent.trim()} 排序`;
    }

    table.addEventListener("command", (ev) => {
      if (ev.command === "--sort") sortBy(ev.source);
    });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
        btn.addEventListener("click", () => sortBy(btn));
      }
    }
  }

  // ── Live Tab Badges ──────────────────────────────────────────────────────
  function setTabBadge(id, text, color = "") {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.style.color = color;
  }

  function divFlag(divObj, len) {
    if (!divObj) return "";
    const minI = Math.max(0, len - 20);
    const b = (divObj.bullish || []).some((p) => p.i >= minI);
    const s = (divObj.bearish || []).some((p) => p.i >= minI);
    return b && s ? " ▲▼" : b ? " ▲" : s ? " ▼" : "";
  }

  function updateCategoryTabBadges(idx) {
    const detail = STATE.activeDetail;
    if (!detail || !detail.has_kline || idx === null) return;
    const s = detail.series;
    const m = detail.markers || {};
    const len = s.dates.length;
    if (idx < 0 || idx >= len) return;

    setTabBadge("tabVal_dir_macd", fmtSigned(s.macd_hist[idx], 2));
    setTabBadge("tabVal_dir_dd", fmtNum(s.drawdown100_pct[idx], 1, "%"));
    setTabBadge("tabVal_dir_slope", fmtSigned(s.sma200_slope20_pct[idx], 2, "%"));

    setTabBadge("tabVal_drv_funding", s.funding_bp[idx] !== null ? fmtSigned(s.funding_bp[idx], 2, "bp") : "--");
    setTabBadge("tabVal_drv_oi", s.oi_usd[idx] !== null ? "$" + fmtUsd(s.oi_usd[idx]) : "--");
    setTabBadge(
      "tabVal_drv_liq",
      s.liq_long_usd[idx] || s.liq_short_usd[idx]
        ? `${fmtUsd(s.liq_long_usd[idx] || 0)}/${fmtUsd(s.liq_short_usd[idx] || 0)}`
        : "0"
    );
    setTabBadge(
      "tabVal_drv_ratios",
      `${fmtNum(s.top_pos_ratio[idx], 2)} · FG ${s.fear_greed[idx] ?? "--"}`
    );

    setTabBadge("tabVal_mom_rsi", fmtNum(s.rsi14[idx], 1) + divFlag(m.rsi_div, len));
    setTabBadge("tabVal_mom_kdj", `${fmtNum(s.kdj_k[idx], 0)}/${fmtNum(s.kdj_d[idx], 0)}` + divFlag(m.kdj_div, len));
    setTabBadge("tabVal_mom_cci", fmtSigned(s.cci20[idx], 0) + divFlag(m.cci_div, len));
    setTabBadge("tabVal_mom_roc", fmtSigned(s.roc20[idx], 1, "%") + divFlag(m.roc_div, len));

    const rnk = s.bb_width_rank126[idx];
    setTabBadge("tabVal_vv_bwrank", rnk !== null ? (rnk * 100).toFixed(1) + "%" : "--");
    setTabBadge("tabVal_vv_natr", fmtNum(s.natr14[idx], 2, "%"));
    setTabBadge("tabVal_vv_obv", (s.obv[idx] !== null ? fmtUsd(s.obv[idx]) : "--") + divFlag(m.obv_div, len));
    setTabBadge("tabVal_vv_mfi", `${fmtNum(s.mfi14[idx], 0)} · ${fmtNum(s.volume_ratio20[idx], 1, "x")}`);

    setTabBadge("tabVal_reg_adx", fmtNum(s.adx14[idx], 1));
    setTabBadge("tabVal_reg_chop", fmtNum(s.chop14[idx], 1));
    setTabBadge("tabVal_reg_eff", `${fmtNum(s.er10[idx], 2)}/${fmtNum(s.vhf20[idx], 2)}`);
    setTabBadge("tabVal_reg_ols", `${fmtSigned(s.reg_slope20_bp[idx], 0, "bp")}·R²${fmtNum(s.reg_r2_20[idx], 2)}`);
  }

  // ── Data Fetching & Inspector Updates ────────────────────────────────────
  async function loadHoldings(forceRefresh = false) {
    const url = `/api/crypto/holdings?scope=${encodeURIComponent(STATE.scope)}&tf=${encodeURIComponent(STATE.tf)}${forceRefresh ? "&refresh=1" : ""}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) return;

    STATE.holdings = data.items || [];
    renderPortfolioSummary(data.summary, data.counts, data.fear_greed, data.available_symbols);
    buildHoldingsRows(STATE.holdings);

    const urlSym = new URLSearchParams(window.location.search).get("symbol");
    if (urlSym && !STATE.activeSymbol) {
      await selectCrypto(urlSym.trim().toUpperCase(), forceRefresh);
      return;
    }

    const hasCurrent = STATE.holdings.some((x) => x.symbol === STATE.activeSymbol);
    if (!STATE.activeSymbol || (!hasCurrent && !forceRefresh)) {
      const preferred = STATE.holdings.find((x) => x.symbol === "BTC/USDT") || STATE.holdings.find((x) => x.has_kline) || STATE.holdings[0];
      if (preferred) await selectCrypto(preferred.symbol, forceRefresh);
    } else if (STATE.activeSymbol) {
      await selectCrypto(STATE.activeSymbol, forceRefresh);
    }
  }

  async function selectCrypto(symbol, forceRefresh = false) {
    STATE.activeSymbol = symbol;
    for (const tr of document.querySelectorAll("#holdingsTbody tr")) {
      tr.classList.toggle("selected", tr.dataset.symbol === symbol);
    }
    const sel = document.getElementById("cryptoSymbolSelect");
    if (sel) sel.value = symbol;
    hideFloatingCard();

    const url = `/api/crypto/detail?symbol=${encodeURIComponent(symbol)}&tf=${encodeURIComponent(STATE.tf)}&days=${encodeURIComponent(STATE.days)}${forceRefresh ? "&refresh=1" : ""}`;
    const res = await fetch(url);
    const detail = await res.json();
    if (!res.ok) return;

    STATE.activeDetail = detail;
    updateHeroTradesBtnCount(detail);
    renderCryptoBanner(detail);
    renderHoldingSidebarCard(detail.crypto, detail.trades);

    const noKlineEl = document.getElementById("noKlineNotice");
    const gridEl = document.getElementById("chartsGrid");
    if (!detail.has_kline) {
      gridEl.hidden = true;
      noKlineEl.hidden = false;
      document.getElementById("noKlineTitle").textContent = `${detail.crypto.symbol} · 暂无 K 线数据`;
      document.getElementById("noKlineDesc").textContent = detail.message || "";
      return;
    }

    noKlineEl.hidden = true;
    gridEl.hidden = false;
    document.getElementById("lockedDayBadge").hidden = true;

    chartBoard.setData(detail);
    const latestIdx = detail.series.dates.length - 1;
    updateLiveInspector(latestIdx);
    updateCategoryTabBadges(latestIdx);
    renderInterpretations(detail.interpretations);
    renderReadingsTable(detail.latest_readings);
    renderEventsStream(detail.recent_events);
    renderQcTable(detail.qc);
  }

  function renderCryptoBanner(detail) {
    const c = detail.crypto;
    document.getElementById("activeCodePill").textContent = `BINANCE · ${c.symbol}`;
    document.getElementById("activeStockName").textContent = c.base_asset || c.symbol;
    document.getElementById("activeTfTag").textContent = `周期：${c.timeframe_label}`;
    const jp = document.getElementById("jumpPredictBtn");
    if (jp) {
      jp.href = `/predict?market=crypto&symbol=${encodeURIComponent(c.symbol)}&tf=${encodeURIComponent(c.timeframe)}`;
    }

    const tkTag = document.getElementById("activeTickerTag");
    if (c.ticker) {
      tkTag.hidden = false;
      tkTag.textContent = `24h 成交额 $${fmtUsd(c.ticker.quote_volume_24h)} · VWAP $${fmtPrice(c.ticker.vwap_24h)} · 24h 涨跌 ${fmtSigned(c.ticker.change_24h_pct, 2, "%")}`;
    } else {
      tkTag.hidden = true;
    }

    const qcEl = document.getElementById("activeQcSummary");
    if (detail.has_kline && detail.qc) {
      const q = detail.qc;
      qcEl.textContent = `预热计算 ${q.total_bars} 根 (${q.first_bar} → ${q.last_bar}) ｜ 当前视图 ${q.view_bars} 根 (${q.view_first_bar} → ${q.view_last_bar})`;
    } else {
      qcEl.textContent = "";
    }
  }

  function renderHoldingSidebarCard(cryptoObj, tradesObj) {
    const badge = document.getElementById("holdingStatusBadge");
    const body = document.getElementById("holdingDetailBody");
    const h = cryptoObj.holding;
    const tSum = tradesObj?.summary;
    const tradeSummaryHtml =
      tSum && tSum.total_orders > 0
        ? `<div class="acc-row" style="margin-block-end:6px">
             <span>历史成交：<strong>买 ${tSum.buy_orders} 笔 / 卖 ${tSum.sell_orders} 笔</strong> (视图 ${tSum.view_orders} 笔)</span>
             <span>手续费：<strong>$${fmtUsd(tSum.total_fees)}</strong></span>
           </div>`
        : "";
    if (!h) {
      badge.textContent = tSum?.total_orders ? `非在持 · ${tSum.total_orders} 笔订单` : "非在持检索币种";
      body.innerHTML =
        tradeSummaryHtml + `<p class="muted-text">当前币种不在实盘 <code>positions</code> 列表中。</p>`;
      return;
    }

    badge.textContent = `${h.status} · ${h.accounts.length} 账户`;
    const summaryHtml = `
      <div class="acc-row">
        <span>持仓数量：<strong>${(h.quantity || 0).toLocaleString("en-US", { maximumFractionDigits: 5 })}</strong> (${fmtNum(h.weight_pct, 1, "%")})</span>
        <span>市值：<strong>$${fmtUsd(h.market_value)}</strong></span>
      </div>
      <div class="acc-row">
        <span>均摊成本：<strong>${h.negative_cost ? `$${fmtPrice(h.avg_cost_price)} (已回本)` : "$" + fmtPrice(h.avg_cost_price)}</strong></span>
        <span>目标价：<strong>${h.target_price ? `$${fmtPrice(h.target_price)} (${fmtSigned(h.upside_to_target_pct, 1, "%")})` : "--"}</strong></span>
      </div>
      <div class="acc-row" style="margin-block-end:6px">
        <span>最新价：<strong>$${fmtPrice(h.latest_price)}</strong></span>
        <span>累计浮盈：<strong class="${clsSigned(h.pnl_amount)}">${h.pnl_amount !== null ? (h.pnl_amount >= 0 ? "+$" : "-$") + fmtUsd(Math.abs(h.pnl_amount)) : "--"}</strong></span>
      </div>
      ${tradeSummaryHtml}
    `;
    const accsHtml = h.accounts
      .map(
        (a) => `
        <div class="acc-item">
          <div class="acc-row">
            <strong>${esc(a.account_name)} <small class="txt-muted">(${esc(a.broker_name || "")})</small></strong>
            <span class="sub-pill">${esc(a.status)}${a.strategy ? " · " + esc(a.strategy) : ""}</span>
          </div>
          <div class="acc-row">
            <span>数量：${a.quantity ?? 0}</span>
            <span>均价：$${fmtPrice(a.cost_price)}</span>
            <span>目标：${a.target_price ? "$" + fmtPrice(a.target_price) : "--"}</span>
          </div>
          ${a.reason ? `<div class="acc-reason">${esc(a.reason)}</div>` : ""}
        </div>`
      )
      .join("");
    body.innerHTML = summaryHtml + accsHtml;
  }

  function updateLiveInspector(idx) {
    const detail = STATE.activeDetail;
    if (!detail || !detail.has_kline || idx === null) return;
    const s = detail.series;
    if (idx < 0 || idx >= s.dates.length) return;

    updateCategoryTabBadges(idx);

    const isLocked = chartBoard && chartBoard.lockedIdx !== null;
    const isLatest = idx === s.dates.length - 1;
    document.getElementById("inspectorDateBadge").textContent =
      `${s.dates[idx]}${isLocked ? " [已锁定]" : isLatest ? " [最新]" : " [光标]"}`;

    const chg = s.change_pct[idx];
    const barTrades = detail.trades?.by_bar?.[String(idx)] || [];
    const cells = [
      ["开 / 高 / 低 / 收 ($)", `${fmtPrice(s.open[idx])} / ${fmtPrice(s.high[idx])} / ${fmtPrice(s.low[idx])} / <span class="${clsSigned(chg)}">${fmtPrice(s.close[idx])} (${fmtSigned(chg, 2, "%")})</span>`, true],
    ];
    if (barTrades.length) {
      const tHtml = barTrades
        .map((o) => {
          const isBuy = o.side === "BUY";
          return `<span class="trade-side-tag ${isBuy ? "buy" : "sell"}">${isBuy ? "买" : "卖"}</span> <strong>${o.quantity} @$${fmtPrice(o.price)}</strong> <small class="txt-muted">(${esc(o.account_name)} ${esc(o.trade_time.slice(5, 16))})</small>`;
        })
        .join(" ｜ ");
      cells.push(["当期实盘成交", tHtml, true]);
    }
    cells.push(
      ["资金费率 (8h / 年化)", `<span class="${clsSigned(s.funding_bp[idx])}">${fmtSigned(s.funding_bp[idx], 2, "bp")} (${fmtSigned(s.funding_ann_pct[idx], 1, "%")})</span>`, false],
      ["未平仓量 OI ($)", s.oi_usd[idx] !== null ? "$" + fmtUsd(s.oi_usd[idx]) : "--", false],
      ["多单爆仓 / 空单爆仓", `<span style="color:#f43f5e">$${fmtUsd(s.liq_long_usd[idx] || 0)}</span> / <span style="color:#10b981">$${fmtUsd(s.liq_short_usd[idx] || 0)}</span>`, false],
      ["爆仓净不平衡度", fmtSigned(s.liq_imbalance[idx], 3), false],
      ["大户持仓比 / 账户比", `${fmtNum(s.top_pos_ratio[idx], 2)} / ${fmtNum(s.top_acc_ratio[idx], 2)}`, false],
      ["全市场人数比 / 主动比", `${fmtNum(s.global_acc_ratio[idx], 2)} / ${fmtNum(s.taker_vol_ratio[idx], 2)}`, false],
      ["恐慌贪婪 / 100周期回撤", `${s.fear_greed[idx] ?? "--"}/100 ｜ <span class="${clsSigned(s.drawdown100_pct[idx])}">${fmtNum(s.drawdown100_pct[idx], 1, "%")}</span>`, true],
      ["长均线方向 / 偏离MA200", `${dirBadge(s.long_direction[idx])} <span class="${clsSigned(s.close_vs_sma200_pct[idx])}">${fmtSigned(s.close_vs_sma200_pct[idx], 1, "%")}</span>`, false],
      ["EMA9 / EMA21", `${fmtPrice(s.ema9[idx])} / ${fmtPrice(s.ema21[idx])}`, false],
      ["SMA50 / SMA200", `${fmtPrice(s.sma50[idx])} / ${fmtPrice(s.sma200[idx])}`, false],
      ["MACD (DIF/DEA/2×H)", `${fmtNum(s.dif[idx], 2)}/${fmtNum(s.dea[idx], 2)}/<span class="${clsSigned(s.macd_hist[idx])}">${fmtSigned(s.macd_hist[idx], 2)}</span>`, false],
      ["RSI14 / KDJ (K/D)", `${fmtNum(s.rsi14[idx], 1)} / (${fmtNum(s.kdj_k[idx], 0)}/${fmtNum(s.kdj_d[idx], 0)})`, false],
      ["ROC20 / CCI20", `${fmtSigned(s.roc20[idx], 1, "%")} / ${fmtSigned(s.cci20[idx], 0)}`, false],
      ["BW 126分位 / NATR14", `${fmtNum(s.bb_width_rank126[idx] !== null ? s.bb_width_rank126[idx] * 100 : null, 1, "%")} / ${fmtNum(s.natr14[idx], 2, "%")}`, false],
      ["MFI14 / 20周期量比", `${fmtNum(s.mfi14[idx], 1)} / ${fmtNum(s.volume_ratio20[idx], 2, "x")}`, false],
      ["ADX14 (+DI/−DI)", `${fmtNum(s.adx14[idx], 1)} (${fmtNum(s.plus_di[idx], 1)}/${fmtNum(s.minus_di[idx], 1)})`, false],
      ["CHOP14 / ER10 / R²", `${fmtNum(s.chop14[idx], 1)} / ${fmtNum(s.er10[idx], 2)} / ${fmtNum(s.reg_r2_20[idx], 2)}`, false]
    );

    document.getElementById("liveInspectorGrid").innerHTML = cells
      .map(
        ([k, v, span2]) => `
        <div class="insp-cell${span2 ? " span-2" : ""}">
          <span class="insp-k">${esc(k)}</span>
          <span class="insp-v">${v}</span>
        </div>`
      )
      .join("");
  }

  function handleDayLock(idx, clientX, clientY) {
    const lockBadge = document.getElementById("lockedDayBadge");
    if (idx === null || !STATE.activeDetail?.has_kline) {
      lockBadge.hidden = true;
      hideFloatingCard();
      return;
    }
    const s = STATE.activeDetail.series;
    lockBadge.hidden = false;
    document.getElementById("lockedDayText").textContent = `已锁定 ${s.dates[idx]}`;
    if (clientX !== null && clientY !== null) showFloatingCard(idx, clientX, clientY);
  }

  function showFloatingCard(idx, clientX, clientY) {
    const card = document.getElementById("floatingOhlcvCard");
    const stage = document.getElementById("chartStage");
    const s = STATE.activeDetail.series;
    const chg = s.change_pct[idx];
    const barTrades = STATE.activeDetail.trades?.by_bar?.[String(idx)] || [];
    const tradesHtml = barTrades.length
      ? `<div class="float-trades-section">
           <div class="float-trades-title">★ 当期实盘成交 (${barTrades.length} 笔)</div>
           ${barTrades
             .map((o) => {
               const isBuy = o.side === "BUY";
               return `<div class="float-trade-row">
                 <div class="float-trade-main">
                   <span><span class="trade-side-tag ${isBuy ? "buy" : "sell"}">${isBuy ? "买入" : "卖出"}</span> <strong>${o.quantity}</strong></span>
                   <strong>$${fmtPrice(o.price)}</strong>
                 </div>
                 <div class="float-trade-sub">
                   <span>${esc(o.account_name)} · ${esc(o.trade_time.slice(5))}</span>
                   <span>$${fmtUsd(o.amount)}${o.fee ? ` (费$${fmtNum(o.fee, 2)})` : ""}</span>
                 </div>
                 ${o.motive ? `<div class="float-trade-sub"><span>备注：${esc(o.motive)}</span></div>` : ""}
               </div>`;
             })
             .join("")}
         </div>`
      : "";

    document.getElementById("floatCardDate").textContent = `${STATE.activeSymbol} · ${s.dates[idx]}`;
    document.getElementById("floatCardBody").innerHTML = `
      <div class="float-kv"><span>开 / 收</span><strong>$${fmtPrice(s.open[idx])} / <span class="${clsSigned(chg)}">$${fmtPrice(s.close[idx])}</span></strong></div>
      <div class="float-kv"><span>高 / 低</span><strong>$${fmtPrice(s.high[idx])} / $${fmtPrice(s.low[idx])}</strong></div>
      <div class="float-kv"><span>周期涨跌</span><strong class="${clsSigned(chg)}">${fmtSigned(chg, 2, "%")}</strong></div>
      <div class="float-kv"><span>资金费率</span><strong>${fmtSigned(s.funding_bp[idx], 2, "bp")} (${fmtSigned(s.funding_ann_pct[idx], 1, "%")})</strong></div>
      <div class="float-kv"><span>未平仓 OI</span><strong>${s.oi_usd[idx] !== null ? "$" + fmtUsd(s.oi_usd[idx]) : "--"}</strong></div>
      <div class="float-kv"><span>恐慌贪婪</span><strong>${s.fear_greed[idx] !== null ? `${s.fear_greed[idx]} / 100` : "--"}</strong></div>
      <div class="float-kv"><span>多/空爆仓</span><strong>$${fmtUsd(s.liq_long_usd[idx] || 0)} / $${fmtUsd(s.liq_short_usd[idx] || 0)}</strong></div>
      <div class="float-kv"><span>ADX14 / RSI14</span><strong>${fmtNum(s.adx14[idx], 1)} / ${fmtNum(s.rsi14[idx], 1)}</strong></div>
      ${tradesHtml}
    `;
    card.hidden = false;
    const stRect = stage.getBoundingClientRect();
    let left = clientX - stRect.left + 16;
    let top = clientY - stRect.top - 60;
    if (left + 305 > stRect.width) left = clientX - stRect.left - 310;
    card.style.insetInlineStart = `${Math.max(8, Math.min(stRect.width - 305, left))}px`;
    card.style.insetBlockStart = `${Math.max(44, Math.min(stRect.height - 230, top))}px`;
  }

  function hideFloatingCard() {
    document.getElementById("floatingOhlcvCard").hidden = true;
  }

  // ── Full-Region Overlay "并排全看" & Close ────────────────────────────────
  function openSecondaryOverlay(group, cardId) {
    const secStack = document.getElementById("secondaryCategoriesGrid");
    if (!secStack) return;
    if (STATE.expandedOverlayGroup && STATE.expandedOverlayGroup !== group) {
      chartBoard.setGroupStack(STATE.expandedOverlayGroup, false);
    }
    STATE.expandedOverlayGroup = group;
    secStack.classList.add("has-overlay-expanded");
    for (const card of secStack.querySelectorAll(".category-card")) {
      const isTarget = card.id === cardId;
      card.classList.toggle("is-overlay-expanded", isTarget);
      const expBtn = card.querySelector("[data-overlay-expand]");
      const clsBtn = card.querySelector("[data-overlay-close]");
      if (expBtn) expBtn.hidden = isTarget;
      if (clsBtn) clsBtn.hidden = !isTarget;
    }
    chartBoard.setGroupStack(group, true);
    requestAnimationFrame(() => chartBoard.resizeAndDraw());
  }

  function closeSecondaryOverlay() {
    const secStack = document.getElementById("secondaryCategoriesGrid");
    const prev = STATE.expandedOverlayGroup;
    STATE.expandedOverlayGroup = null;
    if (secStack) {
      secStack.classList.remove("has-overlay-expanded");
      for (const card of secStack.querySelectorAll(".category-card")) {
        card.classList.remove("is-overlay-expanded");
        const expBtn = card.querySelector("[data-overlay-expand]");
        const clsBtn = card.querySelector("[data-overlay-close]");
        if (expBtn) expBtn.hidden = false;
        if (clsBtn) clsBtn.hidden = true;
      }
    }
    if (prev) {
      chartBoard.setGroupStack(prev, false);
      requestAnimationFrame(() => chartBoard.resizeAndDraw());
    }
  }

  function setDirSubExpanded(flag) {
    STATE.dirSubExpanded = Boolean(flag);
    const sec = document.getElementById("directionSubSection");
    const btn = document.querySelector('[data-dir-expand="dirSub"]');
    if (sec) sec.classList.toggle("is-dir-expanded", STATE.dirSubExpanded);
    if (btn) {
      btn.classList.toggle("active", STATE.dirSubExpanded);
      btn.textContent = STATE.dirSubExpanded ? "✕ 关闭并排全看" : "并排全看";
    }
    chartBoard.setGroupStack("dirSub", STATE.dirSubExpanded);
    requestAnimationFrame(() => chartBoard.resizeAndDraw());
  }

  function activateCategoryTab(group, tabKey) {
    if (group === "dirSub" && STATE.dirSubExpanded) setDirSubExpanded(false);
    else if (STATE.expandedOverlayGroup === group) closeSecondaryOverlay();

    const strip = document.querySelector(`.cat-tabs[data-cat-group="${group}"]`);
    if (strip) {
      for (const btn of strip.querySelectorAll(".cat-tab")) {
        const active = btn.dataset.panelTarget === tabKey;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      }
    }
    chartBoard.setGroupTab(group, tabKey);
  }

  function mdToHtml(md) {
    if (!md) return "";
    const lines = md.split("\n").map((l) => l.trim()).filter(Boolean);
    let title = "";
    const bullets = [];
    for (const line of lines) {
      if (line.startsWith("**") && line.endsWith("**") && !title) {
        title = esc(line.slice(2, -2));
      } else if (line.startsWith("- ")) {
        bullets.push(`<li>${esc(line.slice(2)).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")}</li>`);
      }
    }
    return `<div class="interp-block">${title ? `<h4>${title}</h4>` : ""}<ul>${bullets.join("")}</ul></div>`;
  }

  function renderInterpretations(interps) {
    const order = ["derivatives", "direction", "donchian", "regime", "momentum", "volatility", "volume"];
    document.getElementById("tabInterp").innerHTML =
      order.map((k) => mdToHtml(interps?.[k])).join("") +
      `<p class="muted-text" style="font-size:12px">*所有技术与衍生品阈值仅作市场状态与拥挤度观察，不构成独立自动交易信号。</p>`;
  }

  function renderReadingsTable(rows) {
    document.getElementById("tabReadings").innerHTML = `
      <table class="readings-mini-table">
        <thead><tr><th>层级</th><th>指标</th><th>最新读数</th><th>观察口径</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr>
              <td><span class="sub-pill">${esc(r.layer)}</span></td>
              <td><strong>${esc(r.metric)}</strong></td>
              <td class="val">${esc(r.value)}</td>
              <td class="txt-muted">${esc(r.note)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderEventsStream(events) {
    const host = document.getElementById("tabEvents");
    if (!events?.length) {
      host.innerHTML = `<p class="muted-text">近期 K 线窗口内暂无新确认的因果背离或状态切换起点。</p>`;
      return;
    }
    host.innerHTML = "";
    for (const ev of events) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "event-item";
      const cls = ev.tone === "bull" ? "bull" : ev.tone === "bear" ? "bear" : ev.tone === "warn" ? "vol-trend" : ev.tone === "info" ? "vol-range" : "neutral";
      btn.innerHTML = `<span class="state-badge ${cls}">${esc(ev.title)}</span><span class="code-mono">${esc(ev.date)}</span>`;
      btn.addEventListener("click", () => {
        if (ev.title.startsWith("RSI")) activateCategoryTab("momentum", "mom_rsi");
        else if (ev.title.startsWith("KDJ")) activateCategoryTab("momentum", "mom_kdj");
        else if (ev.title.startsWith("CCI")) activateCategoryTab("momentum", "mom_cci");
        else if (ev.title.startsWith("ROC")) activateCategoryTab("momentum", "mom_roc");
        else if (ev.title.startsWith("OBV")) activateCategoryTab("volVolume", "vv_obv");
        else if (ev.title.startsWith("MFI")) activateCategoryTab("volVolume", "vv_mfi");
        else if (ev.title.includes("Squeeze") || ev.title.includes("波动")) activateCategoryTab("volVolume", "vv_bwrank");
        chartBoard.lockDay(ev.index);
      });
      host.appendChild(btn);
    }
  }

  function renderQcTable(qc) {
    const pairs = [
      ["交易对", qc.symbol],
      ["K线周期", qc.timeframe_label],
      ["计算序列首根", qc.first_bar],
      ["计算序列最新", qc.last_bar],
      ["预热计算 K 线数", `${qc.total_bars} 根`],
      ["当前视图展示", `${qc.view_first_bar} → ${qc.view_last_bar} (${qc.view_bars} 根)`],
      ["永续资金费率覆盖", qc.has_funding ? "已对齐" : "无"],
      ["未平仓量 OI 覆盖", qc.has_oi ? "已对齐" : "无"],
      ["强平爆仓数据覆盖", qc.has_liquidation ? "已对齐" : "无"],
      ["多空持仓人数比覆盖", qc.has_ratios ? "已对齐" : "无"],
    ];
    document.getElementById("tabQc").innerHTML = `
      <table class="readings-mini-table">
        <tbody>${pairs.map(([k, v]) => `<tr><td class="txt-muted">${esc(k)}</td><td class="val">${esc(v)}</td></tr>`).join("")}</tbody>
      </table>`;
  }

  function applyHeroFearGreed(flag) {
    STATE.showHeroFearGreed = Boolean(flag);
    localStorage.setItem("gb_crypto_hero_fg", STATE.showHeroFearGreed ? "1" : "0");
    const fgBtn = document.getElementById("toggleHeroFgBtn");
    if (fgBtn) {
      fgBtn.classList.toggle("active", STATE.showHeroFearGreed);
      fgBtn.setAttribute("aria-pressed", String(STATE.showHeroFearGreed));
    }
    if (chartBoard) {
      chartBoard.setShowHeroFearGreed(STATE.showHeroFearGreed);
    }
  }

  function applyHeroTrades(flag) {
    STATE.showHeroTrades = Boolean(flag);
    localStorage.setItem("gb_crypto_hero_trades", STATE.showHeroTrades ? "1" : "0");
    const trBtn = document.getElementById("toggleHeroTradesBtn");
    if (trBtn) {
      trBtn.classList.toggle("active", STATE.showHeroTrades);
      trBtn.setAttribute("aria-pressed", String(STATE.showHeroTrades));
    }
    if (chartBoard) {
      chartBoard.setShowHeroTrades(STATE.showHeroTrades);
    }
  }

  function updateHeroTradesBtnCount(detail) {
    const lbl = document.getElementById("heroTradesBtnLabel");
    const btn = document.getElementById("toggleHeroTradesBtn");
    if (!lbl || !btn) return;
    const tSum = detail?.trades?.summary;
    if (!tSum) {
      lbl.textContent = "买卖记录";
      return;
    }
    const cntTxt =
      tSum.total_orders === 0
        ? "0"
        : tSum.view_orders === tSum.total_orders
          ? `${tSum.view_orders}`
          : `${tSum.view_orders}/${tSum.total_orders}`;
    lbl.textContent = `买卖记录 (${cntTxt})`;
    btn.title = `现货/合约订单：累计买 ${tSum.buy_orders} 笔 / 卖 ${tSum.sell_orders} 笔（当前视图 ${tSum.view_orders} 笔），点击在主 K 线图中显示或隐藏 B/S 标记`;
  }

  function wireControls() {
    const trBtn = document.getElementById("toggleHeroTradesBtn");
    if (trBtn) {
      trBtn.addEventListener("click", () => {
        applyHeroTrades(!STATE.showHeroTrades);
      });
    }

    const fgBtn = document.getElementById("toggleHeroFgBtn");
    if (fgBtn) {
      fgBtn.addEventListener("click", () => {
        applyHeroFearGreed(!STATE.showHeroFearGreed);
      });
    }

    for (const btn of document.querySelectorAll("[data-kline-overlay]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-kline-overlay]")) {
          const act = b === btn;
          b.classList.toggle("active", act);
          b.setAttribute("aria-selected", String(act));
        }
        chartBoard.setKlineOverlay(btn.dataset.klineOverlay);
      });
    }

    for (const strip of document.querySelectorAll(".cat-tabs[data-cat-group]")) {
      const group = strip.dataset.catGroup;
      for (const btn of strip.querySelectorAll("[data-panel-target]")) {
        btn.addEventListener("click", () => activateCategoryTab(group, btn.dataset.panelTarget));
      }
    }

    for (const btn of document.querySelectorAll("[data-overlay-expand]")) {
      btn.addEventListener("click", () => openSecondaryOverlay(btn.dataset.overlayExpand, btn.dataset.cardId));
    }
    for (const btn of document.querySelectorAll("[data-overlay-close]")) {
      btn.addEventListener("click", () => closeSecondaryOverlay());
    }

    const dirExpBtn = document.querySelector('[data-dir-expand="dirSub"]');
    if (dirExpBtn) dirExpBtn.addEventListener("click", () => setDirSubExpanded(!STATE.dirSubExpanded));

    for (const btn of document.querySelectorAll("[data-collapse-target]")) {
      btn.addEventListener("click", () => {
        const t = document.getElementById(btn.dataset.collapseTarget);
        if (!t) return;
        t.hidden = !t.hidden;
        btn.textContent = t.hidden ? "展开" : "收起";
      });
    }

    for (const btn of document.querySelectorAll("[data-scope]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-scope]")) b.classList.toggle("active", b === btn);
        STATE.scope = btn.dataset.scope;
        loadHoldings(false);
      });
    }

    // Timeframe switch (1d / 4h / 1h) with sensible default span
    for (const btn of document.querySelectorAll("[data-tf]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-tf]")) b.classList.toggle("active", b === btn);
        STATE.tf = btn.dataset.tf;
        const recommendedDays = STATE.tf === "1h" ? "30" : STATE.tf === "4h" ? "180" : "730";
        STATE.days = recommendedDays;
        for (const dBtn of document.querySelectorAll("[data-days]")) {
          dBtn.classList.toggle("active", dBtn.dataset.days === STATE.days);
        }
        loadHoldings(false);
      });
    }

    for (const btn of document.querySelectorAll("[data-days]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-days]")) b.classList.toggle("active", b === btn);
        STATE.days = btn.dataset.days;
        if (STATE.activeSymbol) selectCrypto(STATE.activeSymbol, false);
      });
    }

    for (const btn of document.querySelectorAll("[data-scale]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-scale]")) b.classList.toggle("active", b === btn);
        STATE.priceScale = btn.dataset.scale;
        chartBoard.setPriceScale(STATE.priceScale);
      });
    }

    for (const btn of document.querySelectorAll("[data-layout]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-layout]")) b.classList.toggle("active", b === btn);
        STATE.layout = btn.dataset.layout;
        document.getElementById("workspace").dataset.layout = STATE.layout;
        requestAnimationFrame(() => chartBoard.resizeAndDraw());
      });
    }

    document.getElementById("cryptoSymbolSelect").addEventListener("change", (e) => {
      if (e.target.value) selectCrypto(e.target.value, false);
    });

    const posBtn = document.getElementById("togglePosLinesBtn");
    posBtn.addEventListener("click", () => {
      STATE.showPositionLines = !STATE.showPositionLines;
      posBtn.classList.toggle("active", STATE.showPositionLines);
      chartBoard.setShowPositionLines(STATE.showPositionLines);
    });

    document.getElementById("colorDirBtn").addEventListener("click", () => {
      applyColorDir(!STATE.greenUp);
    });

    const matBtn = document.getElementById("toggleMatrixBtn");
    const matSec = document.getElementById("matrixSection");
    matBtn.addEventListener("click", () => {
      const col = matSec.classList.toggle("collapsed");
      matBtn.textContent = col ? "展开持仓表" : "折叠持仓表";
      matBtn.classList.toggle("active", col);
      requestAnimationFrame(() => chartBoard.resizeAndDraw());
    });

    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      applyTheme(STATE.theme === "dark" ? "light" : "dark");
    });

    document.getElementById("refreshBtn").addEventListener("click", () => loadHoldings(true));
    document.getElementById("resetZoomBtn").addEventListener("click", () => chartBoard.resetZoom());
    document.getElementById("unlockDayBtn").addEventListener("click", () => chartBoard.lockDay(null));
    document.getElementById("closeFloatCardBtn").addEventListener("click", () => chartBoard.lockDay(null));

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (STATE.expandedOverlayGroup) closeSecondaryOverlay();
        else if (STATE.dirSubExpanded) setDirSubExpanded(false);
        else if (chartBoard.lockedIdx !== null) chartBoard.lockDay(null);
      }
    });

    for (const tab of document.querySelectorAll(".side-tab")) {
      tab.addEventListener("click", () => {
        const key = tab.dataset.tab;
        for (const t of document.querySelectorAll(".side-tab")) {
          const act = t === tab;
          t.classList.toggle("active", act);
          t.setAttribute("aria-selected", String(act));
        }
        document.getElementById("tabInterp").hidden = key !== "interp";
        document.getElementById("tabReadings").hidden = key !== "readings";
        document.getElementById("tabEvents").hidden = key !== "events";
        document.getElementById("tabQc").hidden = key !== "qc";
      });
    }
  }

  function init() {
    chartBoard = new window.CryptoChartBoard({
      onCursorChange: (idx) => updateLiveInspector(idx),
      onDayLock: (idx, cx, cy) => handleDayLock(idx, cx, cy),
    });
    applyTheme(STATE.theme);
    applyColorDir(STATE.greenUp);
    applyHeroFearGreed(STATE.showHeroFearGreed);
    applyHeroTrades(STATE.showHeroTrades);
    wireSortableHoldingsTable();
    wireControls();
    loadHoldings(false);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
