/**
 * GinkgoBrain 4K UHD Categorized Portfolio & Regime Dashboard Controller (v2)
 */
(function () {
  "use strict";

  const STATE = {
    scope: "OPEN",
    years: "2",
    priceScale: "log",
    showPositionLines: true,
    showHeroTrades: localStorage.getItem("gb_cn_hero_trades") !== "0",
    layout: "split",
    theme: localStorage.getItem("gb_theme") || "dark",
    holdings: [],
    activeCode: null,
    activeDetail: null,
    expandedOverlayGroup: null,
    dirSubExpanded: false,
  };

  const collator = new Intl.Collator("zh-CN", { numeric: true, sensitivity: "base" });
  let chartBoard = null;
  let searchTimer = null;

  // ── Formatting Helpers ───────────────────────────────────────────────────
  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtMoney(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const av = Math.abs(v);
    if (av >= 1e8) return (v / 1e8).toFixed(2) + "亿";
    if (av >= 1e4) return (v / 1e4).toFixed(2) + "万";
    return v.toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    return Number(v).toFixed(digits) + suffix;
  }

  function fmtSigned(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const sign = v > 0 ? "+" : "";
    return sign + Number(v).toFixed(digits) + suffix;
  }

  function clsSigned(v) {
    if (v === null || v === undefined || !Number.isFinite(v) || v === 0) return "txt-muted";
    return v > 0 ? "txt-up" : "txt-down";
  }

  function dirBadge(state, labels = { bull: "牛市参考", bear: "熊市参考", neutral: "中性/过渡" }) {
    if (!state || state === "warmup") return `<span class="state-badge neutral">warmup</span>`;
    const cls = state === "bull" ? "bull" : state === "bear" ? "bear" : "neutral";
    return `<span class="state-badge ${cls}">${esc(labels[state] || state)}</span>`;
  }

  function volBadge(state, isSqueeze) {
    if (isSqueeze || state === "range") {
      return `<span class="state-badge vol-range">压缩 Squeeze</span>`;
    }
    if (state === "trend") {
      return `<span class="state-badge vol-trend">趋势扩张</span>`;
    }
    return `<span class="state-badge neutral">过渡</span>`;
  }

  function applyTheme(theme) {
    STATE.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", STATE.theme);
    localStorage.setItem("gb_theme", STATE.theme);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) btn.textContent = STATE.theme === "dark" ? "亮色主题" : "暗色终端";
    if (chartBoard) chartBoard.setTheme(STATE.theme);
  }

  // ── Top 28-Column Holdings Matrix ────────────────────────────────────────
  function renderPortfolioSummary(summary, counts) {
    document.getElementById("scopeOpenBtn").textContent = `在持 OPEN (${counts.OPEN ?? 0})`;
    document.getElementById("scopeClosedBtn").textContent = `已平仓 CLOSED (${counts.CLOSED ?? 0})`;
    document.getElementById("scopeAllBtn").textContent = `全部 ALL (${counts.ALL ?? 0})`;

    document.getElementById("kpiCount").textContent = `${summary.open_securities} 只 (${summary.kline_ready_securities} 有日线)`;
    document.getElementById("kpiMarketVal").textContent = "¥" + fmtMoney(summary.total_market_value);
    document.getElementById("kpiCostVal").textContent = "¥" + fmtMoney(summary.total_cost_value);

    const pnlEl = document.getElementById("kpiPnl");
    const pnl = summary.total_pnl_amount;
    const pct = summary.total_pnl_pct;
    pnlEl.className = "kpi-val " + clsSigned(pnl);
    pnlEl.textContent =
      (pnl >= 0 ? "+¥" : "-¥") +
      fmtMoney(Math.abs(pnl)) +
      (pct !== null ? ` (${fmtSigned(pct, 2, "%")})` : "");
  }

  function buildHoldingsRows(items) {
    const tbody = document.getElementById("holdingsTbody");
    tbody.innerHTML = "";
    if (!items.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="28" class="empty-cell">当前筛选条件下无 A 股持仓记录</td>`;
      tbody.appendChild(tr);
      return;
    }

    for (const item of items) {
      const ind = item.indicators;
      const tr = document.createElement("tr");
      tr.dataset.code = item.security_code;
      if (item.security_code === STATE.activeCode) tr.classList.add("selected");

      const accLabel = item.account_names?.length
        ? item.account_names.join("+") + (item.account_names.length > 1 ? `(${item.account_names.length})` : "")
        : "--";
      const stratLabel = item.strategy ? ` · ${item.strategy}` : "";

      const costHtml = item.negative_cost
        ? `<span class="txt-up" title="历史做T已收回全部本金 (${fmtNum(item.avg_cost_price, 3)})">${fmtNum(item.avg_cost_price, 2)} (已回本)</span>`
        : fmtNum(item.avg_cost_price, 3);

      const chg = ind?.change_pct ?? item.snapshot?.change_pct ?? null;
      const priceHtml = `<span class="${clsSigned(chg)}">${fmtNum(item.latest_price, 3)}</span> <small class="${clsSigned(chg)}">${chg !== null ? fmtSigned(chg, 2, "%") : ""}</small>`;

      const pnlHtml =
        item.pnl_amount !== null
          ? `<span class="${clsSigned(item.pnl_amount)}">${item.pnl_amount >= 0 ? "+" : ""}${fmtMoney(item.pnl_amount)}</span>` +
            (item.pnl_pct !== null ? ` <small class="${clsSigned(item.pnl_pct)}">(${fmtSigned(item.pnl_pct, 1, "%")})</small>` : "")
          : `<span class="txt-muted">已平仓</span>`;

      const targetHtml = item.target_price
        ? `${fmtNum(item.target_price, 2)} <small class="${clsSigned(item.upside_to_target_pct)}">(${fmtSigned(item.upside_to_target_pct, 1, "%")})</small>`
        : `<span class="txt-muted">--</span>`;

      let indicatorCellsHtml = "";
      if (!item.has_kline || !ind) {
        indicatorCellsHtml = `
          <td data-value="zzz"><span class="sub-pill">ETF · 无日线</span></td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted sep-right" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted sep-right" data-value="-999999">--</td>
          <td class="txt-muted" data-value="zzz">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted sep-right" data-value="-999999">--</td>
          <td class="txt-muted" data-value="zzz">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted sep-right" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
          <td class="num txt-muted" data-value="-999999">--</td>
        `;
      } else {
        const adxCls = ind.adx14 >= 40 ? "txt-up" : ind.adx14 >= 25 ? "txt-warn" : "txt-muted";
        const chopCls = ind.chop14 < 38.2 ? "txt-info" : ind.chop14 > 61.8 ? "txt-warn" : "";
        const rsiCls = ind.rsi14 >= 70 ? "txt-up" : ind.rsi14 <= 30 ? "txt-down" : "";
        const momDivTags = [
          ...ind.mom_bull_divs_20d.map((d) => `<span class="state-badge bull" title="近20日确认底背离">▲${d}</span>`),
          ...ind.mom_bear_divs_20d.map((d) => `<span class="state-badge bear" title="近20日确认顶背离">▼${d}</span>`),
        ].join(" ");
        const volDivTags = [
          ...ind.vol_bull_divs_20d.map((d) => `<span class="state-badge bull" title="近20日确认底背离">▲${d}</span>`),
          ...ind.vol_bear_divs_20d.map((d) => `<span class="state-badge bear" title="近20日确认顶背离">▼${d}</span>`),
        ].join(" ");

        const donPct = Math.max(0, Math.min(100, ind.donchian_pos_pct ?? 0));
        const donDot = ind.donchian_direction === "bull" ? "txt-up" : ind.donchian_direction === "bear" ? "txt-down" : "txt-muted";

        indicatorCellsHtml = `
          <td data-value="${esc(ind.long_direction)}">${dirBadge(ind.long_direction)}</td>
          <td class="num ${clsSigned(ind.close_vs_sma200_pct)}" data-value="${ind.close_vs_sma200_pct ?? -9999}">${fmtSigned(ind.close_vs_sma200_pct, 2, "%")}</td>
          <td class="num ${clsSigned(ind.sma200_slope20_pct)}" data-value="${ind.sma200_slope20_pct ?? -9999}">${fmtSigned(ind.sma200_slope20_pct, 2, "%")}</td>
          <td class="num" data-value="${ind.macd_hist ?? -9999}">
            <span class="${clsSigned(ind.macd_hist)}">${fmtSigned(ind.macd_hist, 2)}</span>
            <small class="txt-muted">(${fmtNum(ind.dif, 2)}/${fmtNum(ind.dea, 2)})</small>
          </td>
          <td class="num sep-right" data-value="${ind.donchian_pos_pct ?? -9999}">
            <span class="mini-bar-wrap">
              <span class="${donDot}">●</span>
              <span class="mini-bar"><i style="inline-size:${donPct}%"></i></span>
              <span>${fmtNum(ind.donchian_pos_pct, 0, "%")}</span>
            </span>
          </td>

          <td class="num ${adxCls}" data-value="${ind.adx14 ?? -9999}">${fmtNum(ind.adx14, 1)}</td>
          <td class="num" data-value="${(ind.plus_di ?? 0) - (ind.minus_di ?? 0)}">
            <span class="txt-up">${fmtNum(ind.plus_di, 1)}</span> / <span class="txt-down">${fmtNum(ind.minus_di, 1)}</span>
          </td>
          <td class="num ${chopCls}" data-value="${ind.chop14 ?? -9999}">${fmtNum(ind.chop14, 1)}</td>
          <td class="num" data-value="${ind.er10 ?? -9999}">${fmtNum(ind.er10, 2)} / <span class="txt-muted">${fmtNum(ind.vhf20, 2)}</span></td>
          <td class="num sep-right" data-value="${ind.reg_slope20_ann_pct ?? -9999}">
            <span class="${clsSigned(ind.reg_slope20_ann_pct)}">${fmtSigned(ind.reg_slope20_ann_pct, 1, "%")}</span>
            <small class="txt-muted">R²=${fmtNum(ind.reg_r2_20, 2)}</small>
          </td>

          <td data-value="${esc(ind.momentum_range)}">
            ${ind.momentum_range === "range" ? `<span class="state-badge mom-range">震荡观察区</span>` : `<span class="state-badge neutral">区间外</span>`}
          </td>
          <td class="num ${rsiCls}" data-value="${ind.rsi14 ?? -9999}">${fmtNum(ind.rsi14, 1)}</td>
          <td class="num" data-value="${ind.kdj_k ?? -9999}">${fmtNum(ind.kdj_k, 0)}/${fmtNum(ind.kdj_d, 0)}/<small class="txt-muted">${fmtNum(ind.kdj_j, 0)}</small></td>
          <td class="num ${clsSigned(ind.roc20)}" data-value="${ind.roc20 ?? -9999}">${fmtSigned(ind.roc20, 2, "%")}</td>
          <td class="num sep-right" data-value="${ind.cci20 ?? -9999}">
            <span>${fmtSigned(ind.cci20, 0)}</span> ${momDivTags}
          </td>

          <td data-value="${esc(ind.volatility_regime)}">${volBadge(ind.volatility_regime, ind.is_squeeze)}</td>
          <td class="num" data-value="${ind.bb_width_rank126_pct ?? -9999}">
            <span class="${ind.is_squeeze ? "txt-info" : ""}">${fmtNum(ind.bb_width_rank126_pct, 1, "%")}</span>
            <small class="txt-muted">(%B=${fmtNum(ind.bb_pct_b, 2)})</small>
          </td>
          <td class="num sep-right" data-value="${ind.natr14 ?? -9999}">${fmtNum(ind.natr14, 2, "%")}</td>

          <td class="num" data-value="${ind.mfi14 ?? -9999}">
            ${dirBadge(ind.volume_direction, { bull: "量价同升", bear: "量价同降", neutral: "分歧" })}
            <span>${fmtNum(ind.mfi14, 1)}</span>
          </td>
          <td class="num" data-value="${ind.volume_ratio20 ?? -9999}">
            <span class="${(ind.volume_ratio20 ?? 0) >= 2 ? "txt-up" : ""}">${fmtNum(ind.volume_ratio20, 2, "x")}</span>
            ${volDivTags}
          </td>
        `;
      }

      tr.innerHTML = `
        <td class="sticky-col" data-value="${esc(item.security_code)}">
          <div class="code-cell-wrap">
            <span class="code-mono">${esc(item.security_code)}</span>
            <span class="stock-title">${esc(item.security_name)}</span>
            ${item.industry_name ? `<span class="sub-pill">${esc(item.industry_name)}</span>` : ""}
          </div>
        </td>
        <td data-value="${esc(accLabel)}">
          <span>${esc(accLabel)}</span><small class="txt-muted">${esc(stratLabel)}</small>
        </td>
        <td class="num" data-value="${item.quantity ?? 0}">
          ${item.quantity ? item.quantity.toLocaleString("zh-CN") : "0"}
          ${item.weight_pct > 0 ? `<small class="txt-muted">(${fmtNum(item.weight_pct, 1, "%")})</small>` : ""}
        </td>
        <td class="num" data-value="${item.avg_cost_price ?? -999999}">${costHtml}</td>
        <td class="num" data-value="${chg ?? -9999}">${priceHtml}</td>
        <td class="num" data-value="${item.market_value ?? 0}">¥${fmtMoney(item.market_value)}</td>
        <td class="num" data-value="${item.pnl_amount ?? -999999999}">${pnlHtml}</td>
        <td class="num sep-right" data-value="${item.upside_to_target_pct ?? -9999}">${targetHtml}</td>
        ${indicatorCellsHtml}
      `;

      tr.addEventListener("click", () => selectStock(item.security_code));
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
      for (const header of document.getElementById("holdingsHeaderRow").cells) {
        header.removeAttribute("aria-sort");
      }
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
          const av = Number.isFinite(a.val) ? a.val : -Infinity;
          const bv = Number.isFinite(b.val) ? b.val : -Infinity;
          return factor * (av - bv);
        }
        return factor * collator.compare(String(a.val), String(b.val));
      });

      for (const item of decorated) {
        if (typeof tbody.moveBefore === "function") {
          tbody.moveBefore(item.row, null);
        } else {
          tbody.appendChild(item.row);
        }
      }
      status.textContent = `已按 ${button.textContent.trim()} ${direction === "ascending" ? "升序" : "降序"} 排序`;
    }

    table.addEventListener("command", (event) => {
      if (event.command === "--sort") sortBy(event.source);
    });

    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
        btn.addEventListener("click", () => sortBy(btn));
      }
    }
  }

  // ── Live Tab Value Badges (so sibling tabs always display live readings!) ─
  function setTabBadge(id, text, colorVar = "") {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.style.color = colorVar || "";
  }

  function divFlag20d(divObj, totalLen) {
    if (!divObj) return "";
    const minIdx = Math.max(0, totalLen - 20);
    const hasBull = (divObj.bullish || []).some((pt) => pt.i >= minIdx);
    const hasBear = (divObj.bearish || []).some((pt) => pt.i >= minIdx);
    if (hasBull && hasBear) return " ▲▼";
    if (hasBull) return " ▲";
    if (hasBear) return " ▼";
    return "";
  }

  function updateCategoryTabBadges(idx) {
    const detail = STATE.activeDetail;
    if (!detail || !detail.has_kline || idx === null) return;
    const s = detail.series;
    const m = detail.markers || {};
    const len = s.dates.length;
    if (idx < 0 || idx >= len) return;

    // Direction Sub-tabs
    const hist = s.macd_hist[idx];
    setTabBadge("tabVal_dir_macd", fmtSigned(hist, 3), hist > 0 ? "var(--up-color)" : hist < 0 ? "var(--down-color)" : "");
    const slp = s.sma200_slope20_pct[idx];
    setTabBadge("tabVal_dir_slope", fmtSigned(slp, 2, "%"), slp > 0 ? "var(--up-color)" : slp < 0 ? "var(--down-color)" : "");
    setTabBadge("tabVal_dir_donchian", fmtNum(s.donchian_pos_pct[idx], 0, "%"));

    // Momentum tabs
    const rsi = s.rsi14[idx];
    setTabBadge(
      "tabVal_mom_rsi",
      fmtNum(rsi, 1) + divFlag20d(m.rsi_div, len),
      rsi >= 70 ? "var(--up-color)" : rsi <= 30 ? "var(--down-color)" : ""
    );
    setTabBadge(
      "tabVal_mom_kdj",
      `${fmtNum(s.kdj_k[idx], 0)}/${fmtNum(s.kdj_d[idx], 0)}` + divFlag20d(m.kdj_div, len)
    );
    const cci = s.cci20[idx];
    setTabBadge(
      "tabVal_mom_cci",
      fmtSigned(cci, 0) + divFlag20d(m.cci_div, len),
      cci >= 100 ? "var(--up-color)" : cci <= -100 ? "var(--down-color)" : ""
    );
    const roc = s.roc20[idx];
    setTabBadge(
      "tabVal_mom_roc",
      fmtSigned(roc, 1, "%") + divFlag20d(m.roc_div, len),
      roc > 0 ? "var(--up-color)" : roc < 0 ? "var(--down-color)" : ""
    );

    // Regime State tabs
    const adx = s.adx14[idx];
    setTabBadge("tabVal_reg_adx", fmtNum(adx, 1), adx >= 25 ? "var(--vol-trend-color)" : "");
    const chop = s.chop14[idx];
    setTabBadge(
      "tabVal_reg_chop",
      fmtNum(chop, 1),
      chop < 38.2 ? "var(--vol-range-color)" : chop > 61.8 ? "var(--vol-trend-color)" : ""
    );
    setTabBadge("tabVal_reg_eff", `${fmtNum(s.er10[idx], 2)}/${fmtNum(s.vhf20[idx], 2)}`);
    setTabBadge("tabVal_reg_ols", `${fmtSigned(s.reg_slope20_bp[idx], 0, "bp")}·R²${fmtNum(s.reg_r2_20[idx], 2)}`);

    // Volatility tabs
    const rank = s.bb_width_rank126[idx];
    setTabBadge(
      "tabVal_vol_bwrank",
      rank !== null ? (rank * 100).toFixed(1) + "%" : "--",
      rank !== null && rank <= 0.1 ? "var(--vol-range-color)" : ""
    );
    setTabBadge("tabVal_vol_pctb", `%B ${fmtNum(s.bb_pct_b[idx], 2)}`);
    setTabBadge("tabVal_vol_natr", fmtNum(s.natr14[idx], 2, "%"));
    setTabBadge("tabVal_vol_bb", `BW ${fmtNum(s.bb_width_pct[idx], 1, "%")}`);

    // Volume tabs
    const obvVal = s.obv[idx];
    setTabBadge(
      "tabVal_vlm_obv",
      (obvVal !== null ? fmtAxisShort(obvVal) : "--") + divFlag20d(m.obv_div, len)
    );
    const mfi = s.mfi14[idx];
    setTabBadge(
      "tabVal_vlm_mfi",
      fmtNum(mfi, 1) + divFlag20d(m.mfi_div, len),
      mfi >= 80 ? "var(--up-color)" : mfi <= 20 ? "var(--down-color)" : ""
    );
    const vr = s.volume_ratio20[idx];
    setTabBadge("tabVal_vlm_ratio", fmtNum(vr, 2, "x"), vr >= 2 ? "var(--up-color)" : "");
  }

  function fmtAxisShort(v) {
    const av = Math.abs(v);
    if (av >= 1e8) return (v / 1e8).toFixed(1) + "亿";
    if (av >= 1e4) return (v / 1e4).toFixed(0) + "万";
    return String(Math.round(v));
  }

  // ── Stock Detail Loading & Inspector ─────────────────────────────────────
  async function loadHoldings(forceRefresh = false) {
    const url = `/api/holdings?scope=${encodeURIComponent(STATE.scope)}${forceRefresh ? "&refresh=1" : ""}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "加载持仓失败");

    STATE.holdings = data.items || [];
    renderPortfolioSummary(data.summary, data.counts);
    buildHoldingsRows(STATE.holdings);

    const urlCode = new URLSearchParams(window.location.search).get("code");
    if (urlCode && !STATE.activeCode) {
      await selectStock(urlCode.trim(), forceRefresh);
      return;
    }

    const hasCurrent = STATE.holdings.some((x) => x.security_code === STATE.activeCode);
    if (!STATE.activeCode || (!hasCurrent && !forceRefresh)) {
      const preferred = STATE.holdings.find((x) => x.has_kline) || STATE.holdings[0];
      if (preferred) {
        await selectStock(preferred.security_code, forceRefresh);
      }
    } else if (STATE.activeCode) {
      await selectStock(STATE.activeCode, forceRefresh);
    }
  }

  async function selectStock(code, forceRefresh = false) {
    STATE.activeCode = code;
    for (const tr of document.querySelectorAll("#holdingsTbody tr")) {
      tr.classList.toggle("selected", tr.dataset.code === code);
    }
    hideFloatingCard();

    const url = `/api/stock/${encodeURIComponent(code)}?years=${encodeURIComponent(STATE.years)}${forceRefresh ? "&refresh=1" : ""}`;
    const res = await fetch(url);
    const detail = await res.json();
    if (!res.ok) return;

    STATE.activeDetail = detail;
    updateHeroTradesBtnCount(detail);
    renderStockBanner(detail);
    renderHoldingSidebarCard(detail.stock, detail.trades);

    const noKlineEl = document.getElementById("noKlineNotice");
    const gridEl = document.getElementById("chartsGrid");
    if (!detail.has_kline) {
      gridEl.hidden = true;
      noKlineEl.hidden = false;
      document.getElementById("noKlineTitle").textContent = `${detail.stock.stock_code} ${detail.stock.stock_name} · 暂无前复权日线`;
      document.getElementById("noKlineDesc").textContent = detail.message || "";
      document.getElementById("liveInspectorGrid").innerHTML = `<div class="insp-cell span-2"><span class="txt-muted">无日线技术指标数据</span></div>`;
      document.getElementById("tabInterp").innerHTML = `<p class="muted-text">${esc(detail.message)}</p>`;
      document.getElementById("tabReadings").innerHTML = "";
      document.getElementById("tabEvents").innerHTML = "";
      document.getElementById("tabQc").innerHTML = "";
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

  function renderStockBanner(detail) {
    const st = detail.stock;
    document.getElementById("activeCodePill").textContent = `${st.exchange_code || "CN"}.${st.stock_code}`;
    document.getElementById("activeStockName").textContent = st.stock_name || st.stock_code;
    const jp = document.getElementById("jumpPredictBtn");
    if (jp) {
      jp.href = `/predict?market=cnstock&symbol=${encodeURIComponent(st.stock_code)}`;
    }

    const indTag = document.getElementById("activeIndustryTag");
    if (st.industry_name) {
      indTag.hidden = false;
      indTag.textContent = `申万行业：${st.industry_name}`;
    } else {
      indTag.hidden = true;
    }

    const valTag = document.getElementById("activeValuationTag");
    if (st.snapshot && (st.snapshot.pe_ratio !== null || st.snapshot.pb_ratio !== null)) {
      valTag.hidden = false;
      valTag.textContent = `PE ${fmtNum(st.snapshot.pe_ratio, 1)} · PB ${fmtNum(st.snapshot.pb_ratio, 2)} · 换手 ${fmtNum(st.snapshot.turnover_rate, 2, "%")} · 年初至今 ${fmtSigned(st.snapshot.change_pct_ytd, 1, "%")}`;
    } else {
      valTag.hidden = true;
    }

    const qcEl = document.getElementById("activeQcSummary");
    if (detail.has_kline && detail.qc) {
      const q = detail.qc;
      qcEl.textContent = `完整计算历史 ${q.trading_days} 日 (${q.analysis_first_date} → ${q.last_trade_date}) ｜ 当前视图 ${q.view_trading_days} 日 (${q.view_first_date} → ${q.view_last_date})`;
    } else {
      qcEl.textContent = "";
    }
  }

  function renderHoldingSidebarCard(stock, tradesObj) {
    const badge = document.getElementById("holdingStatusBadge");
    const body = document.getElementById("holdingDetailBody");
    const h = stock.holding;
    const tSum = tradesObj?.summary;
    const tradeSummaryHtml =
      tSum && tSum.total_orders > 0
        ? `<div class="acc-row" style="margin-block-end:6px;padding-block-top:4px">
             <span>历史订单：<strong>买 ${tSum.buy_orders} 笔 / 卖 ${tSum.sell_orders} 笔</strong> (视图内 ${tSum.view_orders} 笔)</span>
             <span>累计费用：<strong>¥${fmtMoney(tSum.total_fees)}</strong></span>
           </div>`
        : "";

    if (!h) {
      badge.textContent = tSum?.total_orders ? `非持仓 · ${tSum.total_orders} 笔订单` : "非持仓检索标的";
      body.innerHTML =
        tradeSummaryHtml +
        `<p class="muted-text">该股票来自全库检索，当前不在 <code>public.positions</code> 持仓记录中。</p>`;
      return;
    }

    badge.textContent = `${h.status} · ${h.accounts.length} 笔账户记录`;
    const summaryHtml = `
      <div class="acc-row">
        <span>合计持仓：<strong>${(h.quantity || 0).toLocaleString("zh-CN")} 股</strong> (${fmtNum(h.weight_pct, 1, "%")})</span>
        <span>市值：<strong>¥${fmtMoney(h.market_value)}</strong></span>
      </div>
      <div class="acc-row">
        <span>均摊成本：<strong>${h.negative_cost ? `${fmtNum(h.avg_cost_price, 2)} (已回本)` : fmtNum(h.avg_cost_price, 3)}</strong></span>
        <span>目标价：<strong>${h.target_price ? `${fmtNum(h.target_price, 2)} (${fmtSigned(h.upside_to_target_pct, 1, "%")})` : "--"}</strong></span>
      </div>
      <div class="acc-row" style="margin-block-end:6px">
        <span>最新价：<strong>${fmtNum(h.latest_price, 3)}</strong></span>
        <span>累计浮盈：<strong class="${clsSigned(h.pnl_amount)}">${h.pnl_amount !== null ? (h.pnl_amount >= 0 ? "+¥" : "-¥") + fmtMoney(Math.abs(h.pnl_amount)) : "--"}</strong></span>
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
            <span>数量：${(a.quantity || 0).toLocaleString("zh-CN")}</span>
            <span>成本：${fmtNum(a.cost_price, 3)}</span>
            <span>目标：${a.target_price ? fmtNum(a.target_price, 2) : "--"}</span>
          </div>
          ${a.reason ? `<div class="acc-reason">${esc(a.reason)}</div>` : ""}
        </div>
      `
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
    const badge = document.getElementById("inspectorDateBadge");
    badge.textContent = `${s.dates[idx]}${isLocked ? " [已锁定]" : isLatest ? " [最新]" : " [光标]"}`;

    const chg = s.change_pct[idx];
    const barTrades = detail.trades?.by_bar?.[String(idx)] || [];
    const cells = [
      ["开 / 高 / 低 / 收", `${fmtNum(s.open[idx], 2)} / ${fmtNum(s.high[idx], 2)} / ${fmtNum(s.low[idx], 2)} / <span class="${clsSigned(chg)}">${fmtNum(s.close[idx], 2)} (${fmtSigned(chg, 2, "%")})</span>`, true],
      ["成交量 / 20日量比", `${s.volume[idx] !== null ? Math.round(s.volume[idx]).toLocaleString("zh-CN") : "--"} (${fmtNum(s.volume_ratio20[idx], 2, "x")})${s.suspension[idx] ? " [停牌]" : ""}`, true],
    ];
    if (barTrades.length) {
      const tHtml = barTrades
        .map((o) => {
          const isBuy = o.side === "BUY";
          return `<span class="trade-side-tag ${isBuy ? "buy" : "sell"}">${isBuy ? "买" : "卖"}</span> <strong>${Math.round(o.quantity).toLocaleString("zh-CN")}股 @¥${fmtNum(o.price, 2)}</strong> <small class="txt-muted">(${esc(o.account_name)} ${esc(o.trade_time.slice(11, 16))})</small>`;
        })
        .join(" ｜ ");
      cells.push(["当日实盘成交", tHtml, true]);
    }
    cells.push(
      ["长均线方向", dirBadge(s.long_direction[idx]), false],
      ["Close/SMA200−1", `<span class="${clsSigned(s.close_vs_sma200_pct[idx])}">${fmtSigned(s.close_vs_sma200_pct[idx], 2, "%")}</span>`, false],
      ["SMA20 / SMA50", `${fmtNum(s.sma20[idx], 2)} / ${fmtNum(s.sma50[idx], 2)}`, false],
      ["SMA200 / SMA250", `${fmtNum(s.sma200[idx], 2)} / ${fmtNum(s.sma250[idx], 2)}`, false],
      ["SMA200 20d斜率", `<span class="${clsSigned(s.sma200_slope20_pct[idx])}">${fmtSigned(s.sma200_slope20_pct[idx], 2, "%")}</span>`, false],
      ["MACD 方向", dirBadge(s.macd_direction[idx]), false],
      ["DIF / DEA", `${fmtNum(s.dif[idx], 3)} / ${fmtNum(s.dea[idx], 3)}`, false],
      ["MACD 柱 (2×)", `<span class="${clsSigned(s.macd_hist[idx])}">${fmtSigned(s.macd_hist[idx], 3)}</span>`, false],
      ["唐奇安20状态", dirBadge(s.donchian_direction[idx]), false],
      ["唐奇安区间分位", `${fmtNum(s.donchian_pos_pct[idx], 1, "%")} (${fmtNum(s.donchian_lower20[idx], 1)}–${fmtNum(s.donchian_upper20[idx], 1)})`, false],
      ["动量区间状态", s.momentum_range[idx] === "range" ? `<span class="state-badge mom-range">震荡观察区</span>` : `<span class="state-badge neutral">区间外</span>`, false],
      ["RSI14", fmtNum(s.rsi14[idx], 2), false],
      ["KDJ (K/D/J)", `${fmtNum(s.kdj_k[idx], 1)} / ${fmtNum(s.kdj_d[idx], 1)} / ${fmtNum(s.kdj_j[idx], 1)}`, false],
      ["ROC20 / CCI20", `<span class="${clsSigned(s.roc20[idx])}">${fmtSigned(s.roc20[idx], 2, "%")}</span> / ${fmtSigned(s.cci20[idx], 1)}`, false],
      ["波动状态", volBadge(s.volatility_regime[idx], (s.bb_width_rank126[idx] ?? 1) <= 0.1), false],
      ["布林 %B / BW%", `${fmtNum(s.bb_pct_b[idx], 3)} / ${fmtNum(s.bb_width_pct[idx], 2, "%")}`, false],
      ["BW 126d分位", fmtNum(s.bb_width_rank126[idx] !== null ? s.bb_width_rank126[idx] * 100 : null, 1, "%"), false],
      ["NATR14 / ATR14", `${fmtNum(s.natr14[idx], 2, "%")} (${fmtNum(s.atr14[idx], 2)})`, false],
      ["20d量价方向", dirBadge(s.volume_direction[idx]), false],
      ["MFI14 / OBV", `${fmtNum(s.mfi14[idx], 1)} / ${s.obv[idx] !== null ? fmtAxisShort(s.obv[idx]) : "--"}`, false],
      ["ADX14 (+DI/−DI)", `${fmtNum(s.adx14[idx], 1)} (<span class="txt-up">${fmtNum(s.plus_di[idx], 1)}</span>/<span class="txt-down">${fmtNum(s.minus_di[idx], 1)}</span>)`, false],
      ["CHOP14", fmtNum(s.chop14[idx], 2), false],
      ["ER10 / VHF20", `${fmtNum(s.er10[idx], 3)} / ${fmtNum(s.vhf20[idx], 3)}`, false],
      ["20d回归 (斜率/R²)", `<span class="${clsSigned(s.reg_slope20_bp[idx])}">${fmtSigned(s.reg_slope20_bp[idx], 1, "bp")}</span> / R²=${fmtNum(s.reg_r2_20[idx], 3)}`, false]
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

  // ── Floating Click-to-Pin OHLCV Card ─────────────────────────────────────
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

    if (clientX !== null && clientY !== null) {
      showFloatingCard(idx, clientX, clientY);
    }
  }

  function showFloatingCard(idx, clientX, clientY) {
    const card = document.getElementById("floatingOhlcvCard");
    const stage = document.getElementById("chartStage");
    const s = STATE.activeDetail.series;
    const chg = s.change_pct[idx];
    const barTrades = STATE.activeDetail.trades?.by_bar?.[String(idx)] || [];
    const tradesHtml = barTrades.length
      ? `<div class="float-trades-section">
           <div class="float-trades-title">★ 当日实盘成交 (${barTrades.length} 笔)</div>
           ${barTrades
             .map((o) => {
               const isBuy = o.side === "BUY";
               return `<div class="float-trade-row">
                 <div class="float-trade-main">
                   <span><span class="trade-side-tag ${isBuy ? "buy" : "sell"}">${isBuy ? "买入" : "卖出"}</span> <strong>${Math.round(o.quantity).toLocaleString("zh-CN")} 股</strong></span>
                   <strong>¥${fmtNum(o.price, 3)}</strong>
                 </div>
                 <div class="float-trade-sub">
                   <span>${esc(o.account_name)} · ${esc(o.trade_time.slice(11))}</span>
                   <span>¥${fmtMoney(o.amount)}${o.fee ? ` (费¥${fmtNum(o.fee, 1)})` : ""}</span>
                 </div>
                 ${o.motive ? `<div class="float-trade-sub"><span>备注：${esc(o.motive)}</span></div>` : ""}
               </div>`;
             })
             .join("")}
         </div>`
      : "";

    document.getElementById("floatCardDate").textContent = `OHLCV · ${s.dates[idx]}`;
    document.getElementById("floatCardBody").innerHTML = `
      <div class="float-kv"><span>开盘</span><strong>${fmtNum(s.open[idx], 2)}</strong></div>
      <div class="float-kv"><span>最高</span><strong class="txt-up">${fmtNum(s.high[idx], 2)}</strong></div>
      <div class="float-kv"><span>最低</span><strong class="txt-down">${fmtNum(s.low[idx], 2)}</strong></div>
      <div class="float-kv"><span>收盘</span><strong class="${clsSigned(chg)}">${fmtNum(s.close[idx], 2)} (${fmtSigned(chg, 2, "%")})</strong></div>
      <div class="float-kv"><span>成交量</span><strong>${s.volume[idx] !== null ? Math.round(s.volume[idx]).toLocaleString("zh-CN") : "--"}</strong></div>
      <div class="float-kv"><span>ADX14 / CHOP14</span><strong>${fmtNum(s.adx14[idx], 1)} / ${fmtNum(s.chop14[idx], 1)}</strong></div>
      <div class="float-kv"><span>RSI14 / MFI14</span><strong>${fmtNum(s.rsi14[idx], 1)} / ${fmtNum(s.mfi14[idx], 1)}</strong></div>
      ${tradesHtml}
    `;

    card.hidden = false;
    const stRect = stage.getBoundingClientRect();
    let left = clientX - stRect.left + 16;
    let top = clientY - stRect.top - 60;
    if (left + 305 > stRect.width) left = clientX - stRect.left - 310;
    left = Math.max(8, Math.min(stRect.width - 305, left));
    top = Math.max(44, Math.min(stRect.height - 230, top));
    card.style.insetInlineStart = `${left}px`;
    card.style.insetBlockStart = `${top}px`;
  }

  function hideFloatingCard() {
    document.getElementById("floatingOhlcvCard").hidden = true;
  }

  // ── Overlay Expand ("并排全看" covering all 2/3/4/5 panels) & Close ──────
  function openSecondaryOverlay(group, cardId) {
    const secStack = document.getElementById("secondaryCategoriesGrid");
    if (!secStack) return;

    // Reset any previously expanded group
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
    const prevGroup = STATE.expandedOverlayGroup;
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

    if (prevGroup) {
      chartBoard.setGroupStack(prevGroup, false);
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

  // ── Switch Category Tab Programmatically (used by Tabs & Event Stream) ──
  function activateCategoryTab(group, tabKey) {
    if (group === "dirSub" && STATE.dirSubExpanded) {
      setDirSubExpanded(false);
    } else if (STATE.expandedOverlayGroup === group) {
      closeSecondaryOverlay();
    }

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

  function switchTabForEventTitle(title) {
    if (!title) return;
    if (title.startsWith("RSI")) activateCategoryTab("momentum", "mom_rsi");
    else if (title.startsWith("KDJ")) activateCategoryTab("momentum", "mom_kdj");
    else if (title.startsWith("CCI")) activateCategoryTab("momentum", "mom_cci");
    else if (title.startsWith("ROC")) activateCategoryTab("momentum", "mom_roc");
    else if (title.startsWith("OBV")) activateCategoryTab("volume", "vlm_obv");
    else if (title.startsWith("MFI")) activateCategoryTab("volume", "vlm_mfi");
    else if (title.startsWith("MACD")) activateCategoryTab("dirSub", "dir_macd");
    else if (title.startsWith("唐奇安")) activateCategoryTab("dirSub", "dir_donchian");
    else if (title.includes("Squeeze") || title.includes("波动扩张")) activateCategoryTab("volatility", "vol_bwrank");
  }

  // ── Interpretations, Readings, Events & QC Tabs ──────────────────────────
  function mdToHtml(md) {
    if (!md) return "";
    const lines = md.split("\n").map((l) => l.trim()).filter(Boolean);
    let title = "";
    const bullets = [];
    for (const line of lines) {
      if (line.startsWith("**") && line.endsWith("**") && !title) {
        title = esc(line.slice(2, -2));
      } else if (line.startsWith("- ")) {
        const htmlItem = esc(line.slice(2)).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
        bullets.push(`<li>${htmlItem}</li>`);
      }
    }
    return `
      <div class="interp-block">
        ${title ? `<h4>${title}</h4>` : ""}
        <ul>${bullets.join("")}</ul>
      </div>
    `;
  }

  function renderInterpretations(interps) {
    const order = ["direction", "donchian", "regime", "momentum", "volatility", "volume"];
    const html = order.map((k) => mdToHtml(interps?.[k])).join("");
    document.getElementById("tabInterp").innerHTML =
      html + `<p class="muted-text" style="font-size:10.5px">*经典阈值仅作状态观察参考，不构成独立自动买卖信号。</p>`;
  }

  function renderReadingsTable(rows) {
    document.getElementById("tabReadings").innerHTML = `
      <table class="readings-mini-table">
        <thead>
          <tr><th>层级</th><th>指标</th><th>最新读数</th><th>观察口径</th></tr>
        </thead>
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
      </table>
    `;
  }

  function renderEventsStream(events) {
    const host = document.getElementById("tabEvents");
    if (!events || !events.length) {
      host.innerHTML = `<p class="muted-text">近 60 个交易日内暂无新确认的因果背离或状态切换起点。</p>`;
      return;
    }
    host.innerHTML = "";
    for (const ev of events) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "event-item";
      const badgeCls =
        ev.tone === "bull" ? "bull" : ev.tone === "bear" ? "bear" : ev.tone === "warn" ? "vol-trend" : ev.tone === "info" ? "vol-range" : "neutral";
      btn.innerHTML = `
        <span class="state-badge ${badgeCls}">${esc(ev.title)}</span>
        <span class="code-mono">${esc(ev.date)}</span>
      `;
      btn.addEventListener("click", () => {
        switchTabForEventTitle(ev.title);
        chartBoard.lockDay(ev.index);
      });
      host.appendChild(btn);
    }
  }

  function renderQcTable(qc) {
    const pairs = [
      ["股票代码", qc.stock_code],
      ["原始首个交易日", qc.raw_first_date],
      ["有效分析首日", qc.analysis_first_date],
      ["最新入库交易日", qc.last_trade_date],
      ["完整计算交易日数", `${qc.trading_days} 行`],
      ["当前图表展示区间", `${qc.view_first_date} → ${qc.view_last_date} (${qc.view_trading_days} 行)`],
      ["非正价格截断行数", `${qc.nonpositive_rows} 行非正价 (共截去 ${qc.excluded_rows} 行)`],
      ["停牌交易日行数", `${qc.suspension_days} 行 (保留在序列中)`],
      ["重复日期 / 缺失 / 非法", `${qc.duplicate_dates} / ${qc.missing_ohlcv} / ${qc.invalid_ohlcv}`],
      ["SMA250 & 分位 Warmup", qc.warmup_ready ? "已就绪 (≥250交易日)" : "历史较短，部分长周期保留 NaN"],
    ];
    document.getElementById("tabQc").innerHTML = `
      ${qc.cutoff_note ? `<p style="color:var(--warn-color);margin-top:0">${esc(qc.cutoff_note)}</p>` : ""}
      <table class="readings-mini-table">
        <tbody>
          ${pairs.map(([k, v]) => `<tr><td class="txt-muted">${esc(k)}</td><td class="val">${esc(v)}</td></tr>`).join("")}
        </tbody>
      </table>
    `;
  }

  // ── Search Autocomplete ──────────────────────────────────────────────────
  function wireSearch() {
    const input = document.getElementById("stockSearchInput");
    const drop = document.getElementById("searchDropdown");

    input.addEventListener("input", () => {
      clearTimeout(searchTimer);
      const q = input.value.trim();
      if (!q) {
        drop.hidden = true;
        return;
      }
      searchTimer = setTimeout(async () => {
        const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&limit=15`);
        const data = await res.json();
        const items = data.items || [];
        if (!items.length) {
          drop.innerHTML = `<div class="search-item"><span class="txt-muted">未找到匹配的入库 A 股</span></div>`;
          drop.hidden = false;
          return;
        }
        drop.innerHTML = "";
        for (const it of items) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "search-item";
          btn.innerHTML = `
            <span><strong class="code-mono">${esc(it.stock_code)}</strong> ${esc(it.stock_name)}</span>
            <span class="sub-pill">${esc(it.exchange_code || "")}${it.has_kline ? " · 有日线" : " · 无日线"}</span>
          `;
          btn.addEventListener("click", () => {
            drop.hidden = true;
            input.value = "";
            selectStock(it.stock_code);
          });
          drop.appendChild(btn);
        }
        drop.hidden = false;
      }, 160);
    });

    document.addEventListener("click", (e) => {
      if (!document.getElementById("searchBox").contains(e.target)) {
        drop.hidden = true;
      }
    });
  }

  // ── Wire Category Tabs, Main K-Line Overlays & Full-Region Expand/Close ─
  function wireCategorizedTabs() {
    // 1. Main K-Line overlay tabs
    for (const btn of document.querySelectorAll("[data-kline-overlay]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-kline-overlay]")) {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        }
        chartBoard.setKlineOverlay(btn.dataset.klineOverlay);
      });
    }

    // 2. Intra-category indicator tabs
    for (const strip of document.querySelectorAll(".cat-tabs[data-cat-group]")) {
      const group = strip.dataset.catGroup;
      for (const btn of strip.querySelectorAll("[data-panel-target]")) {
        btn.addEventListener("click", () => {
          activateCategoryTab(group, btn.dataset.panelTarget);
        });
      }
    }

    // 3. Secondary layers (2/3/4/5) full-region overlay "并排全看" & "✕ 关闭并排全看"
    for (const btn of document.querySelectorAll("[data-overlay-expand]")) {
      btn.addEventListener("click", () => {
        openSecondaryOverlay(btn.dataset.overlayExpand, btn.dataset.cardId);
      });
    }
    for (const btn of document.querySelectorAll("[data-overlay-close]")) {
      btn.addEventListener("click", () => {
        closeSecondaryOverlay();
      });
    }

    // 4. Direction sub-section "并排全看" & close
    const dirExpBtn = document.querySelector('[data-dir-expand="dirSub"]');
    if (dirExpBtn) {
      dirExpBtn.addEventListener("click", () => {
        setDirSubExpanded(!STATE.dirSubExpanded);
      });
    }

    // 5. Right sidebar section collapse/expand toggles
    for (const btn of document.querySelectorAll("[data-collapse-target]")) {
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.dataset.collapseTarget);
        if (!target) return;
        target.hidden = !target.hidden;
        btn.textContent = target.hidden ? "展开" : "收起";
      });
    }
  }

  function applyHeroTrades(flag) {
    STATE.showHeroTrades = Boolean(flag);
    localStorage.setItem("gb_cn_hero_trades", STATE.showHeroTrades ? "1" : "0");
    const btn = document.getElementById("toggleHeroTradesBtn");
    if (btn) {
      btn.classList.toggle("active", STATE.showHeroTrades);
      btn.setAttribute("aria-pressed", String(STATE.showHeroTrades));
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
    btn.title = `实盘订单：累计买 ${tSum.buy_orders} 笔 / 卖 ${tSum.sell_orders} 笔（当前视图 ${tSum.view_orders} 笔），点击在主 K 线图中显示或隐藏 B/S 标记`;
  }

  // ── Main Entrypoint ──────────────────────────────────────────────────────
  function init() {
    chartBoard = new window.MultiPanelChartBoard({
      onCursorChange: (idx) => updateLiveInspector(idx),
      onDayLock: (idx, cx, cy) => handleDayLock(idx, cx, cy),
    });

    applyTheme(STATE.theme);
    applyHeroTrades(STATE.showHeroTrades);
    const tradesBtn = document.getElementById("toggleHeroTradesBtn");
    if (tradesBtn) {
      tradesBtn.addEventListener("click", () => {
        applyHeroTrades(!STATE.showHeroTrades);
      });
    }
    wireSortableHoldingsTable();
    wireSearch();
    wireCategorizedTabs();

    for (const btn of document.querySelectorAll("[data-scope]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-scope]")) b.classList.toggle("active", b === btn);
        STATE.scope = btn.dataset.scope;
        loadHoldings(false);
      });
    }

    for (const btn of document.querySelectorAll("[data-years]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-years]")) b.classList.toggle("active", b === btn);
        STATE.years = btn.dataset.years;
        if (STATE.activeCode) selectStock(STATE.activeCode, false);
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

    const posBtn = document.getElementById("togglePosLinesBtn");
    posBtn.addEventListener("click", () => {
      STATE.showPositionLines = !STATE.showPositionLines;
      posBtn.classList.toggle("active", STATE.showPositionLines);
      chartBoard.setShowPositionLines(STATE.showPositionLines);
    });

    const matBtn = document.getElementById("toggleMatrixBtn");
    const matSec = document.getElementById("matrixSection");
    matBtn.addEventListener("click", () => {
      const collapsed = matSec.classList.toggle("collapsed");
      matBtn.textContent = collapsed ? "展开持仓表" : "折叠持仓表";
      matBtn.classList.toggle("active", collapsed);
      requestAnimationFrame(() => chartBoard.resizeAndDraw());
    });

    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      applyTheme(STATE.theme === "dark" ? "light" : "dark");
    });

    document.getElementById("refreshBtn").addEventListener("click", () => {
      loadHoldings(true);
    });

    document.getElementById("resetZoomBtn").addEventListener("click", () => chartBoard.resetZoom());
    document.getElementById("unlockDayBtn").addEventListener("click", () => chartBoard.lockDay(null));
    document.getElementById("closeFloatCardBtn").addEventListener("click", () => chartBoard.lockDay(null));

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (STATE.expandedOverlayGroup) {
          closeSecondaryOverlay();
        } else if (STATE.dirSubExpanded) {
          setDirSubExpanded(false);
        } else if (chartBoard.lockedIdx !== null) {
          chartBoard.lockDay(null);
        }
      }
    });

    for (const tab of document.querySelectorAll(".side-tab")) {
      tab.addEventListener("click", () => {
        const key = tab.dataset.tab;
        for (const t of document.querySelectorAll(".side-tab")) {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        }
        document.getElementById("tabInterp").hidden = key !== "interp";
        document.getElementById("tabReadings").hidden = key !== "readings";
        document.getElementById("tabEvents").hidden = key !== "events";
        document.getElementById("tabQc").hidden = key !== "qc";
      });
    }

    loadHoldings(false);
  }

  window.addEventListener("DOMContentLoaded", init);
})();
