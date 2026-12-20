/**
 * GinkgoBrain 4K UHD Dual-Engine Prediction Terminal Controller
 * Primary Recommended Signal: Kronos-base + Causal EMA2 Asymmetric Hysteresis (+0.50% / -0.80%)
 * Parallel Signal: Kronos + Traditional Multi-Factor LightGBM Ensemble
 */
(function () {
  "use strict";

  const STATE = {
    theme: localStorage.getItem("gb_theme") || "dark",
    market: "cnstock",
    targets: { cnstock: [], crypto: [] },
    activeJobId: null,
    pollTimer: null,
    lastResult: null,
    histBarsToShow: 85,
    showBb: true,
    showKronosCandles: true,
    showFan: true,
    fiFilter: "all",
    hoverSlot: null,
    hoverOosIdx: null,
    hoverCumIdx: null,
  };

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtSigned(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    const n = Number(v);
    return (n > 0 ? "+" : "") + n.toFixed(digits) + suffix;
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    return Number(v).toFixed(digits) + suffix;
  }

  function clsSigned(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v)) || Number(v) === 0) return "txt-muted";
    return Number(v) > 0 ? "txt-up" : "txt-down";
  }

  function applyTheme(t) {
    STATE.theme = t === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", STATE.theme);
    localStorage.setItem("gb_theme", STATE.theme);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) btn.textContent = STATE.theme === "dark" ? "亮色主题" : "暗色终端";
    if (STATE.lastResult) {
      drawAllCanvases();
    }
  }

  // ── 1. Kronos LAN Server Health Check ─────────────────────────────────────
  async function refreshKronosStatus() {
    const badge = document.getElementById("kronosServerBadge");
    const modelSel = document.getElementById("predModelSelect");
    try {
      const r = await fetch("/api/kronos/status");
      const st = await r.json();
      if (st.online) {
        const mName = st.current_model ? `${st.current_model.name || st.current_model.key} @ ${st.current_model.device}` : "未加载模型";
        badge.className = "kronos-srv-pill online";
        badge.textContent = `● Kronos 在线 · ${mName} (${st.base_url.replace(/^https?:\/\//, "")})`;
        if (modelSel && st.current_model?.key) {
          const autoOpt = modelSel.querySelector('option[value="auto"]');
          if (autoOpt) {
            autoOpt.textContent = `跟随服务端 (${st.current_model.key} · ${st.current_model.device})`;
          }
        }
        // Auto-inject any newly registered fine-tuned models (e.g. kronos-base-cn) from server
        if (modelSel && st.available_models && typeof st.available_models === "object") {
          const existingVals = new Set([...modelSel.options].map((o) => o.value));
          for (const [mKey, mInfo] of Object.entries(st.available_models)) {
            if (!existingVals.has(mKey)) {
              const opt = document.createElement("option");
              opt.value = mKey;
              opt.textContent = `${mKey} (${mInfo?.name || "自定义微调"})`;
              modelSel.insertBefore(opt, modelSel.firstChild);
            }
          }
        }
      } else {
        badge.className = "kronos-srv-pill offline";
        badge.textContent = `○ Kronos 离线 · ${st.message || "无法连接"}`;
      }
    } catch (_err) {
      if (badge) {
        badge.className = "kronos-srv-pill offline";
        badge.textContent = "○ Kronos 服务状态检测失败";
      }
    }
  }

  // ── 2. Load Candidate Symbols & Sync Market Controls ─────────────────────
  async function loadForecastTargets() {
    try {
      const r = await fetch("/api/kronos/targets");
      const d = await r.json();
      STATE.targets.cnstock = d.cnstock || [];
      STATE.targets.crypto = d.crypto || [];
    } catch (_err) {}
    syncMarketControls(false);
  }

  function syncMarketControls(resetSymbol = true) {
    const isCrypto = STATE.market === "crypto";
    const tfSel = document.getElementById("predTimeframeSelect");
    const symInput = document.getElementById("predSymbolInput");
    const datalist = document.getElementById("predSymbolDatalist");
    const chipsHost = document.getElementById("predQuickChips");
    const symHelp = document.getElementById("predSymbolHelp");

    tfSel.disabled = !isCrypto;
    if (!isCrypto) tfSel.value = "1d";

    if (isCrypto) {
      const list = STATE.targets.crypto;
      const prioOrder = ["BTC/USDT", "ETH/USDT", "HYPE/USDT", "SOL/USDT", "BNB/USDT", "SUI/USDT", "ASTER/USDT"];
      const sorted = [...list].sort((a, b) => {
        const ia = prioOrder.indexOf(a.symbol);
        const ib = prioOrder.indexOf(b.symbol);
        if (ia !== -1 && ib !== -1) return ia - ib;
        if (ia !== -1) return -1;
        if (ib !== -1) return 1;
        return a.symbol.localeCompare(b.symbol);
      });
      const fallback = [{ symbol: "BTC/USDT" }, { symbol: "ETH/USDT" }, { symbol: "HYPE/USDT" }, { symbol: "SOL/USDT" }, { symbol: "BNB/USDT" }];
      const items = sorted.length ? sorted : fallback;
      datalist.innerHTML = items
        .map((it) => `<option value="${esc(it.symbol)}">${esc(it.symbol)}${it.bars_1d ? ` (${it.bars_1d}d)` : ""}</option>`)
        .join("");
      chipsHost.innerHTML = items
        .slice(0, 10)
        .map((it) => `<button type="button" class="pred-quick-chip" data-pick-symbol="${esc(it.symbol)}">${esc(it.symbol)}</button>`)
        .join("");
      if (resetSymbol || !symInput.value || /^[0-9]{6}$/.test(symInput.value.trim())) {
        symInput.value = items[0]?.symbol || "BTC/USDT";
      }
      symHelp.textContent = "支持币安现货/永续交易对（如 BTC/USDT、ETH/USDT、HYPE/USDT），点击标签直接启动双引擎预测";
    } else {
      const list = STATE.targets.cnstock;
      const fallback = [
        { symbol: "002594", name: "比亚迪", status: "OPEN" },
        { symbol: "300760", name: "迈瑞医疗", status: "OPEN" },
        { symbol: "300866", name: "安克创新", status: "OPEN" },
        { symbol: "600765", name: "中航重机", status: "OPEN" },
        { symbol: "600893", name: "航发动力", status: "OPEN" },
      ];
      const merged = list.length ? list : fallback;
      datalist.innerHTML = merged
        .map((it) => `<option value="${esc(it.symbol)}">${esc(it.name || "")} (${esc(it.status || "")})</option>`)
        .join("");
      chipsHost.innerHTML = merged
        .slice(0, 12)
        .map(
          (it) =>
            `<button type="button" class="pred-quick-chip" data-pick-symbol="${esc(it.symbol)}"><span class="code-mono">${esc(it.symbol)}</span> ${esc(it.name || "")}</button>`
        )
        .join("");
      if (resetSymbol || !symInput.value || symInput.value.includes("/")) {
        const has002594 = merged.find((x) => x.symbol === "002594");
        symInput.value = has002594 ? "002594" : merged[0]?.symbol || "002594";
      }
      symHelp.textContent = "支持输入全库 6,500+ 沪深 A 股代码检索补全，或点击持仓快捷标签直接启动双引擎预测";
    }
    highlightActiveQuickChip();
  }

  function highlightActiveQuickChip() {
    const val = (document.getElementById("predSymbolInput")?.value || "").trim().toUpperCase();
    for (const btn of document.querySelectorAll(".pred-quick-chip")) {
      btn.classList.toggle("active", (btn.dataset.pickSymbol || "").toUpperCase() === val);
    }
  }

  let searchTimer = null;
  function wireSymbolAutocomplete() {
    const input = document.getElementById("predSymbolInput");
    input.addEventListener("input", () => {
      input.setCustomValidity("");
      input.removeAttribute("aria-invalid");
      highlightActiveQuickChip();
      if (STATE.market !== "cnstock") return;
      const q = input.value.trim();
      if (q.length < 2) return;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(async () => {
        try {
          const r = await fetch(`/api/search?q=${encodeURIComponent(q)}&limit=15`);
          const d = await r.json();
          if (d.items?.length) {
            document.getElementById("predSymbolDatalist").innerHTML = d.items
              .filter((x) => x.has_kline)
              .map((x) => `<option value="${esc(x.stock_code)}">${esc(x.stock_name)} (${esc(x.exchange_code)})</option>`)
              .join("");
          }
        } catch (_e) {}
      }, 170);
    });
  }

  // ── 3. Async Job Execution & Progress Polling ─────────────────────────────
  function setJobBusyState(isBusy, percent = 0, msg = "") {
    const btn = document.getElementById("runPredictBtn");
    const progWrap = document.getElementById("predictProgressWrap");
    const progBar = document.getElementById("predictProgressBar");
    const statusText = document.getElementById("predictStatusText");
    const pctLabel = document.getElementById("predictProgressPct");

    btn.disabled = isBusy;
    btn.textContent = isBusy ? "正在计算 EMA2 主信号与树模型回测..." : "⚡ 运行双引擎预测 & 回测";

    if (isBusy || msg) {
      progWrap.hidden = false;
      progBar.value = Math.max(0, Math.min(100, percent));
      pctLabel.textContent = `${Math.round(progBar.value)}%`;
      statusText.textContent = msg;
    }
  }

  async function triggerPrediction() {
    const symInput = document.getElementById("predSymbolInput");
    const symbol = symInput.value.trim();
    if (!symbol) {
      symInput.setCustomValidity("请输入要预测的股票代码或加密交易对");
      symInput.setAttribute("aria-invalid", "true");
      symInput.reportValidity();
      symInput.focus();
      return;
    }

    if (STATE.pollTimer) {
      clearInterval(STATE.pollTimer);
      STATE.pollTimer = null;
    }

    const tf = STATE.market === "crypto" ? document.getElementById("predTimeframeSelect").value : "1d";
    const horizon = Number(document.getElementById("predHorizonSelect").value) || 5;
    const modelKey = document.getElementById("predModelSelect").value || "kronos-base";

    // Sync browser URL query string without reload for shareable deep links
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set("market", STATE.market);
    nextUrl.searchParams.set("symbol", symbol);
    nextUrl.searchParams.set("tf", tf);
    nextUrl.searchParams.set("horizon", String(horizon));
    nextUrl.searchParams.set("model", modelKey);
    window.history.replaceState({}, "", nextUrl.toString());

    const payload = {
      market: STATE.market,
      symbol,
      timeframe: tf,
      horizon,
      window_bars: Number(document.getElementById("predWindowSelect").value) || 200,
      lookback: 240,
      model_key: modelKey,
      sample_count: Number(document.getElementById("predSampleSelect").value) || 2,
      temperature: 0.6,
      force_reextract: document.getElementById("predForceReextract").checked,
    };

    const errBox = document.getElementById("predictErrorBanner");
    errBox.hidden = true;
    setJobBusyState(true, 4, `正在启动 ${symbol} (${tf.toUpperCase()}) 的 ${modelKey} + EMA2 主信号与 LightGBM 融合回测...`);

    try {
      const r = await fetch("/api/kronos/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);

      STATE.activeJobId = data.job_id;
      setJobBusyState(true, data.percent || 5, data.message || "计算中...");
      STATE.pollTimer = setInterval(() => pollJobStatus(data.job_id), 320);
    } catch (err) {
      setJobBusyState(false, 0, "");
      document.getElementById("predictProgressWrap").hidden = true;
      errBox.textContent = `预测启动失败：${err.message}`;
      errBox.hidden = false;
    }
  }

  async function pollJobStatus(jobId) {
    try {
      const r = await fetch(`/api/kronos/jobs/${encodeURIComponent(jobId)}`);
      const job = await r.json();
      if (!r.ok) throw new Error(job.error || `HTTP ${r.status}`);

      if (job.status === "running") {
        setJobBusyState(true, job.percent || 15, job.message || "运行中...");
        return;
      }

      clearInterval(STATE.pollTimer);
      STATE.pollTimer = null;

      if (job.status === "failed") {
        setJobBusyState(false, 0, "");
        document.getElementById("predictProgressWrap").hidden = true;
        const errBox = document.getElementById("predictErrorBanner");
        errBox.textContent = job.error || job.message || "预测任务执行失败";
        errBox.hidden = false;
        return;
      }

      if (job.status === "done" && job.result) {
        const m = job.result.meta;
        setJobBusyState(
          false,
          100,
          `✓ ${m.symbol} ${m.display_name !== m.symbol ? m.display_name : ""} (${m.timeframe_label}) 双引擎预测与 T+1 回测完成 · 耗时 ${m.elapsed_seconds}s (缓存 ${m.cached_bars}/${m.window_bars} 根，新增推理 ${m.newly_extracted_bars} 根)`
        );
        document.getElementById("predForceReextract").checked = false;
        STATE.lastResult = job.result;
        STATE.hoverSlot = null;
        STATE.hoverOosIdx = null;
        STATE.hoverCumIdx = null;
        renderFullDashboard(job.result);
        refreshKronosStatus();
      }
    } catch (err) {
      clearInterval(STATE.pollTimer);
      STATE.pollTimer = null;
      setJobBusyState(false, 0, "");
      const errBox = document.getElementById("predictErrorBanner");
      errBox.textContent = `轮询任务异常：${err.message}`;
      errBox.hidden = false;
    }
  }

  // ── 4. Render 4K Dual-Engine Analytical Dashboard ─────────────────────────
  function renderFullDashboard(res) {
    const meta = res.meta;
    const fc = res.forecast;
    const ps = fc.primary_signal || {};
    const ab = res.ablation;
    const sim = res.strategy_sim;
    const cur = meta.currency_symbol;
    const dig = meta.price_digits;

    const headEl = document.getElementById("resTargetHeading");
    headEl.innerHTML =
      `<span class="cat-dot dir" style="background:#10b981;box-shadow:0 0 8px #10b981"></span>` +
      `<span>1. ${esc(meta.symbol)} ${meta.display_name !== meta.symbol ? esc(meta.display_name) : ""} · ${esc(meta.timeframe_label)} 未来 ${fc.horizon_bars} 根双引擎预测主舞台</span>`;
    document.getElementById("resModelSubInfo").textContent =
      `最新收盘 ${fc.latest_date} (${cur}${fc.latest_close.toFixed(dig)}) ｜ 基座 ${meta.kronos_model?.name || meta.kronos_model?.key} @ ${meta.kronos_model?.device} (回看 ${meta.lookback_bars} 根) ｜ 样本窗 ${meta.window_bars} 根`;

    const jumpBtn = document.getElementById("resOpenTerminalLink");
    if (meta.market === "crypto") {
      jumpBtn.href = `/crypto?symbol=${encodeURIComponent(meta.symbol)}`;
      jumpBtn.textContent = `在加密货币终端打开 ${meta.symbol} →`;
    } else {
      jumpBtn.href = `/cnstock?code=${encodeURIComponent(meta.symbol)}`;
      jumpBtn.textContent = `在 A 股全指标终端打开 ${meta.symbol} →`;
    }

    // KPI Card 1: Primary Recommended Signal (Kronos + EMA2 Asymmetric Three-State)
    const emaRet = fc.kronos_ema2_ret_pct ?? ps.ema_ret_pct ?? fc.kronos_ret_pct;
    const emaTarget = fc.kronos_ema2_target_price ?? ps.ema_target_price ?? fc.kronos_target_price;
    const badgeCls = ps.badge_cls || (emaRet >= 0.5 ? "bull" : emaRet <= -0.8 ? "bear" : "neutral");
    document.getElementById("kpiPrimaryAction").innerHTML =
      `<span class="state-badge ${badgeCls}" style="font-size:12.5px">${esc(ps.action_label || "等待判定")}</span> ` +
      `<span class="${clsSigned(emaRet)}">${cur}${Number(emaTarget).toFixed(dig)} (${fmtSigned(emaRet, 2, "%")})</span>`;
    document.getElementById("kpiPrimarySub").textContent =
      `EMA2 ${fmtSigned(emaRet, 2, "%")} (前值 ${fmtSigned(ps.prev_ema_ret_pct, 2, "%")} · 直出 ${fmtSigned(fc.kronos_ret_pct, 2, "%")}) ｜ 连续 ${ps.state_bars || 1} 期维持 ${ps.target_pos_pct ?? 0}% 仓位`;

    // KPI Card 2: Parallel Hybrid LightGBM Signal
    const stanceCls = fc.stance === "bullish" ? "bull" : fc.stance === "bearish" ? "bear" : "neutral";
    document.getElementById("kpiHybridTarget").innerHTML =
      `<span class="${clsSigned(fc.hybrid_ret_pct)}">${cur}${fc.hybrid_target_price.toFixed(dig)} (${fmtSigned(fc.hybrid_ret_pct, 2, "%")})</span> ` +
      `<span class="state-badge ${stanceCls}" style="font-size:11.5px">${esc(fc.stance_label)}</span>`;
    document.getElementById("kpiHybridSub").textContent =
      `上涨概率 ${fc.bull_prob_pct.toFixed(1)}% · 融合三态仓位 ${(fc.hybrid_stance_pos ?? 0) * 100}% (漂移修正 ${fmtSigned(fc.hybrid_ret_pct - fc.kronos_ret_pct, 2, "%")})`;
    document.getElementById("kpiBullProbBar").style.inlineSize = `${Math.max(2, Math.min(100, fc.bull_prob_pct))}%`;

    // KPI Card 3: Quantile P15 ~ P85 Fan
    document.getElementById("kpiQuantileRange").textContent =
      `${cur}${fc.q15_target_price.toFixed(dig)} ~ ${cur}${fc.q85_target_price.toFixed(dig)}`;
    document.getElementById("kpiQuantileSub").textContent =
      `70% 收益扇区 ${fmtSigned(fc.q15_ret_pct, 2, "%")} ~ ${fmtSigned(fc.q85_ret_pct, 2, "%")}`;

    // KPI Card 4 & 5: Realistic T+1 Trading Backtest Summary
    if (sim && sim.kronos_ema2_asym && sim.buy_and_hold) {
      const sMain = sim.kronos_ema2_asym;
      const sHyb = sim.hybrid_stance;
      const sBh = sim.buy_and_hold;
      document.getElementById("kpiSimDaysLabel").textContent = `近 ${sim.days} 期 T+1 扣费模拟净收益`;
      document.getElementById("kpiSimNetCompare").innerHTML =
        `<span>主 <strong class="${clsSigned(sMain.net_return_pct)}">${fmtSigned(sMain.net_return_pct, 2, "%")}</strong></span>` +
        `<span class="txt-muted" style="font-size:12px">｜</span>` +
        `<span style="font-size:13.5px">融 <strong class="${clsSigned(sHyb.net_return_pct)}">${fmtSigned(sHyb.net_return_pct, 2, "%")}</strong></span>` +
        `<span class="txt-muted" style="font-size:12px">｜</span>` +
        `<span style="font-size:13.5px">持 <strong class="${clsSigned(sBh.net_return_pct)}">${fmtSigned(sBh.net_return_pct, 2, "%")}</strong></span>`;
      document.getElementById("kpiSimNetSub").textContent =
        `主信号超额(vs持有) ${fmtSigned(sMain.excess_vs_bh_pct, 2, "%")} · 调仓仅 ${sMain.trade_count} 次 (持仓率 ${sMain.exposure_pct}%)`;

      document.getElementById("kpiSimRiskCompare").innerHTML =
        `<span class="txt-up" style="color:#10b981">MDD ${fmtNum(sMain.max_drawdown_pct, 2, "%")}</span> ` +
        `<small class="txt-muted" style="font-size:12.5px">Sharpe ${fmtNum(sMain.sharpe, 2)}</small>`;
      document.getElementById("kpiSimRiskSub").textContent =
        `一直持有 MDD ${fmtNum(sBh.max_drawdown_pct, 2, "%")} · 融合三态 MDD ${fmtNum(sHyb.max_drawdown_pct, 2, "%")}`;
    }

    // KPI Card 6: Out-of-Sample Hit Rate & Rank IC
    const emAb = ab.kronos_ema2 || ab.pure_kronos || {};
    const hyAb = ab.hybrid_lgbm || {};
    document.getElementById("kpiOosRankIc").innerHTML =
      `<span class="${clsSigned(emAb.rank_ic)}">主IC ${emAb.rank_ic !== null && emAb.rank_ic !== undefined ? fmtSigned(emAb.rank_ic, 3) : "--"}</span> ` +
      `<small class="txt-muted" style="font-size:12px">vs 融合 ${hyAb.rank_ic !== null && hyAb.rank_ic !== undefined ? fmtSigned(hyAb.rank_ic, 3) : "--"}</small>`;
    document.getElementById("kpiOosMaeSub").textContent =
      `方向胜率：Kronos直出 ${fmtNum(ab.pure_kronos?.hit_rate_pct, 1, "%")} vs 融合 ${fmtNum(hyAb.hit_rate_pct, 1, "%")}`;

    // Table 2: Future Step-by-Step Dual-Engine Matrix
    document.getElementById("futureStepsTbody").innerHTML = fc.future_bars
      .map((b) => {
        const emaC = b.kronos_ema2_close ?? b.kronos_close;
        const emaR = b.kronos_ema2_ret_pct ?? b.kronos_ret_pct;
        return `
        <tr>
          <td class="code-mono"><strong>+${b.step}</strong></td>
          <td class="code-mono">${esc(b.date)}</td>
          <td class="code-mono txt-muted">${cur}${b.kronos_open.toFixed(dig)} / ${cur}${b.kronos_high.toFixed(dig)} / ${cur}${b.kronos_low.toFixed(dig)}</td>
          <td class="code-mono">${b.kronos_body_pct !== undefined ? `${b.kronos_body_pct.toFixed(1)}%` : "--"}</td>
          <td class="code-mono ${clsSigned(b.kronos_ret_pct)}">${cur}${b.kronos_close.toFixed(dig)} (${fmtSigned(b.kronos_ret_pct, 2, "%")})</td>
          <td class="code-mono ${clsSigned(emaR)}"><strong>${cur}${emaC.toFixed(dig)} (${fmtSigned(emaR, 2, "%")})</strong></td>
          <td class="code-mono ${clsSigned(b.hybrid_ret_pct)}">${cur}${b.hybrid_close.toFixed(dig)} (${fmtSigned(b.hybrid_ret_pct, 2, "%")})</td>
          <td class="code-mono">${cur}${b.q15_price.toFixed(dig)} ~ ${cur}${b.q85_price.toFixed(dig)}</td>
        </tr>`;
      })
      .join("");

    // Table 3: Realistic T+1 Trading Backtest Table
    renderStrategySimTable(sim);

    // Table 5: Forecast Layer Out-of-Sample Accuracy Table
    renderAblationTable(ab);

    // Section 6: Chinese Diagnosis Bullets
    const diagEl = document.getElementById("diagnosisList");
    if (res.diagnosis?.length) {
      diagEl.innerHTML = res.diagnosis
        .map((line) => {
          const idxColon = line.indexOf("：");
          if (idxColon > 0) {
            return `<li><strong>${esc(line.slice(0, idxColon + 1))}</strong>${esc(line.slice(idxColon + 1))}</li>`;
          }
          return `<li>${esc(line)}</li>`;
        })
        .join("");
    }

    // Section 7: All 14 Kronos Live Factors
    renderAllKronosLiveFactors(res.kronos_live_factors);

    // Section 8: Filterable Feature Importance List
    renderFeatureImportanceList();

    requestAnimationFrame(drawAllCanvases);
  }

  function renderStrategySimTable(sim) {
    const tbody = document.getElementById("strategySimTbody");
    if (!sim || !sim.kronos_ema2_asym) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">暂无 T+1 模拟回测数据</td></tr>`;
      return;
    }

    document.getElementById("strategySimSubTitle").textContent =
      `回测区间 ${sim.period}（共 ${sim.days} 个交易日，T 日收盘信号 → T+1 次日开盘扣费成交，日终收盘盯市）`;

    const rows = [
      { tag: "★ 主推荐", tagCls: "primary", rowCls: "row-primary-highlight", name: "Kronos + EMA2 非对称三态", s: sim.kronos_ema2_asym },
      { tag: "并列对照", tagCls: "hybrid", rowCls: "row-parallel-highlight", name: "Kronos + LightGBM 融合三态", s: sim.hybrid_stance },
      { tag: "基座原版", tagCls: "base", rowCls: "", name: "单用 Kronos 对称三态 (±0.6%)", s: sim.pure_kronos_stance },
      { tag: "基准持有", tagCls: "base", rowCls: "", name: "一直持有标的 Buy & Hold", s: sim.buy_and_hold },
    ];

    const bestNet = Math.max(...rows.map((r) => r.s.net_return_pct ?? -999));
    const bestMdd = Math.max(...rows.map((r) => r.s.max_drawdown_pct ?? -999)); // least negative

    tbody.innerHTML = rows
      .map((r) => {
        const s = r.s;
        return `
          <tr class="${r.rowCls}">
            <td><span class="ablation-tag ${r.tagCls}">${esc(r.tag)}</span><strong>${esc(r.name)}</strong></td>
            <td class="code-mono ${s.net_return_pct === bestNet ? "ablation-win" : clsSigned(s.net_return_pct)}"><strong>${fmtSigned(s.net_return_pct, 2, "%")}</strong></td>
            <td class="code-mono ${clsSigned(s.excess_vs_bh_pct)}">${fmtSigned(s.excess_vs_bh_pct, 2, "%")}</td>
            <td class="code-mono ${s.max_drawdown_pct === bestMdd ? "ablation-win" : ""}">${fmtNum(s.max_drawdown_pct, 2, "%")}</td>
            <td class="code-mono">${fmtNum(s.sharpe, 2)}</td>
            <td class="code-mono">${fmtNum(s.exposure_pct, 1, "%")}</td>
            <td class="code-mono">${s.trade_count}次</td>
          </tr>`;
      })
      .join("");
  }

  function renderAblationTable(ab) {
    const em = ab.kronos_ema2 || ab.pure_kronos || {};
    const pk = ab.pure_kronos || {};
    const tr = ab.trad_lgbm || {};
    const hy = ab.hybrid_lgbm || {};

    document.getElementById("ablationSubTitle").textContent =
      `样本外区间 ${ab.oos_period}（共 ${ab.oos_eval_samples} 组真实到期样本，严格 ${ab.embargo_bars} 根 K 线标签隔离）`;

    const allM = [em, pk, tr, hy];
    const bestMae = Math.min(...allM.map((m) => m.mae_pct ?? 999));
    const bestRmse = Math.min(...allM.map((m) => m.rmse_pct ?? 999));
    const bestHit = Math.max(...allM.map((m) => m.hit_rate_pct ?? -1));
    const bestRic = Math.max(...allM.map((m) => m.rank_ic ?? -9));

    const rows = [
      { badge: "★ 主推荐源", tagCls: "primary", rowCls: "row-primary-highlight", name: "Kronos + EMA2 因果降噪", m: em },
      { badge: "基座直出", tagCls: "base", rowCls: "", name: "单用 Kronos 当期直出", m: pk },
      { badge: "并列融合", tagCls: "hybrid", rowCls: "row-parallel-highlight", name: "Kronos + 传统因子 LightGBM", m: hy },
      { badge: "纯传统树", tagCls: "base", rowCls: "", name: "单用传统量价 LightGBM", m: tr },
    ];

    document.getElementById("ablationTbody").innerHTML = rows
      .map((r) => {
        const m = r.m;
        return `
          <tr class="${r.rowCls}">
            <td><span class="ablation-tag ${r.tagCls}">${esc(r.badge)}</span><strong>${esc(r.name)}</strong></td>
            <td class="code-mono ${m.hit_rate_pct === bestHit ? "ablation-win" : ""}">${fmtNum(m.hit_rate_pct, 1, "%")}</td>
            <td class="code-mono ${m.mae_pct === bestMae ? "ablation-win" : ""}">${fmtNum(m.mae_pct, 3, "%")}</td>
            <td class="code-mono ${m.rmse_pct === bestRmse ? "ablation-win" : ""}">${fmtNum(m.rmse_pct, 3, "%")}</td>
            <td class="code-mono">${m.ic !== null && m.ic !== undefined ? fmtSigned(m.ic, 3) : "--"}</td>
            <td class="code-mono ${m.rank_ic === bestRic ? "ablation-win" : ""}"><strong>${m.rank_ic !== null && m.rank_ic !== undefined ? fmtSigned(m.rank_ic, 3) : "--"}</strong></td>
          </tr>`;
      })
      .join("");
  }

  function renderAllKronosLiveFactors(kf) {
    if (!kf) return;
    const items = [
      ["H期预期涨幅", fmtSigned(kf.kronos_ret_h_pct, 2, "%"), clsSigned(kf.kronos_ret_h_pct)],
      ["下1根预期涨幅", fmtSigned(kf.kronos_ret_1_pct, 2, "%"), clsSigned(kf.kronos_ret_1_pct)],
      ["序列趋势斜率", fmtSigned(kf.kronos_slope_pct, 2, "%/根"), clsSigned(kf.kronos_slope_pct)],
      ["未来阳线占比", fmtNum((kf.kronos_up_bar_ratio ?? 0) * 100, 0, "%"), ""],
      ["逐根波动率", fmtNum(kf.kronos_ret_std_pct, 2, "%"), ""],
      ["区间总振幅", fmtNum(kf.kronos_range_pct, 2, "%"), ""],
      ["最大上冲空间", fmtSigned(kf.kronos_upside_pct, 2, "%"), "txt-up"],
      ["最大回撤风险", fmtSigned(kf.kronos_downside_pct, 2, "%"), "txt-down"],
      ["上下行偏度比", fmtSigned(kf.kronos_skew_ratio, 3), clsSigned(kf.kronos_skew_ratio)],
      ["K线实体比例", fmtNum((kf.kronos_body_ratio ?? 0) * 100, 1, "%"), ""],
      ["带方向实体比", fmtSigned(kf.kronos_signed_body, 3), clsSigned(kf.kronos_signed_body)],
      ["上影 / 下影比", `${fmtNum((kf.kronos_upper_wick_ratio ?? 0) * 100, 0, "%")} / ${fmtNum((kf.kronos_lower_wick_ratio ?? 0) * 100, 0, "%")}`, ""],
      ["预测未来均量比", fmtNum(kf.kronos_vol_ratio, 2, "x"), ""],
    ];
    document.getElementById("kronosLiveFactorsGrid").innerHTML = items
      .map(
        ([lbl, val, cls]) => `
        <div class="kr-factor-chip">
          <span>${esc(lbl)}</span>
          <strong class="code-mono ${cls}">${esc(val)}</strong>
        </div>`
      )
      .join("");
  }

  function renderFeatureImportanceList() {
    const res = STATE.lastResult;
    if (!res) return;
    const allList = res.feature_importance?.all_features || res.feature_importance?.top_features || [];
    const filtered = allList.filter((f) => {
      if (STATE.fiFilter === "kronos") return f.group === "kronos";
      if (STATE.fiFilter === "traditional") return f.group === "traditional";
      return true;
    });
    const shown = filtered.slice(0, 20);
    const maxPct = Math.max(0.5, shown[0]?.importance_pct || 1);

    document.getElementById("featureImportanceList").innerHTML = shown
      .map((f) => {
        const isKr = f.group === "kronos";
        const barW = Math.max(2, (f.importance_pct / maxPct) * 100);
        return `
          <div class="fi-row">
            <div class="fi-meta">
              <span class="fi-badge ${isKr ? "kr" : "tr"}">${isKr ? "Kronos" : "传统"}</span>
              <span class="fi-name" title="${esc(f.name)}">${esc(f.label)}</span>
              <span class="code-mono txt-muted" style="font-size:11px">值=${f.live_value !== null ? f.live_value : "--"}</span>
              <strong class="code-mono">${f.importance_pct.toFixed(1)}%</strong>
            </div>
            <div class="fi-bar-track">
              <div class="fi-bar-fill ${isKr ? "kr" : "tr"}" style="inline-size:${barW.toFixed(1)}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  // ── 5. Three High-DPI Interactive Canvases ───────────────────────────────
  function drawAllCanvases() {
    drawForecastCanvas();
    drawOosCumulativeCanvas();
    drawOosComparisonCanvas();
  }

  function drawForecastCanvas() {
    const res = STATE.lastResult;
    const canvas = document.getElementById("kronosForecastCanvas");
    if (!res || !canvas) return;

    const wrap = canvas.parentElement;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const width = Math.max(360, wrap.clientWidth);
    const height = Math.max(380, wrap.clientHeight);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = STATE.theme === "light";
    const pal = isLight
      ? {
          bg: "#ffffff",
          grid: "rgba(15, 23, 42, 0.065)",
          axis: "#475569",
          up: "#dc2626",
          down: "#16a34a",
          sma20: "#2563eb",
          sma50: "#d97706",
          bbFill: "rgba(56, 189, 248, 0.08)",
          futureBg: "rgba(16, 185, 129, 0.045)",
          divider: "#059669",
          fanFill: "rgba(14, 165, 233, 0.12)",
          fanStroke: "rgba(2, 132, 199, 0.36)",
          primaryEma: "#059669",
          kronos: "#9333ea",
          hybrid: "#0284c7",
        }
      : {
          bg: "#090d16",
          grid: "rgba(148, 163, 184, 0.085)",
          axis: "#94a3b8",
          up: "#f43f5e",
          down: "#10b981",
          sma20: "#3b82f6",
          sma50: "#f59e0b",
          bbFill: "rgba(56, 189, 248, 0.075)",
          futureBg: "rgba(16, 185, 129, 0.06)",
          divider: "#10b981",
          fanFill: "rgba(56, 189, 248, 0.14)",
          fanStroke: "rgba(56, 189, 248, 0.42)",
          primaryEma: "#10b981",
          kronos: "#c084fc",
          hybrid: "#38bdf8",
        };

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, width, height);

    const allHist = res.history_bars || [];
    const hist = allHist.slice(Math.max(0, allHist.length - STATE.histBarsToShow));
    const fut = res.forecast?.future_bars || [];
    const totalSlots = hist.length + fut.length;
    if (!totalSlots) return;

    const box = { left: 16, top: 20, right: width - 84, bottom: height - 28 };
    box.w = Math.max(60, box.right - box.left);
    box.h = Math.max(60, box.bottom - box.top);

    let yMin = Infinity;
    let yMax = -Infinity;
    const pushY = (v) => {
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    };
    for (const b of hist) {
      pushY(b.low);
      pushY(b.high);
      pushY(b.sma20);
      pushY(b.sma50);
      if (STATE.showBb) {
        pushY(b.bb_lower);
        pushY(b.bb_upper);
      }
    }
    for (const f of fut) {
      pushY(f.kronos_low);
      pushY(f.kronos_high);
      pushY(f.kronos_ema2_close);
      pushY(f.hybrid_low);
      pushY(f.hybrid_high);
      if (STATE.showFan) {
        pushY(f.q15_price);
        pushY(f.q85_price);
      }
    }
    const ySpan = Math.max(1e-6, yMax - yMin);
    yMin -= ySpan * 0.09;
    yMax += ySpan * 0.12;

    const xForSlot = (slot) => box.left + ((slot + 0.5) / totalSlots) * box.w;
    const yForVal = (v) => box.bottom - ((v - yMin) / Math.max(1e-8, yMax - yMin)) * box.h;
    const stepW = box.w / totalSlots;
    const dig = res.meta.price_digits;
    const cur = res.meta.currency_symbol;

    // Future Zone Shading
    const splitX = box.left + (hist.length / totalSlots) * box.w;
    ctx.fillStyle = pal.futureBg;
    ctx.fillRect(splitX, box.top, box.right - splitX, box.h);

    // Grid & Right Price Axis
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.font = "11px JetBrains Mono, ui-monospace, monospace";
    ctx.fillStyle = pal.axis;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (let g = 0; g <= 6; g++) {
      const y = Math.round(box.top + (box.h * g) / 6) + 0.5;
      ctx.beginPath();
      ctx.moveTo(box.left, y);
      ctx.lineTo(box.right, y);
      ctx.stroke();
      const val = yMax - ((yMax - yMin) * g) / 6;
      ctx.fillText(cur + val.toFixed(dig), box.right + 6, y);
    }

    // Optional Bollinger Band BB20 on History
    if (STATE.showBb && hist.length > 2) {
      const validIdx = [];
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        if (hist[i].bb_upper !== null && hist[i].bb_lower !== null) {
          const x = xForSlot(i);
          const y = yForVal(hist[i].bb_upper);
          if (!validIdx.length) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
          validIdx.push(i);
        }
      }
      if (validIdx.length > 1) {
        for (let k = validIdx.length - 1; k >= 0; k--) {
          const idx = validIdx[k];
          ctx.lineTo(xForSlot(idx), yForVal(hist[idx].bb_lower));
        }
        ctx.closePath();
        ctx.fillStyle = pal.bbFill;
        ctx.fill();
      }
      ctx.restore();
    }

    // Vertical Forecast Divider
    ctx.save();
    ctx.strokeStyle = pal.divider;
    ctx.lineWidth = 1.35;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(splitX, box.top);
    ctx.lineTo(splitX, box.bottom);
    ctx.stroke();
    ctx.fillStyle = pal.divider;
    ctx.font = "700 11.5px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`历史真实 K 线 (${hist.length}根) ◀`, splitX - 7, box.top + 11);
    ctx.textAlign = "left";
    ctx.fillText(`▶ 未来 +${fut.length} 根双引擎预测区`, splitX + 7, box.top + 11);
    ctx.restore();

    // Historical Candlesticks
    const bodyW = Math.max(2, Math.min(15, stepW * 0.7));
    for (let i = 0; i < hist.length; i++) {
      const b = hist[i];
      const x = xForSlot(i);
      const col = b.close >= b.open ? pal.up : pal.down;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(x, yForVal(b.high));
      ctx.lineTo(x, yForVal(b.low));
      ctx.stroke();
      const yO = yForVal(b.open);
      const yC = yForVal(b.close);
      ctx.fillStyle = col;
      ctx.fillRect(x - bodyW / 2, Math.min(yO, yC), bodyW, Math.max(1.4, Math.abs(yC - yO)));
    }

    // SMA20 & SMA50
    const drawHistLine = (key, color, w) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < hist.length; i++) {
        const v = hist[i][key];
        if (v === null || v === undefined) {
          pen = false;
          continue;
        }
        const x = xForSlot(i);
        const y = yForVal(v);
        if (!pen) {
          ctx.moveTo(x, y);
          pen = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    };
    drawHistLine("sma20", pal.sma20, 1.45);
    drawHistLine("sma50", pal.sma50, 1.35);

    if (fut.length && hist.length) {
      const anchorX = xForSlot(hist.length - 1);
      const anchorY = yForVal(hist[hist.length - 1].close);

      // P15 – P85 Fan
      if (STATE.showFan) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(anchorX, anchorY);
        for (let j = 0; j < fut.length; j++) {
          ctx.lineTo(xForSlot(hist.length + j), yForVal(fut[j].q85_price));
        }
        for (let j = fut.length - 1; j >= 0; j--) {
          ctx.lineTo(xForSlot(hist.length + j), yForVal(fut[j].q15_price));
        }
        ctx.closePath();
        ctx.fillStyle = pal.fanFill;
        ctx.fill();
        ctx.strokeStyle = pal.fanStroke;
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 3]);
        ctx.stroke();
        ctx.restore();
      }

      // Ghost Kronos Predicted Candlesticks
      if (STATE.showKronosCandles) {
        for (let j = 0; j < fut.length; j++) {
          const f = fut[j];
          const x = xForSlot(hist.length + j);
          const yO = yForVal(f.kronos_open);
          const yC = yForVal(f.kronos_close);
          ctx.save();
          ctx.globalAlpha = 0.34;
          ctx.strokeStyle = pal.kronos;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(x, yForVal(f.kronos_high));
          ctx.lineTo(x, yForVal(f.kronos_low));
          ctx.stroke();
          ctx.fillStyle = pal.kronos;
          ctx.fillRect(x - bodyW * 0.42, Math.min(yO, yC), bodyW * 0.84, Math.max(1.6, Math.abs(yC - yO)));
          ctx.restore();
        }
      }

      // 1) Raw Kronos Direct Trajectory (Purple Dashed)
      ctx.save();
      ctx.strokeStyle = pal.kronos;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(anchorX, anchorY);
      for (let j = 0; j < fut.length; j++) {
        ctx.lineTo(xForSlot(hist.length + j), yForVal(fut[j].kronos_close));
      }
      ctx.stroke();
      for (let j = 0; j < fut.length; j++) {
        ctx.beginPath();
        ctx.arc(xForSlot(hist.length + j), yForVal(fut[j].kronos_close), 3.0, 0, Math.PI * 2);
        ctx.fillStyle = pal.kronos;
        ctx.fill();
      }
      ctx.restore();

      // 2) Parallel LightGBM Hybrid Trajectory (Sky Blue Solid)
      ctx.save();
      ctx.strokeStyle = pal.hybrid;
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      ctx.moveTo(anchorX, anchorY);
      for (let j = 0; j < fut.length; j++) {
        ctx.lineTo(xForSlot(hist.length + j), yForVal(fut[j].hybrid_close));
      }
      ctx.stroke();
      for (let j = 0; j < fut.length; j++) {
        const x = xForSlot(hist.length + j);
        const y = yForVal(fut[j].hybrid_close);
        ctx.beginPath();
        ctx.arc(x, y, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = pal.hybrid;
        ctx.fill();
      }
      ctx.restore();

      // 3) ★ Primary Recommended: Kronos + EMA2 Smoothed Trajectory (Emerald Solid)
      ctx.save();
      ctx.strokeStyle = pal.primaryEma;
      ctx.lineWidth = 3.1;
      ctx.beginPath();
      ctx.moveTo(anchorX, anchorY);
      for (let j = 0; j < fut.length; j++) {
        const vEma = fut[j].kronos_ema2_close ?? fut[j].kronos_close;
        ctx.lineTo(xForSlot(hist.length + j), yForVal(vEma));
      }
      ctx.stroke();
      for (let j = 0; j < fut.length; j++) {
        const x = xForSlot(hist.length + j);
        const y = yForVal(fut[j].kronos_ema2_close ?? fut[j].kronos_close);
        ctx.beginPath();
        ctx.arc(x, y, 4.7, 0, Math.PI * 2);
        ctx.fillStyle = pal.primaryEma;
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      const lastF = fut[fut.length - 1];
      const lx = xForSlot(hist.length + fut.length - 1);
      const emaLastC = lastF.kronos_ema2_close ?? lastF.kronos_close;
      const emaLastR = lastF.kronos_ema2_ret_pct ?? lastF.kronos_ret_pct;
      const lyEma = yForVal(emaLastC);
      const lyHyb = yForVal(lastF.hybrid_close);

      ctx.font = "800 11.8px JetBrains Mono, ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillStyle = pal.primaryEma;
      const emaLabelY = lyEma <= lyHyb ? Math.max(box.top + 24, lyEma - 11) : Math.min(box.bottom - 10, lyEma + 16);
      ctx.fillText(
        `★EMA2目标 ${cur}${emaLastC.toFixed(dig)} (${fmtSigned(emaLastR, 2, "%")})`,
        Math.min(box.right - 4, lx + 4),
        emaLabelY
      );

      ctx.fillStyle = pal.hybrid;
      const hybLabelY = lyHyb < lyEma ? Math.max(box.top + 24, lyHyb - 11) : Math.min(box.bottom - 10, lyHyb + 16);
      if (Math.abs(hybLabelY - emaLabelY) > 13) {
        ctx.fillText(
          `并列融合 ${cur}${lastF.hybrid_close.toFixed(dig)} (${fmtSigned(lastF.hybrid_ret_pct, 2, "%")})`,
          Math.min(box.right - 4, lx + 4),
          hybLabelY
        );
      }
      ctx.restore();
    }

    // Bottom X-Axis Timestamps
    ctx.fillStyle = pal.axis;
    ctx.font = "11px JetBrains Mono, ui-monospace, monospace";
    ctx.textBaseline = "bottom";
    const tickSlots = [
      0,
      Math.floor(hist.length * 0.25),
      Math.floor(hist.length * 0.5),
      Math.floor(hist.length * 0.75),
      hist.length - 1,
      totalSlots - 1,
    ];
    const seen = new Set();
    for (const sl of tickSlots) {
      if (sl < 0 || sl >= totalSlots || seen.has(sl)) continue;
      seen.add(sl);
      const dStr = sl < hist.length ? hist[sl].date : fut[sl - hist.length].date;
      ctx.textAlign = sl === 0 ? "left" : sl === totalSlots - 1 ? "right" : "center";
      ctx.fillText(dStr, xForSlot(sl), height - 5);
    }

    // Active Crosshair & Readout
    const readoutEl = document.getElementById("forecastCanvasReadout");
    const slot = STATE.hoverSlot !== null ? STATE.hoverSlot : totalSlots - 1;
    if (slot >= 0 && slot < totalSlots) {
      if (STATE.hoverSlot !== null) {
        const hx = Math.round(xForSlot(slot)) + 0.5;
        ctx.save();
        ctx.strokeStyle = pal.axis;
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, box.top);
        ctx.lineTo(hx, box.bottom);
        ctx.stroke();
        ctx.restore();
      }
      if (slot < hist.length) {
        const b = hist[slot];
        readoutEl.innerHTML =
          `<span class="txt-muted">[历史 K 线] ${esc(b.date)}</span>` +
          `<span>O:${cur}${b.open.toFixed(dig)} H:${cur}${b.high.toFixed(dig)} L:${cur}${b.low.toFixed(dig)} C:<strong>${cur}${b.close.toFixed(dig)}</strong></span>` +
          `<span style="color:${pal.sma20}">SMA20:${b.sma20 !== null ? cur + b.sma20.toFixed(dig) : "--"}</span>` +
          `<span style="color:${pal.sma50}">SMA50:${b.sma50 !== null ? cur + b.sma50.toFixed(dig) : "--"}</span>`;
      } else {
        const f = fut[slot - hist.length];
        const emaC = f.kronos_ema2_close ?? f.kronos_close;
        const emaR = f.kronos_ema2_ret_pct ?? f.kronos_ret_pct;
        readoutEl.innerHTML =
          `<span style="color:${pal.divider};font-weight:800">[预测 +${f.step}] ${esc(f.date)}</span>` +
          `<span style="color:${pal.primaryEma};font-weight:800">★EMA2主信号: ${cur}${emaC.toFixed(dig)} (${fmtSigned(emaR, 2, "%")})</span>` +
          `<span style="color:${pal.hybrid}">并列融合: ${cur}${f.hybrid_close.toFixed(dig)} (${fmtSigned(f.hybrid_ret_pct, 2, "%")})</span>` +
          `<span style="color:${pal.kronos}">Kronos直出: ${cur}${f.kronos_close.toFixed(dig)} (${fmtSigned(f.kronos_ret_pct, 2, "%")})</span>`;
      }
    }

    canvas._chartGeometry = { box, totalSlots };
  }

  function drawOosCumulativeCanvas() {
    const res = STATE.lastResult;
    const canvas = document.getElementById("kronosCumCanvas");
    const sim = res?.strategy_sim;
    if (!res || !canvas || !sim?.dates?.length) return;

    const wrap = canvas.parentElement;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const width = Math.max(280, wrap.clientWidth);
    const height = Math.max(190, wrap.clientHeight);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = STATE.theme === "light";
    ctx.fillStyle = isLight ? "#ffffff" : "#090d16";
    ctx.fillRect(0, 0, width, height);

    const dates = sim.dates;
    const navMain = sim.kronos_ema2_asym.nav_net;
    const posMain = sim.kronos_ema2_asym.positions;
    const navHyb = sim.hybrid_stance.nav_net;
    const navKr0 = sim.pure_kronos_stance.nav_net;
    const navBh = sim.buy_and_hold.nav_net;
    const m = dates.length;

    const box = { left: 12, top: 14, right: width - 64, bottom: height - 21 };
    box.w = Math.max(40, box.right - box.left);
    box.h = Math.max(40, box.bottom - box.top);

    const allV = [...navMain, ...navHyb, ...navKr0, ...navBh, 1.0];
    let minV = Math.min(...allV);
    let maxV = Math.max(...allV);
    const pad = Math.max(0.012, (maxV - minV) * 0.12);
    minV -= pad;
    maxV += pad;

    const xAt = (i) => box.left + (i / Math.max(1, m - 1)) * box.w;
    const yAt = (v) => box.bottom - ((v - minV) / Math.max(1e-6, maxV - minV)) * box.h;

    // Shade active holding intervals of Primary Signal (Kronos + EMA2 Asymmetric)
    const stepW = box.w / Math.max(1, m - 1);
    ctx.fillStyle = isLight ? "rgba(5, 150, 105, 0.09)" : "rgba(16, 185, 129, 0.09)";
    for (let i = 0; i < m; i++) {
      if (posMain[i] > 0) {
        const x0 = Math.max(box.left, xAt(i) - stepW * 0.5);
        const x1 = Math.min(box.right, xAt(i) + stepW * 0.5);
        ctx.fillRect(x0, box.top, Math.max(1, x1 - x0), box.h);
      }
    }

    const y1 = Math.round(yAt(1.0)) + 0.5;
    ctx.strokeStyle = isLight ? "rgba(15,23,42,0.18)" : "rgba(148,163,184,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(box.left, y1);
    ctx.lineTo(box.right, y1);
    ctx.stroke();

    const drawNav = (arr, col, wPx, dash) => {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = wPx;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < m; i++) {
        if (i === 0) ctx.moveTo(xAt(i), yAt(arr[i]));
        else ctx.lineTo(xAt(i), yAt(arr[i]));
      }
      ctx.stroke();
      ctx.restore();
    };

    const colMain = isLight ? "#059669" : "#10b981";
    const colHyb = isLight ? "#0284c7" : "#38bdf8";
    const colKr0 = isLight ? "#9333ea" : "#c084fc";
    const colBh = "#f59e0b";

    drawNav(navBh, colBh, 1.8, []);
    drawNav(navKr0, colKr0, 1.4, [3, 3]);
    drawNav(navHyb, colHyb, 1.9, []);
    drawNav(navMain, colMain, 2.7, []);

    ctx.font = "700 10.5px JetBrains Mono, ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const endLabels = [
      [navMain[m - 1], colMain],
      [navHyb[m - 1], colHyb],
      [navKr0[m - 1], colKr0],
      [navBh[m - 1], colBh],
    ];
    for (const [val, col] of endLabels) {
      ctx.fillStyle = col;
      const pctStr = fmtSigned((val - 1.0) * 100, 1, "%");
      ctx.fillText(pctStr, box.right + 4, yAt(val));
    }

    ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
    ctx.font = "10.5px JetBrains Mono, ui-monospace, monospace";
    ctx.textBaseline = "bottom";
    ctx.textAlign = "left";
    ctx.fillText(dates[0], box.left, height - 3);
    ctx.textAlign = "right";
    ctx.fillText(dates[m - 1], box.right, height - 3);

    const idx = STATE.hoverCumIdx !== null ? STATE.hoverCumIdx : m - 1;
    if (idx >= 0 && idx < m) {
      if (STATE.hoverCumIdx !== null) {
        const hx = Math.round(xAt(idx)) + 0.5;
        ctx.save();
        ctx.strokeStyle = "#94a3b8";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, box.top);
        ctx.lineTo(hx, box.bottom);
        ctx.stroke();
        ctx.restore();
      }
      document.getElementById("cumCanvasReadout").innerHTML =
        `<span class="txt-muted">${esc(dates[idx])}</span>` +
        `<span style="color:${colMain};font-weight:800">★EMA2:${fmtSigned((navMain[idx] - 1) * 100, 2, "%")} (${posMain[idx] ? "持多" : "空仓"})</span>` +
        `<span style="color:${colHyb}">融合:${fmtSigned((navHyb[idx] - 1) * 100, 2, "%")}</span>` +
        `<span style="color:${colKr0}">原Kronos:${fmtSigned((navKr0[idx] - 1) * 100, 2, "%")}</span>` +
        `<span style="color:${colBh}">一直持有:${fmtSigned((navBh[idx] - 1) * 100, 2, "%")}</span>`;
    }

    canvas._cumGeom = { box, m };
  }

  function drawOosComparisonCanvas() {
    const res = STATE.lastResult;
    const canvas = document.getElementById("kronosOosCanvas");
    if (!res || !canvas || !res.oos_curve?.dates?.length) return;

    const wrap = canvas.parentElement;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const width = Math.max(280, wrap.clientWidth);
    const height = Math.max(180, wrap.clientHeight);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = STATE.theme === "light";
    ctx.fillStyle = isLight ? "#ffffff" : "#090d16";
    ctx.fillRect(0, 0, width, height);

    const oc = res.oos_curve;
    const emaArr = oc.kronos_ema2_ret_pct || oc.kronos_ret_pct;
    const n = oc.dates.length;
    const box = { left: 12, top: 12, right: width - 54, bottom: height - 20 };
    box.w = Math.max(40, box.right - box.left);
    box.h = Math.max(40, box.bottom - box.top);

    const allVals = [...oc.actual_ret_pct, ...emaArr, ...oc.kronos_ret_pct, ...oc.hybrid_ret_pct, 0];
    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    const pad = Math.max(0.5, (maxV - minV) * 0.12);
    minV -= pad;
    maxV += pad;

    const xAt = (i) => box.left + (i / Math.max(1, n - 1)) * box.w;
    const yAt = (v) => box.bottom - ((v - minV) / Math.max(1e-6, maxV - minV)) * box.h;

    const y0 = Math.round(yAt(0)) + 0.5;
    ctx.strokeStyle = isLight ? "rgba(15,23,42,0.18)" : "rgba(148,163,184,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(box.left, y0);
    ctx.lineTo(box.right, y0);
    ctx.stroke();

    const drawSeries = (arr, color, widthPx, dash) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = widthPx;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xAt(i);
        const y = yAt(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    const colEma = isLight ? "#059669" : "#10b981";
    const colHyb = isLight ? "#0284c7" : "#38bdf8";
    const colKr = isLight ? "#9333ea" : "#c084fc";

    drawSeries(oc.actual_ret_pct, isLight ? "#64748b" : "#94a3b8", 1.4, []);
    drawSeries(oc.kronos_ret_pct, colKr, 1.25, [3, 3]);
    drawSeries(oc.hybrid_ret_pct, colHyb, 1.75, []);
    drawSeries(emaArr, colEma, 2.3, []);

    ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
    ctx.font = "10.5px JetBrains Mono, ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(fmtSigned(maxV, 1, "%"), box.right + 5, box.top + 6);
    ctx.fillText("0%", box.right + 5, y0);
    ctx.fillText(fmtSigned(minV, 1, "%"), box.right + 5, box.bottom - 6);

    ctx.textBaseline = "bottom";
    ctx.textAlign = "left";
    ctx.fillText(oc.dates[0], box.left, height - 3);
    ctx.textAlign = "right";
    ctx.fillText(oc.dates[n - 1], box.right, height - 3);

    const idx = STATE.hoverOosIdx !== null ? STATE.hoverOosIdx : n - 1;
    if (idx >= 0 && idx < n) {
      if (STATE.hoverOosIdx !== null) {
        const hx = Math.round(xAt(idx)) + 0.5;
        ctx.save();
        ctx.strokeStyle = "#94a3b8";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, box.top);
        ctx.lineTo(hx, box.bottom);
        ctx.stroke();
        ctx.restore();
      }
      document.getElementById("oosCanvasReadout").innerHTML =
        `<span class="txt-muted">${esc(oc.dates[idx])}</span>` +
        `<span>真实H期:${fmtSigned(oc.actual_ret_pct[idx], 2, "%")}</span>` +
        `<span style="color:${colEma};font-weight:800">★EMA2:${fmtSigned(emaArr[idx], 2, "%")}</span>` +
        `<span style="color:${colHyb}">融合:${fmtSigned(oc.hybrid_ret_pct[idx], 2, "%")}</span>` +
        `<span style="color:${colKr}">直出:${fmtSigned(oc.kronos_ret_pct[idx], 2, "%")}</span>`;
    }

    canvas._oosGeom = { box, n };
  }

  // ── 6. Event Wiring & Deep-Link Auto-Start ───────────────────────────────
  function wireInteractions() {
    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      applyTheme(STATE.theme === "dark" ? "light" : "dark");
    });

    for (const radio of document.querySelectorAll('input[name="pred_market"]')) {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          STATE.market = radio.value;
          syncMarketControls(true);
        }
      });
    }

    document.getElementById("predQuickChips").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-pick-symbol]");
      if (!btn) return;
      const input = document.getElementById("predSymbolInput");
      input.value = btn.dataset.pickSymbol;
      input.setCustomValidity("");
      input.removeAttribute("aria-invalid");
      highlightActiveQuickChip();
      triggerPrediction();
    });

    document.getElementById("kronosPredictForm").addEventListener("submit", (e) => {
      e.preventDefault();
      triggerPrediction();
    });

    // History bars zoom buttons (sync aria-pressed)
    for (const btn of document.querySelectorAll("[data-hist-bars]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-hist-bars]")) {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-pressed", String(isAct));
        }
        STATE.histBarsToShow = Number(btn.dataset.histBars) || 85;
        drawForecastCanvas();
      });
    }

    // Chart overlay toggles (sync aria-pressed)
    const bbBtn = document.getElementById("togglePredBbBtn");
    bbBtn.addEventListener("click", () => {
      STATE.showBb = !STATE.showBb;
      bbBtn.classList.toggle("active", STATE.showBb);
      bbBtn.setAttribute("aria-pressed", String(STATE.showBb));
      drawForecastCanvas();
    });

    const krBtn = document.getElementById("togglePredKronosCandlesBtn");
    krBtn.addEventListener("click", () => {
      STATE.showKronosCandles = !STATE.showKronosCandles;
      krBtn.classList.toggle("active", STATE.showKronosCandles);
      krBtn.setAttribute("aria-pressed", String(STATE.showKronosCandles));
      drawForecastCanvas();
    });

    const fanBtn = document.getElementById("togglePredFanBtn");
    fanBtn.addEventListener("click", () => {
      STATE.showFan = !STATE.showFan;
      fanBtn.classList.toggle("active", STATE.showFan);
      fanBtn.setAttribute("aria-pressed", String(STATE.showFan));
      drawForecastCanvas();
    });

    // Feature importance group filter (sync aria-pressed)
    for (const btn of document.querySelectorAll("[data-fi-filter]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-fi-filter]")) {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-pressed", String(isAct));
        }
        STATE.fiFilter = btn.dataset.fiFilter;
        renderFeatureImportanceList();
      });
    }

    // Main forecast canvas hover
    const fcCanvas = document.getElementById("kronosForecastCanvas");
    fcCanvas.addEventListener("mousemove", (e) => {
      const geom = fcCanvas._chartGeometry;
      if (!geom || !STATE.lastResult) return;
      const rect = fcCanvas.getBoundingClientRect();
      const ratio = (e.clientX - rect.left - geom.box.left) / Math.max(1, geom.box.w);
      const slot = Math.max(0, Math.min(geom.totalSlots - 1, Math.floor(ratio * geom.totalSlots)));
      if (slot !== STATE.hoverSlot) {
        STATE.hoverSlot = slot;
        drawForecastCanvas();
      }
    });
    fcCanvas.addEventListener("mouseleave", () => {
      if (STATE.hoverSlot !== null) {
        STATE.hoverSlot = null;
        drawForecastCanvas();
      }
    });

    // T+1 Cumulative NAV canvas hover
    const cumCanvas = document.getElementById("kronosCumCanvas");
    cumCanvas.addEventListener("mousemove", (e) => {
      const geom = cumCanvas._cumGeom;
      if (!geom || !STATE.lastResult) return;
      const rect = cumCanvas.getBoundingClientRect();
      const ratio = (e.clientX - rect.left - geom.box.left) / Math.max(1, geom.box.w);
      const idx = Math.max(0, Math.min(geom.m - 1, Math.round(ratio * (geom.m - 1))));
      if (idx !== STATE.hoverCumIdx) {
        STATE.hoverCumIdx = idx;
        drawOosCumulativeCanvas();
      }
    });
    cumCanvas.addEventListener("mouseleave", () => {
      if (STATE.hoverCumIdx !== null) {
        STATE.hoverCumIdx = null;
        drawOosCumulativeCanvas();
      }
    });

    // OOS tracking canvas hover
    const oosCanvas = document.getElementById("kronosOosCanvas");
    oosCanvas.addEventListener("mousemove", (e) => {
      const geom = oosCanvas._oosGeom;
      if (!geom || !STATE.lastResult) return;
      const rect = oosCanvas.getBoundingClientRect();
      const ratio = (e.clientX - rect.left - geom.box.left) / Math.max(1, geom.box.w);
      const idx = Math.max(0, Math.min(geom.n - 1, Math.round(ratio * (geom.n - 1))));
      if (idx !== STATE.hoverOosIdx) {
        STATE.hoverOosIdx = idx;
        drawOosComparisonCanvas();
      }
    });
    oosCanvas.addEventListener("mouseleave", () => {
      if (STATE.hoverOosIdx !== null) {
        STATE.hoverOosIdx = null;
        drawOosComparisonCanvas();
      }
    });

    window.addEventListener("resize", () => {
      if (STATE.lastResult) drawAllCanvases();
    });
  }

  async function init() {
    applyTheme(STATE.theme);
    wireSymbolAutocomplete();
    wireInteractions();
    refreshKronosStatus();

    const qs = new URLSearchParams(window.location.search);
    const qMarket = qs.get("market");
    const qSymbol = qs.get("symbol");
    const qTf = qs.get("tf");
    const qHorizon = qs.get("horizon");
    const qModel = qs.get("model");

    if (qMarket === "crypto") {
      STATE.market = "crypto";
      document.getElementById("predMktCc").checked = true;
    } else {
      STATE.market = "cnstock";
      document.getElementById("predMktCn").checked = true;
    }

    await loadForecastTargets();

    if (qSymbol) {
      document.getElementById("predSymbolInput").value = qSymbol.trim();
    }
    if (qTf && STATE.market === "crypto") {
      const tfSel = document.getElementById("predTimeframeSelect");
      if ([...tfSel.options].some((o) => o.value === qTf)) tfSel.value = qTf;
    }
    if (qHorizon) {
      const hSel = document.getElementById("predHorizonSelect");
      if ([...hSel.options].some((o) => o.value === qHorizon)) hSel.value = qHorizon;
    }
    if (qModel) {
      const mSel = document.getElementById("predModelSelect");
      if ([...mSel.options].some((o) => o.value === qModel)) mSel.value = qModel;
    }
    highlightActiveQuickChip();

    // Auto-run initial forecast so the 4K terminal opens populated
    triggerPrediction();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
