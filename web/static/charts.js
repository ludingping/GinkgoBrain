/**
 * GinkgoBrain High-DPI Categorized Financial Chart Engine (v2)
 * - Dominant K-Line Hero Stage (with switchable overlays: Long MA / Donchian / Bollinger / Volume Dir)
 * - Categorized Indicator Cards with instant intra-category Tab switching & optional Stack-All mode
 * - 60fps Synchronized Crosshair, Zoom, Pan & Click-to-Lock across all visible charts
 */
(function () {
  "use strict";

  const PALETTES = {
    dark: {
      bg: "#0e141f",
      grid: "rgba(148, 163, 184, 0.12)",
      axisText: "#8396b3",
      closeLine: "#f1f5f9",
      up: "#f43f5e",
      down: "#10b981",
      neutral: "#94a3b8",
      crosshair: "rgba(147, 197, 253, 0.76)",
      lockedLine: "#fbbf24",
      pillBg: "#1e293b",
      pillBorder: "#475569",
      pillText: "#f8fafc",
      runs: {
        bull: "rgba(244, 63, 94, 0.095)",
        bear: "rgba(16, 185, 129, 0.095)",
        neutral: "rgba(148, 163, 184, 0.045)",
        range_mom: "rgba(168, 85, 247, 0.12)",
        vol_trend: "rgba(251, 146, 60, 0.12)",
        vol_range: "rgba(56, 189, 248, 0.13)",
      },
      markerStroke: "#0b1019",
    },
    light: {
      bg: "#ffffff",
      grid: "rgba(15, 23, 42, 0.08)",
      axisText: "#64748b",
      closeLine: "#0f172a",
      up: "#d62728",
      down: "#1e8e3e",
      neutral: "#64748b",
      crosshair: "rgba(37, 99, 235, 0.68)",
      lockedLine: "#d97706",
      pillBg: "#0f172a",
      pillBorder: "#334155",
      pillText: "#ffffff",
      runs: {
        bull: "rgba(214, 39, 40, 0.085)",
        bear: "rgba(44, 160, 44, 0.085)",
        neutral: "rgba(127, 127, 127, 0.05)",
        range_mom: "rgba(148, 103, 189, 0.11)",
        vol_trend: "rgba(255, 127, 14, 0.10)",
        vol_range: "rgba(31, 119, 180, 0.11)",
      },
      markerStroke: "#ffffff",
    },
  };

  const KLINE_OVERLAYS = {
    ma: {
      title: "前复权日 K 线 + 长均线族 (SMA20 / 50 / 200 / 250)",
      runKey: "long_direction",
      runKind: "dir",
      bandFill: null,
      signalKey: "long_signal",
      lines: [
        { key: "sma20", label: "MA20", color: "#3b82f6", width: 1.35, digits: 2 },
        { key: "sma50", label: "MA50", color: "#f59e0b", width: 1.35, digits: 2 },
        { key: "sma200", label: "MA200", color: "#a855f7", width: 1.65, digits: 2 },
        { key: "sma250", label: "MA250", color: "#ec4899", width: 1.25, digits: 2 },
      ],
    },
    donchian: {
      title: "前复权日 K 线 + 唐奇安 20 日突破通道",
      runKey: "donchian_direction",
      runKind: "dir",
      bandFill: { upper: "donchian_upper20", lower: "donchian_lower20", color: "rgba(148,163,184,0.11)" },
      signalKey: "donchian_signal",
      lines: [
        { key: "donchian_upper20", label: "DonUp20", color: "UP", width: 1.4, digits: 2 },
        { key: "donchian_middle20", label: "DonMid20", color: "#94a3b8", width: 1.1, dash: [4, 3], digits: 2 },
        { key: "donchian_lower20", label: "DonLow20", color: "DOWN", width: 1.4, digits: 2 },
        { key: "sma200", label: "MA200", color: "#a855f7", width: 1.2, dash: [2, 2], digits: 2 },
      ],
    },
    bollinger: {
      title: "前复权日 K 线 + 布林带 (BB20 ±2σ · 波动扩张/压缩背景)",
      runKey: "volatility_regime",
      runKind: "vol",
      bandFill: { upper: "bb_upper", lower: "bb_lower", color: "rgba(56,189,248,0.10)" },
      signalKey: null,
      lines: [
        { key: "bb_upper", label: "BB+2σ", color: "UP", width: 1.35, digits: 2 },
        { key: "bb_middle", label: "BBMid20", color: "#3b82f6", width: 1.3, digits: 2 },
        { key: "bb_lower", label: "BB-2σ", color: "DOWN", width: 1.35, digits: 2 },
        { key: "sma200", label: "MA200", color: "#a855f7", width: 1.15, dash: [3, 3], digits: 2 },
      ],
    },
    volume_dir: {
      title: "前复权日 K 线 + 20 日量价同向确认背景 & 切换起点",
      runKey: "volume_direction",
      runKind: "dir",
      bandFill: null,
      signalKey: "volume_signal",
      lines: [
        { key: "sma20", label: "MA20", color: "#3b82f6", width: 1.3, digits: 2 },
        { key: "sma50", label: "MA50", color: "#f59e0b", width: 1.25, digits: 2 },
        { key: "sma200", label: "MA200", color: "#a855f7", width: 1.5, digits: 2 },
      ],
    },
  };

  function fmtAxisNum(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const av = Math.abs(v);
    if (av >= 1e8) return (v / 1e8).toFixed(2) + "亿";
    if (av >= 1e4) return (v / 1e4).toFixed(1) + "万";
    if (av >= 100) return v.toFixed(1);
    if (av >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function fmtVal(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    return v.toFixed(digits) + suffix;
  }

  const PANEL_SPECS = [
    // ── Hero Stage: Always-visible Large K-Line + Attached Volume ───────────
    {
      id: "hero_kline",
      host: "hostKlineHero",
      group: null,
      tabKey: null,
      isHeroKline: true,
      title: KLINE_OVERLAYS.ma.title,
      weight: 3.5,
      priceScale: true,
      showPositionLines: true,
      candles: true,
      runKey: KLINE_OVERLAYS.ma.runKey,
      runKind: KLINE_OVERLAYS.ma.runKind,
      bandFill: KLINE_OVERLAYS.ma.bandFill,
      signalKey: KLINE_OVERLAYS.ma.signalKey,
      lines: KLINE_OVERLAYS.ma.lines,
    },
    {
      id: "hero_vol",
      host: "hostKlineHero",
      group: null,
      tabKey: null,
      title: "成交量 + 20日均量线 (黄点=停牌日)",
      weight: 1.0,
      showXAxis: true,
      volumeBars: true,
      lines: [{ key: "vol_ma20", label: "VMA20", color: "#f59e0b", width: 1.25, digits: 0 }],
    },

    // ── Direction Sub-Chart Group (dirSub) ──────────────────────────────────
    {
      id: "dir_macd",
      host: "hostDirSub",
      group: "dirSub",
      tabKey: "dir_macd",
      defaultActive: true,
      title: "MACD (12,26,9) · DIF / DEA / 2×Hist",
      weight: 1,
      showXAxis: true,
      runKey: "macd_direction",
      runKind: "dir",
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      histKey: "macd_hist",
      lines: [
        { key: "dif", label: "DIF", color: "#3b82f6", width: 1.4, digits: 3 },
        { key: "dea", label: "DEA", color: "#f59e0b", width: 1.4, digits: 3 },
      ],
      signalKey: "macd_signal",
    },
    {
      id: "dir_slope",
      host: "hostDirSub",
      group: "dirSub",
      tabKey: "dir_slope",
      defaultActive: false,
      title: "SMA200 20日斜率 (%) · 长均线自身方向",
      weight: 1,
      showXAxis: true,
      runKey: "long_direction",
      runKind: "dir",
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "sma200_slope20_pct", label: "SMA200斜率20d", color: "#a855f7", width: 1.5, digits: 2, suffix: "%" }],
    },
    {
      id: "dir_donchian",
      host: "hostDirSub",
      group: "dirSub",
      tabKey: "dir_donchian",
      defaultActive: false,
      title: "唐奇安通道 (20日上/中/下轨 + 突破持续背景)",
      weight: 1,
      priceScale: true,
      showPositionLines: true,
      showXAxis: true,
      runKey: "donchian_direction",
      runKind: "dir",
      bandFill: { upper: "donchian_upper20", lower: "donchian_lower20", color: "rgba(148,163,184,0.11)" },
      lines: [
        { key: "close", label: "Close", color: "CLOSE", width: 1.35, digits: 2 },
        { key: "donchian_upper20", label: "Up20", color: "UP", width: 1.25, digits: 2 },
        { key: "donchian_middle20", label: "Mid20", color: "#94a3b8", width: 1.0, dash: [3, 3], digits: 2 },
        { key: "donchian_lower20", label: "Low20", color: "DOWN", width: 1.25, digits: 2 },
      ],
      signalKey: "donchian_signal",
    },

    // ── Category A: Momentum Group (momentum) ───────────────────────────────
    {
      id: "mom_rsi",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_rsi",
      defaultActive: true,
      title: "RSI14 (30/50/70 参考线) · ▲底背离 / ▼顶背离",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 100],
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [
        { y: 70, color: "UP", dash: [4, 3] },
        { y: 50, color: "#64748b", dash: [] },
        { y: 30, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "rsi14", label: "RSI14", color: "#38bdf8", width: 1.5, digits: 2 }],
      divKey: "rsi_div",
    },
    {
      id: "mom_kdj",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_kdj",
      defaultActive: false,
      title: "KDJ (9,3,3 · 20/80 参考线) · K值摆动背离",
      weight: 1,
      showXAxis: true,
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [
        { y: 80, color: "UP", dash: [4, 3] },
        { y: 50, color: "#64748b", dash: [2, 3] },
        { y: 20, color: "DOWN", dash: [4, 3] },
      ],
      lines: [
        { key: "kdj_k", label: "K(9)", color: "#3b82f6", width: 1.45, digits: 1 },
        { key: "kdj_d", label: "D(9)", color: "#f59e0b", width: 1.45, digits: 1 },
        { key: "kdj_j", label: "J=3K−2D", color: "#c084fc", width: 1.05, digits: 1 },
      ],
      divKey: "kdj_div",
    },
    {
      id: "mom_cci",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_cci",
      defaultActive: false,
      title: "CCI20 (±100 统计异常参考) · 摆动背离",
      weight: 1,
      showXAxis: true,
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [
        { y: 100, color: "UP", dash: [4, 3] },
        { y: 0, color: "#64748b", dash: [] },
        { y: -100, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "cci20", label: "CCI20", color: "#fb923c", width: 1.5, digits: 1 }],
      divKey: "cci_div",
    },
    {
      id: "mom_roc",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_roc",
      defaultActive: false,
      title: "ROC20 (20日价格变化率 %) · 摆动背离",
      weight: 1,
      showXAxis: true,
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "roc20", label: "ROC20", color: "#c084fc", width: 1.5, digits: 2, suffix: "%" }],
      divKey: "roc_div",
    },

    // ── Category B: Regime State Group (regime) ─────────────────────────────
    {
      id: "reg_adx",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_adx",
      defaultActive: true,
      title: "ADX14 趋势强度 (20/25/40) & +DI / −DI 方向对照",
      weight: 1,
      showXAxis: true,
      hlines: [
        { y: 40, color: "#eab308", dash: [4, 3] },
        { y: 25, color: "#64748b", dash: [4, 3] },
        { y: 20, color: "#64748b", dash: [2, 3] },
      ],
      lines: [
        { key: "adx14", label: "ADX14", color: "CLOSE", width: 1.65, digits: 2 },
        { key: "plus_di", label: "+DI", color: "UP", width: 1.25, digits: 2 },
        { key: "minus_di", label: "−DI", color: "DOWN", width: 1.25, digits: 2 },
      ],
    },
    {
      id: "reg_chop",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_chop",
      defaultActive: false,
      title: "CHOP14 震荡指数 (>61.8 震荡参考 / <38.2 趋势参考)",
      weight: 1,
      showXAxis: true,
      hlines: [
        { y: 61.8, color: "#fb923c", dash: [5, 3] },
        { y: 38.2, color: "#38bdf8", dash: [5, 3] },
      ],
      lines: [{ key: "chop14", label: "CHOP14", color: "#c084fc", width: 1.55, digits: 2 }],
    },
    {
      id: "reg_eff",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_eff",
      defaultActive: false,
      title: "路径效率 Kaufman ER10 & 垂直水平滤波 VHF20 (越高越顺畅)",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 1],
      lines: [
        { key: "er10", label: "Kaufman ER10", color: "#38bdf8", width: 1.5, digits: 3 },
        { key: "vhf20", label: "VHF20", color: "#f59e0b", width: 1.4, digits: 3 },
      ],
    },
    {
      id: "reg_slope",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_ols",
      defaultActive: false,
      title: "20日 Log-Close OLS 回归斜率 (bp/day)",
      weight: 1,
      showXAxis: false,
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "reg_slope20_bp", label: "斜率(bp/d)", color: "#3b82f6", width: 1.45, digits: 1, suffix: "bp" }],
    },
    {
      id: "reg_r2",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_ols",
      defaultActive: false,
      title: "20日对数回归拟合质量 R² (0.2 / 0.5 参考)",
      weight: 0.9,
      showXAxis: true,
      fixedY: [0, 1],
      hlines: [
        { y: 0.5, color: "#10b981", dash: [4, 3] },
        { y: 0.2, color: "#64748b", dash: [3, 3] },
      ],
      lines: [{ key: "reg_r2_20", label: "R²", color: "#eab308", width: 1.45, digits: 3 }],
    },

    // ── Category C: Volatility Group (volatility) ───────────────────────────
    {
      id: "vol_bwrank",
      host: "hostVolatility",
      group: "volatility",
      tabKey: "vol_bwrank",
      defaultActive: true,
      title: "BandWidth 126日滚动分位 (≤0.10 Squeeze · ●起点 / ✕终点)",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 1.02],
      runKey: "volatility_regime",
      runKind: "vol",
      hlines: [{ y: 0.1, color: "UP", dash: [5, 3] }],
      lines: [{ key: "bb_width_rank126", label: "BW分位126d", color: "#eab308", width: 1.5, digits: 3 }],
      volEvents: true,
    },
    {
      id: "vol_pctb",
      host: "hostVolatility",
      group: "volatility",
      tabKey: "vol_pctb",
      defaultActive: false,
      title: "布林 %B (0—1 带内边界)",
      weight: 1,
      showXAxis: false,
      runKey: "volatility_regime",
      runKind: "vol",
      hlines: [
        { y: 1, color: "UP", dash: [4, 3] },
        { y: 0.5, color: "#64748b", dash: [2, 3] },
        { y: 0, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "bb_pct_b", label: "%B", color: "#38bdf8", width: 1.45, digits: 3 }],
    },
    {
      id: "vol_bw",
      host: "hostVolatility",
      group: "volatility",
      tabKey: "vol_pctb",
      defaultActive: false,
      title: "布林相对带宽 BandWidth (%)",
      weight: 0.9,
      showXAxis: true,
      runKey: "volatility_regime",
      runKind: "vol",
      lines: [{ key: "bb_width_pct", label: "BandWidth", color: "#c084fc", width: 1.4, digits: 2, suffix: "%" }],
    },
    {
      id: "vol_natr",
      host: "hostVolatility",
      group: "volatility",
      tabKey: "vol_natr",
      defaultActive: false,
      title: "相对真实波动幅度 NATR14 (ATR14 / Close %)",
      weight: 1,
      showXAxis: true,
      runKey: "volatility_regime",
      runKind: "vol",
      lines: [{ key: "natr14", label: "NATR14", color: "#fb923c", width: 1.5, digits: 2, suffix: "%" }],
    },
    {
      id: "vol_bb",
      host: "hostVolatility",
      group: "volatility",
      tabKey: "vol_bb",
      defaultActive: false,
      title: "布林带独立视图 (BB20 ±2σ + 收盘价)",
      weight: 1,
      priceScale: true,
      showPositionLines: true,
      showXAxis: true,
      runKey: "volatility_regime",
      runKind: "vol",
      bandFill: { upper: "bb_upper", lower: "bb_lower", color: "rgba(56,189,248,0.10)" },
      lines: [
        { key: "close", label: "Close", color: "CLOSE", width: 1.35, digits: 2 },
        { key: "bb_upper", label: "BB+2σ", color: "UP", width: 1.2, digits: 2 },
        { key: "bb_middle", label: "BBMid20", color: "#3b82f6", width: 1.2, digits: 2 },
        { key: "bb_lower", label: "BB-2σ", color: "DOWN", width: 1.2, digits: 2 },
      ],
    },

    // ── Category D: Volume Confirmation Group (volume) ──────────────────────
    {
      id: "vlm_obv",
      host: "hostVolume",
      group: "volume",
      tabKey: "vlm_obv",
      defaultActive: true,
      title: "OBV 累积能量潮 · 20日量价牛熊背景 & 顶底背离",
      weight: 1,
      showXAxis: true,
      runKey: "volume_direction",
      runKind: "dir",
      lines: [{ key: "obv", label: "OBV", color: "#3b82f6", width: 1.5, digits: 0 }],
      divKey: "obv_div",
    },
    {
      id: "vlm_mfi",
      host: "hostVolume",
      group: "volume",
      tabKey: "vlm_mfi",
      defaultActive: false,
      title: "MFI14 资金流量指标 (20/50/80) · 量价顶底背离",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 100],
      runKey: "volume_direction",
      runKind: "dir",
      hlines: [
        { y: 80, color: "UP", dash: [4, 3] },
        { y: 50, color: "#64748b", dash: [] },
        { y: 20, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "mfi14", label: "MFI14", color: "#c084fc", width: 1.5, digits: 2 }],
      divKey: "mfi_div",
    },
    {
      id: "vlm_ratio",
      host: "hostVolume",
      group: "volume",
      tabKey: "vlm_ratio",
      defaultActive: false,
      title: "20日量比 (当日成交量 / 20日均量 · 1x/2x 参考线)",
      weight: 1,
      showXAxis: true,
      runKey: "volume_direction",
      runKind: "dir",
      hlines: [
        { y: 2.0, color: "UP", dash: [5, 3] },
        { y: 1.0, color: "#64748b", dash: [] },
      ],
      lines: [{ key: "volume_ratio20", label: "量比20d", color: "#f59e0b", width: 1.5, digits: 2, suffix: "x" }],
    },
  ];

  class MultiPanelChartBoard {
    constructor(options) {
      this.onCursorChange = options.onCursorChange || (() => {});
      this.onDayLock = options.onDayLock || (() => {});
      this.theme = "dark";
      this.priceScale = "log";
      this.showPositionLines = true;
      this.showHeroTrades = true;
      this.klineOverlayMode = "ma";
      this.payload = null;
      this.panels = [];

      // Group Tab state: active tabKey per group + whether group is stacked ("并排全看")
      this.activeTabs = {
        dirSub: "dir_macd",
        momentum: "mom_rsi",
        regime: "reg_adx",
        volatility: "vol_bwrank",
        volume: "vlm_obv",
      };
      this.stackedGroups = new Set();

      this.startIdx = 0;
      this.endIdx = 0;
      this.hoverIdx = null;
      this.hoverPanelId = null;
      this.hoverY = null;
      this.lockedIdx = null;

      this.isDragging = false;
      this.dragMoved = false;
      this.dragStartX = 0;
      this.dragStartRange = [0, 0];

      this._initDOM();
      this._applyVisibility();
      this._bindResize();
    }

    _palette() {
      return PALETTES[this.theme] || PALETTES.dark;
    }

    _resolveColor(token) {
      const p = this._palette();
      if (token === "CLOSE") return p.closeLine;
      if (token === "UP") return p.up;
      if (token === "DOWN") return p.down;
      return token;
    }

    _initDOM() {
      for (const spec of PANEL_SPECS) {
        const host = document.getElementById(spec.host);
        if (!host) continue;

        const panelEl = document.createElement("div");
        panelEl.className = "chart-panel";
        panelEl.style.flex = `${spec.weight} 1 0px`;

        const headEl = document.createElement("div");
        headEl.className = "panel-header";

        const titleEl = document.createElement("span");
        titleEl.className = "panel-title";
        titleEl.textContent = spec.title;

        const readoutEl = document.createElement("div");
        readoutEl.className = "panel-readout";

        headEl.append(titleEl, readoutEl);

        const wrapEl = document.createElement("div");
        wrapEl.className = "panel-canvas-wrap";

        const baseCanvas = document.createElement("canvas");
        const overCanvas = document.createElement("canvas");
        wrapEl.append(baseCanvas, overCanvas);

        panelEl.append(headEl, wrapEl);
        host.appendChild(panelEl);

        const panelObj = {
          spec: { ...spec },
          panelEl,
          titleEl,
          readoutEl,
          wrapEl,
          baseCanvas,
          overCanvas,
          baseCtx: baseCanvas.getContext("2d"),
          overCtx: overCanvas.getContext("2d"),
          visible: true,
          width: 0,
          height: 0,
          yMin: 0,
          yMax: 1,
          useLog: false,
        };
        this._attachEvents(panelObj);
        this.panels.push(panelObj);
      }
    }

    _applyVisibility() {
      for (const p of this.panels) {
        const g = p.spec.group;
        if (!g) {
          p.visible = true;
          p.panelEl.hidden = false;
          continue;
        }
        const isStacked = this.stackedGroups.has(g);
        const isVis = isStacked || this.activeTabs[g] === p.spec.tabKey;
        p.visible = isVis;
        p.panelEl.hidden = !isVis;
      }
    }

    setGroupTab(group, tabKey) {
      if (!group || !tabKey) return;
      this.activeTabs[group] = tabKey;
      // Exit stack-all mode for this group when user explicitly selects a tab
      this.stackedGroups.delete(group);
      this._applyVisibility();
      this.resizeAndDraw();
    }

    setGroupStack(group, shouldStack) {
      if (!group) return false;
      if (shouldStack) {
        this.stackedGroups.add(group);
      } else {
        this.stackedGroups.delete(group);
      }
      this._applyVisibility();
      this.resizeAndDraw();
      return this.stackedGroups.has(group);
    }

    toggleGroupStack(group) {
      if (!group) return false;
      return this.setGroupStack(group, !this.stackedGroups.has(group));
    }

    setKlineOverlay(mode) {
      const cfg = KLINE_OVERLAYS[mode] || KLINE_OVERLAYS.ma;
      this.klineOverlayMode = mode;
      const hero = this.panels.find((p) => p.spec.isHeroKline);
      if (!hero) return;
      hero.spec.title = cfg.title;
      hero.spec.runKey = cfg.runKey;
      hero.spec.runKind = cfg.runKind;
      hero.spec.bandFill = cfg.bandFill;
      hero.spec.signalKey = cfg.signalKey;
      hero.spec.lines = cfg.lines;
      hero.titleEl.textContent = cfg.title;
      this._drawPanelBase(hero);
      this._drawPanelOverlay(hero, this.activeInspectIndex());
      this._updatePanelHeaderReadout(hero, this.activeInspectIndex());
    }

    _bindResize() {
      const grid = document.getElementById("chartsGrid");
      if (!grid) return;
      let raf = 0;
      const ro = new ResizeObserver(() => {
        if (raf) cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => this.resizeAndDraw());
      });
      ro.observe(grid);
      window.addEventListener("resize", () => {
        if (raf) cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => this.resizeAndDraw());
      });
    }

    setData(payload) {
      this.payload = payload;
      this.lockedIdx = null;
      this.hoverIdx = null;
      if (payload && payload.has_kline && payload.series && payload.series.dates.length) {
        this.startIdx = 0;
        this.endIdx = payload.series.dates.length - 1;
      } else {
        this.startIdx = 0;
        this.endIdx = 0;
      }
      this.resizeAndDraw();
    }

    setTheme(theme) {
      this.theme = theme === "light" ? "light" : "dark";
      this.drawAllBase();
      this.drawAllOverlays();
    }

    setPriceScale(mode) {
      this.priceScale = mode === "linear" ? "linear" : "log";
      this.drawAllBase();
      this.drawAllOverlays();
    }

    setShowPositionLines(flag) {
      this.showPositionLines = Boolean(flag);
      this.drawAllBase();
    }

    setShowHeroTrades(flag) {
      this.showHeroTrades = Boolean(flag);
      const hero = this.panels.find((p) => p.spec.isHeroKline);
      if (hero) {
        this._drawPanelBase(hero);
        this._drawPanelOverlay(hero, this.activeInspectIndex());
        this._updatePanelHeaderReadout(hero, this.activeInspectIndex());
      }
    }

    resetZoom() {
      if (!this.payload || !this.payload.has_kline) return;
      this.startIdx = 0;
      this.endIdx = this.payload.series.dates.length - 1;
      this.drawAllBase();
      this.drawAllOverlays();
    }

    lockDay(index, clientX = null, clientY = null) {
      if (!this.payload || !this.payload.has_kline) return;
      const total = this.payload.series.dates.length;
      if (index === null || index < 0 || index >= total) {
        this.lockedIdx = null;
      } else {
        this.lockedIdx = index;
        if (index < this.startIdx || index > this.endIdx) {
          const span = Math.max(40, this.endIdx - this.startIdx);
          this.startIdx = Math.max(0, Math.floor(index - span / 2));
          this.endIdx = Math.min(total - 1, this.startIdx + span);
          this.drawAllBase();
        }
      }
      this.drawAllOverlays();
      this.onDayLock(this.lockedIdx, clientX, clientY);
      this.onCursorChange(this.activeInspectIndex());
    }

    activeInspectIndex() {
      if (!this.payload || !this.payload.has_kline) return null;
      if (this.lockedIdx !== null) return this.lockedIdx;
      if (this.hoverIdx !== null) return this.hoverIdx;
      return this.payload.series.dates.length - 1;
    }

    resizeAndDraw() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      for (const p of this.panels) {
        if (!p.visible) continue;
        const rect = p.wrapEl.getBoundingClientRect();
        const w = Math.max(10, Math.floor(rect.width));
        const h = Math.max(10, Math.floor(rect.height));
        p.width = w;
        p.height = h;
        for (const c of [p.baseCanvas, p.overCanvas]) {
          if (c.width !== Math.floor(w * dpr) || c.height !== Math.floor(h * dpr)) {
            c.width = Math.floor(w * dpr);
            c.height = Math.floor(h * dpr);
          }
        }
        p.baseCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        p.overCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      this.drawAllBase();
      this.drawAllOverlays();
    }

    _plotBox(p) {
      const left = 8;
      const right = p.width - 58;
      const top = 7;
      const bottom = p.height - (p.spec.showXAxis ? 20 : 6);
      return { left, right, top, bottom, w: Math.max(10, right - left), h: Math.max(10, bottom - top) };
    }

    _xForIndex(idx, box) {
      const count = Math.max(1, this.endIdx - this.startIdx + 1);
      return box.left + ((idx - this.startIdx + 0.5) / count) * box.w;
    }

    _indexForX(x, box) {
      if (!this.payload || !this.payload.has_kline) return null;
      const count = Math.max(1, this.endIdx - this.startIdx + 1);
      const ratio = (x - box.left) / box.w;
      const raw = Math.floor(ratio * count) + this.startIdx;
      return Math.max(this.startIdx, Math.min(this.endIdx, raw));
    }

    _yForVal(val, p, box) {
      const t = p.useLog ? Math.log(Math.max(val, 1e-8)) : val;
      const ratio = (t - p.yMin) / Math.max(1e-12, p.yMax - p.yMin);
      return box.bottom - ratio * box.h;
    }

    _valForY(y, p, box) {
      const ratio = (box.bottom - y) / Math.max(1, box.h);
      const t = p.yMin + ratio * (p.yMax - p.yMin);
      return p.useLog ? Math.exp(t) : t;
    }

    _computeYDomain(p) {
      const s = this.payload.series;
      const spec = p.spec;
      p.useLog = Boolean(spec.priceScale && this.priceScale === "log");

      if (spec.fixedY) {
        p.yMin = spec.fixedY[0];
        p.yMax = spec.fixedY[1];
        p.useLog = false;
        return;
      }

      let minV = Infinity;
      let maxV = -Infinity;
      const pushVal = (v) => {
        if (v === null || v === undefined || !Number.isFinite(v)) return;
        if (p.useLog && v <= 0) return;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      };

      for (let i = this.startIdx; i <= this.endIdx; i++) {
        if (spec.candles) {
          pushVal(s.low[i]);
          pushVal(s.high[i]);
        }
        if (spec.volumeBars) {
          pushVal(0);
          pushVal(s.volume[i]);
        }
        if (spec.histKey && s[spec.histKey]) {
          pushVal(0);
          pushVal(s[spec.histKey][i]);
        }
        if (spec.bandFill) {
          pushVal(s[spec.bandFill.lower]?.[i]);
          pushVal(s[spec.bandFill.upper]?.[i]);
        }
        if (spec.lines) {
          for (const ln of spec.lines) {
            pushVal(s[ln.key]?.[i]);
          }
        }
      }

      if (spec.hlines) {
        for (const hl of spec.hlines) pushVal(hl.y);
      }

      if (spec.showPositionLines && this.showPositionLines && this.payload.stock?.holding) {
        const h = this.payload.stock.holding;
        if (h.avg_cost_price && h.avg_cost_price > 0) pushVal(h.avg_cost_price);
        if (h.target_price && h.target_price > 0) pushVal(h.target_price);
      }

      if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
        p.useLog = false;
        p.yMin = 0;
        p.yMax = 1;
        return;
      }

      const hasTradePad = Boolean(spec.isHeroKline && this.showHeroTrades && this.payload.trades?.markers?.length);
      if (p.useLog) {
        const lMin = Math.log(Math.max(minV, 1e-6));
        const lMax = Math.log(Math.max(maxV, 1e-6));
        const pad = Math.max(0.025, (lMax - lMin) * (hasTradePad ? 0.115 : 0.07));
        p.yMin = lMin - pad;
        p.yMax = lMax + pad;
      } else if (spec.volumeBars) {
        p.yMin = 0;
        p.yMax = maxV > 0 ? maxV * 1.12 : 1;
      } else {
        const span = maxV - minV;
        const pad = span > 0 ? span * (hasTradePad ? 0.135 : 0.09) : Math.max(1, Math.abs(maxV) * 0.05);
        p.yMin = minV - pad;
        p.yMax = maxV + pad;
      }
    }

    drawAllBase() {
      for (const p of this.panels) {
        if (p.visible) this._drawPanelBase(p);
      }
    }

    _drawPanelBase(p) {
      if (!p.visible || p.width <= 0 || p.height <= 0) return;
      const ctx = p.baseCtx;
      const pal = this._palette();
      ctx.clearRect(0, 0, p.width, p.height);
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, p.width, p.height);

      if (!this.payload || !this.payload.has_kline || !this.payload.series.dates.length) {
        return;
      }

      this._computeYDomain(p);
      const box = this._plotBox(p);
      const s = this.payload.series;
      const spec = p.spec;
      const count = Math.max(1, this.endIdx - this.startIdx + 1);
      const stepW = box.w / count;

      ctx.save();
      ctx.beginPath();
      ctx.rect(box.left, box.top, box.w, box.h);
      ctx.clip();

      // 1. State background runs
      if (spec.runKey && this.payload.runs?.[spec.runKey]) {
        for (const run of this.payload.runs[spec.runKey]) {
          if (run.end <= this.startIdx || run.start > this.endIdx) continue;
          const rs = Math.max(run.start, this.startIdx);
          const re = Math.min(run.end, this.endIdx + 1);
          let fill = null;
          if (spec.runKind === "dir") {
            fill = pal.runs[run.state] || null;
          } else if (spec.runKind === "mom" && run.state === "range") {
            fill = pal.runs.range_mom;
          } else if (spec.runKind === "vol") {
            if (run.state === "trend") fill = pal.runs.vol_trend;
            else if (run.state === "range") fill = pal.runs.vol_range;
            else fill = pal.runs.neutral;
          }
          if (fill) {
            const x0 = box.left + ((rs - this.startIdx) / count) * box.w;
            const x1 = box.left + ((re - this.startIdx) / count) * box.w;
            ctx.fillStyle = fill;
            ctx.fillRect(x0, box.top, Math.max(1, x1 - x0), box.h);
          }
        }
      }

      // 2. Horizontal grid lines (more ticks on larger hero panels)
      const gridDivs = p.height >= 320 ? 6 : 4;
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      for (let g = 1; g < gridDivs; g++) {
        const gy = Math.round(box.top + (box.h * g) / gridDivs) + 0.5;
        ctx.beginPath();
        ctx.moveTo(box.left, gy);
        ctx.lineTo(box.right, gy);
        ctx.stroke();
      }

      // 3. Band fill (Donchian / Bollinger)
      if (spec.bandFill) {
        const upArr = s[spec.bandFill.upper];
        const loArr = s[spec.bandFill.lower];
        if (upArr && loArr) {
          ctx.fillStyle = spec.bandFill.color;
          ctx.beginPath();
          let started = false;
          const validIndices = [];
          for (let i = this.startIdx; i <= this.endIdx; i++) {
            if (upArr[i] !== null && loArr[i] !== null) {
              const x = this._xForIndex(i, box);
              const y = this._yForVal(upArr[i], p, box);
              if (!started) {
                ctx.moveTo(x, y);
                started = true;
              } else {
                ctx.lineTo(x, y);
              }
              validIndices.push(i);
            }
          }
          if (started && validIndices.length) {
            for (let k = validIndices.length - 1; k >= 0; k--) {
              const idx = validIndices[k];
              ctx.lineTo(this._xForIndex(idx, box), this._yForVal(loArr[idx], p, box));
            }
            ctx.closePath();
            ctx.fill();
          }
        }
      }

      // 4. Reference threshold horizontal lines
      if (spec.hlines) {
        for (const hl of spec.hlines) {
          const y = this._yForVal(hl.y, p, box);
          ctx.save();
          ctx.strokeStyle = this._resolveColor(hl.color);
          ctx.lineWidth = 1.0;
          ctx.setLineDash(hl.dash || []);
          ctx.globalAlpha = 0.8;
          ctx.beginPath();
          ctx.moveTo(box.left, y);
          ctx.lineTo(box.right, y);
          ctx.stroke();
          ctx.restore();
        }
      }

      // 5. Holding Cost Price & Target Price reference lines
      if (spec.showPositionLines && this.showPositionLines && this.payload.stock?.holding) {
        const h = this.payload.stock.holding;
        if (h.avg_cost_price && h.avg_cost_price > 0) {
          const cy = this._yForVal(h.avg_cost_price, p, box);
          ctx.save();
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(box.left, cy);
          ctx.lineTo(box.right, cy);
          ctx.stroke();
          ctx.fillStyle = "#f59e0b";
          ctx.font = "700 10.5px sans-serif";
          ctx.fillText(`持仓成本 ${h.avg_cost_price.toFixed(2)}`, box.left + 6, Math.max(box.top + 12, cy - 4));
          ctx.restore();
        }
        if (h.target_price && h.target_price > 0) {
          const ty = this._yForVal(h.target_price, p, box);
          ctx.save();
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(box.left, ty);
          ctx.lineTo(box.right, ty);
          ctx.stroke();
          ctx.fillStyle = "#38bdf8";
          ctx.font = "700 10.5px sans-serif";
          ctx.fillText(`目标价 ${h.target_price.toFixed(2)}`, box.left + 102, Math.max(box.top + 12, ty - 4));
          ctx.restore();
        }
      }

      // 6. Candlesticks (crisp hollow/filled or rich A-share red/green bodies on big canvas)
      if (spec.candles) {
        const bodyW = Math.max(1.2, Math.min(16, stepW * 0.74));
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const o = s.open[i], hi = s.high[i], lo = s.low[i], cl = s.close[i];
          if (o === null || hi === null || lo === null || cl === null) continue;
          const x = this._xForIndex(i, box);
          const isUp = cl >= o;
          const col = isUp ? pal.up : pal.down;
          const yHi = this._yForVal(hi, p, box);
          const yLo = this._yForVal(lo, p, box);
          const yO = this._yForVal(o, p, box);
          const yC = this._yForVal(cl, p, box);

          ctx.strokeStyle = col;
          ctx.lineWidth = Math.max(1.0, Math.min(1.6, stepW * 0.18));
          ctx.beginPath();
          ctx.moveTo(x, yHi);
          ctx.lineTo(x, yLo);
          ctx.stroke();

          const topY = Math.min(yO, yC);
          const bh = Math.max(1.2, Math.abs(yC - yO));
          ctx.fillStyle = col;
          ctx.fillRect(x - bodyW / 2, topY, bodyW, bh);
        }
      }

      // 7. Volume bars
      if (spec.volumeBars) {
        const barW = Math.max(1.2, Math.min(16, stepW * 0.74));
        const yZero = this._yForVal(0, p, box);
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const v = s.volume[i];
          if (v === null) continue;
          const isUp = (s.close[i] ?? 0) >= (s.open[i] ?? 0);
          const x = this._xForIndex(i, box);
          const yV = this._yForVal(v, p, box);
          ctx.fillStyle = isUp ? pal.up : pal.down;
          ctx.globalAlpha = 0.72;
          ctx.fillRect(x - barW / 2, yV, barW, Math.max(1, yZero - yV));
          ctx.globalAlpha = 1.0;
          if (s.suspension?.[i]) {
            ctx.fillStyle = "#fbbf24";
            ctx.fillRect(x - 2, box.bottom - 4, 4, 4);
          }
        }
      }

      // 8. MACD Histogram bars
      if (spec.histKey && s[spec.histKey]) {
        const arr = s[spec.histKey];
        const barW = Math.max(1.2, Math.min(13, stepW * 0.75));
        const yZero = this._yForVal(0, p, box);
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const v = arr[i];
          if (v === null) continue;
          const x = this._xForIndex(i, box);
          const yV = this._yForVal(v, p, box);
          ctx.fillStyle = v >= 0 ? pal.up : pal.down;
          ctx.globalAlpha = 0.52;
          ctx.fillRect(x - barW / 2, Math.min(yZero, yV), barW, Math.max(1, Math.abs(yV - yZero)));
          ctx.globalAlpha = 1.0;
        }
      }

      // 9. Line series
      if (spec.lines) {
        for (const ln of spec.lines) {
          const arr = s[ln.key];
          if (!arr) continue;
          ctx.save();
          ctx.strokeStyle = this._resolveColor(ln.color);
          ctx.lineWidth = ln.width || 1.35;
          if (ln.dash) ctx.setLineDash(ln.dash);
          ctx.beginPath();
          let penDown = false;
          for (let i = this.startIdx; i <= this.endIdx; i++) {
            const v = arr[i];
            if (v === null || v === undefined || !Number.isFinite(v) || (p.useLog && v <= 0)) {
              penDown = false;
              continue;
            }
            const x = this._xForIndex(i, box);
            const y = this._yForVal(v, p, box);
            if (!penDown) {
              ctx.moveTo(x, y);
              penDown = true;
            } else {
              ctx.lineTo(x, y);
            }
          }
          ctx.stroke();
          ctx.restore();
        }
      }

      // 10. Direction transition entry triangles (▲ bull / ▼ bear)
      if (spec.signalKey && this.payload.markers?.[spec.signalKey]) {
        const sig = this.payload.markers[spec.signalKey];
        this._drawTriangles(ctx, p, box, sig.bull, "up", pal.up, pal.markerStroke, 6.4);
        this._drawTriangles(ctx, p, box, sig.bear, "down", pal.down, pal.markerStroke, 6.4);
      }

      // 11. Confirmed swing-point divergence triangles (▲ bullish / ▼ bearish)
      if (spec.divKey && this.payload.markers?.[spec.divKey]) {
        const dv = this.payload.markers[spec.divKey];
        this._drawTriangles(ctx, p, box, dv.bullish, "up", pal.up, pal.markerStroke, 6.8);
        this._drawTriangles(ctx, p, box, dv.bearish, "down", pal.down, pal.markerStroke, 6.8);
      }

      // 12. Volatility regime start (●) and end confirmation (✕) markers
      if (spec.volEvents && this.payload.markers?.volatility_events) {
        const ve = this.payload.markers.volatility_events;
        this._drawCircles(ctx, p, box, ve.trend_start, "#fb923c", pal.markerStroke);
        this._drawCrosses(ctx, p, box, ve.trend_end, "#fb923c");
        this._drawCircles(ctx, p, box, ve.range_start, "#38bdf8", pal.markerStroke);
        this._drawCrosses(ctx, p, box, ve.range_end, "#38bdf8");
      }

      // 12.5 Real Portfolio Buy/Sell Execution Markers (B / S flags + execution bullseyes)
      if (spec.isHeroKline && this.showHeroTrades && this.payload.trades?.markers?.length) {
        this._drawTradeMarkers(ctx, p, box);
      }

      ctx.restore();

      // 13. Right Y-axis ticks & labels (5 ticks on tall panels, 3 on compact panels)
      ctx.fillStyle = pal.axisText;
      ctx.font = "10.5px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const tickFracs = p.height >= 300 ? [0.1, 0.3, 0.5, 0.7, 0.9] : [0.14, 0.5, 0.86];
      for (const frac of tickFracs) {
        const y = box.top + box.h * frac;
        const val = this._valForY(y, p, box);
        ctx.fillText(fmtAxisNum(val), box.right + 5, y);
      }

      // 14. Bottom X-axis trading dates
      if (spec.showXAxis) {
        ctx.fillStyle = pal.axisText;
        ctx.font = "10.5px ui-monospace, monospace";
        ctx.textBaseline = "bottom";
        const tickCount = Math.max(3, Math.min(8, Math.floor(box.w / 145)));
        for (let t = 0; t < tickCount; t++) {
          const idx = Math.round(this.startIdx + ((this.endIdx - this.startIdx) * t) / Math.max(1, tickCount - 1));
          const x = this._xForIndex(idx, box);
          const dStr = s.dates[idx] || "";
          ctx.textAlign = t === 0 ? "left" : t === tickCount - 1 ? "right" : "center";
          ctx.fillText(dStr, x, p.height - 2);
        }
      }
    }

    _drawTriangles(ctx, p, box, list, dir, fill, stroke, r) {
      if (!list) return;
      for (const pt of list) {
        if (pt.i < this.startIdx || pt.i > this.endIdx) continue;
        const x = this._xForIndex(pt.i, box);
        const y = this._yForVal(pt.y, p, box);
        ctx.beginPath();
        if (dir === "up") {
          ctx.moveTo(x, y - r);
          ctx.lineTo(x - r * 0.86, y + r * 0.78);
          ctx.lineTo(x + r * 0.86, y + r * 0.78);
        } else {
          ctx.moveTo(x, y + r);
          ctx.lineTo(x - r * 0.86, y - r * 0.78);
          ctx.lineTo(x + r * 0.86, y - r * 0.78);
        }
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    }

    _drawCircles(ctx, p, box, list, fill, stroke) {
      if (!list) return;
      for (const pt of list) {
        if (pt.i < this.startIdx || pt.i > this.endIdx) continue;
        const x = this._xForIndex(pt.i, box);
        const y = this._yForVal(pt.y, p, box);
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    }

    _drawCrosses(ctx, p, box, list, color) {
      if (!list) return;
      for (const pt of list) {
        if (pt.i < this.startIdx || pt.i > this.endIdx) continue;
        const x = this._xForIndex(pt.i, box);
        const y = this._yForVal(pt.y, p, box);
        const r = 4.4;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        ctx.moveTo(x - r, y - r);
        ctx.lineTo(x + r, y + r);
        ctx.moveTo(x + r, y - r);
        ctx.lineTo(x - r, y + r);
        ctx.stroke();
      }
    }

    _drawTradeMarkers(ctx, p, box) {
      const markers = this.payload.trades?.markers;
      if (!markers?.length) return;
      const s = this.payload.series;
      const isLight = this.theme === "light";
      const buyCol = "#e11d48";
      const sellCol = "#0284c7";
      const haloCol = isLight ? "#ffffff" : "#0b1120";

      for (const mk of markers) {
        const idx = mk.bar_index;
        if (idx < this.startIdx || idx > this.endIdx) continue;
        const lo = s.low[idx];
        const hi = s.high[idx];
        if (lo === null || hi === null) continue;

        const x = this._xForIndex(idx, box);
        const isBuy = mk.side === "BUY";
        const col = isBuy ? buyCol : sellCol;

        // 1. Execution price bullseye ring(s) directly on candle
        if (mk.orders?.length) {
          for (const ord of mk.orders) {
            if (!Number.isFinite(ord.plot_price) || (p.useLog && ord.plot_price <= 0)) continue;
            const yf = this._yForVal(ord.plot_price, p, box);
            ctx.save();
            ctx.beginPath();
            ctx.arc(x, yf, 4.1, 0, Math.PI * 2);
            ctx.fillStyle = haloCol;
            ctx.fill();
            ctx.beginPath();
            ctx.arc(x, yf, 3.1, 0, Math.PI * 2);
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(x, yf, 1.4, 0, Math.PI * 2);
            ctx.fillStyle = col;
            ctx.fill();
            ctx.restore();
          }
        }

        // 2. Offset B / S flag pill below candle low (BUY) or above candle high (SELL)
        const yWick = isBuy ? this._yForVal(lo, p, box) : this._yForVal(hi, p, box);
        const label = mk.count > 1 ? `${isBuy ? "B" : "S"}×${mk.count}` : isBuy ? "B" : "S";
        const pillW = mk.count > 1 ? 27 : 17;
        const pillH = 15;
        const rawCy = isBuy ? yWick + 17 : yWick - 17;
        const cy = Math.max(box.top + 10, Math.min(box.bottom - 10, rawCy));
        const px = Math.max(box.left + pillW / 2 + 1, Math.min(box.right - pillW / 2 - 1, x));

        ctx.save();
        // Dashed stem from wick to badge
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.15;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(x, isBuy ? yWick + 2 : yWick - 2);
        ctx.lineTo(px, isBuy ? cy - pillH / 2 - 3 : cy + pillH / 2 + 3);
        ctx.stroke();
        ctx.setLineDash([]);

        // Badge pill with pointer triangle toward candle
        const left = px - pillW / 2;
        const top = cy - pillH / 2;
        ctx.fillStyle = col;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.25;

        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
          ctx.roundRect(left, top, pillW, pillH, 4);
        } else {
          ctx.rect(left, top, pillW, pillH);
        }
        ctx.fill();
        ctx.stroke();

        // Pointer tip
        ctx.beginPath();
        if (isBuy) {
          ctx.moveTo(px - 3.5, top + 0.5);
          ctx.lineTo(px, top - 3.8);
          ctx.lineTo(px + 3.5, top + 0.5);
        } else {
          ctx.moveTo(px - 3.5, top + pillH - 0.5);
          ctx.lineTo(px, top + pillH + 3.8);
          ctx.lineTo(px + 3.5, top + pillH - 0.5);
        }
        ctx.closePath();
        ctx.fillStyle = col;
        ctx.fill();

        // Bold B / S text
        ctx.fillStyle = "#ffffff";
        ctx.font = "800 10px ui-monospace, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, px, cy + 0.5);
        ctx.restore();
      }
    }

    drawAllOverlays() {
      const inspectIdx = this.activeInspectIndex();
      for (const p of this.panels) {
        if (!p.visible) continue;
        this._drawPanelOverlay(p, inspectIdx);
        this._updatePanelHeaderReadout(p, inspectIdx);
      }
    }

    _drawPanelOverlay(p, inspectIdx) {
      if (!p.visible || p.width <= 0 || p.height <= 0) return;
      const ctx = p.overCtx;
      ctx.clearRect(0, 0, p.width, p.height);
      if (!this.payload || !this.payload.has_kline || !this.payload.series.dates.length) return;

      const pal = this._palette();
      const box = this._plotBox(p);

      // Locked day vertical hairline across all visible panels
      if (this.lockedIdx !== null && this.lockedIdx >= this.startIdx && this.lockedIdx <= this.endIdx) {
        const lx = Math.round(this._xForIndex(this.lockedIdx, box)) + 0.5;
        ctx.save();
        ctx.strokeStyle = pal.lockedLine;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(lx, box.top);
        ctx.lineTo(lx, box.bottom);
        ctx.stroke();
        ctx.restore();
      }

      // Hover crosshair across all visible panels
      if (this.hoverIdx !== null && this.hoverIdx >= this.startIdx && this.hoverIdx <= this.endIdx) {
        const hx = Math.round(this._xForIndex(this.hoverIdx, box)) + 0.5;
        ctx.save();
        ctx.strokeStyle = pal.crosshair;
        ctx.lineWidth = 1.05;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, box.top);
        ctx.lineTo(hx, box.bottom);
        ctx.stroke();

        if (this.hoverPanelId === p.spec.id && this.hoverY !== null && this.hoverY >= box.top && this.hoverY <= box.bottom) {
          const hy = Math.round(this.hoverY) + 0.5;
          ctx.beginPath();
          ctx.moveTo(box.left, hy);
          ctx.lineTo(box.right, hy);
          ctx.stroke();

          const val = this._valForY(hy, p, box);
          ctx.setLineDash([]);
          ctx.fillStyle = pal.pillBg;
          ctx.strokeStyle = pal.pillBorder;
          ctx.fillRect(box.right + 1, hy - 9, 55, 18);
          ctx.strokeRect(box.right + 1, hy - 9, 55, 18);
          ctx.fillStyle = pal.pillText;
          ctx.font = "600 10px ui-monospace, monospace";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(fmtAxisNum(val), box.right + 4, hy);
        }
        ctx.restore();
      }

      // Active inspect dots
      if (inspectIdx !== null && inspectIdx >= this.startIdx && inspectIdx <= this.endIdx && p.spec.lines) {
        const s = this.payload.series;
        const ix = this._xForIndex(inspectIdx, box);
        for (const ln of p.spec.lines) {
          const v = s[ln.key]?.[inspectIdx];
          if (v === null || v === undefined || !Number.isFinite(v) || (p.useLog && v <= 0)) continue;
          const iy = this._yForVal(v, p, box);
          if (iy < box.top || iy > box.bottom) continue;
          ctx.beginPath();
          ctx.arc(ix, iy, 3.0, 0, Math.PI * 2);
          ctx.fillStyle = this._resolveColor(ln.color);
          ctx.fill();
        }

        // Highlight active bar's real trade executions on Hero K-Line
        if (p.spec.isHeroKline && this.showHeroTrades) {
          const barTrades = this.payload.trades?.by_bar?.[String(inspectIdx)];
          if (barTrades?.length) {
            for (const ord of barTrades) {
              if (!Number.isFinite(ord.plot_price) || (p.useLog && ord.plot_price <= 0)) continue;
              const ty = this._yForVal(ord.plot_price, p, box);
              const tCol = ord.side === "BUY" ? "#e11d48" : "#0284c7";
              ctx.save();
              ctx.beginPath();
              ctx.arc(ix, ty, 6.2, 0, Math.PI * 2);
              ctx.strokeStyle = tCol;
              ctx.lineWidth = 2.0;
              ctx.stroke();
              ctx.restore();
            }
          }
        }
      }
    }

    _updatePanelHeaderReadout(p, idx) {
      if (!this.payload || !this.payload.has_kline || idx === null) {
        p.readoutEl.textContent = "";
        return;
      }
      const s = this.payload.series;
      const spec = p.spec;
      const parts = [];

      if (spec.candles) {
        const chg = s.change_pct[idx];
        const col = (chg ?? 0) >= 0 ? "var(--up-color)" : "var(--down-color)";
        parts.push(
          `<span class="txt-muted">${s.dates[idx]}</span>` +
          `<span>O:${fmtVal(s.open[idx], 2)} H:${fmtVal(s.high[idx], 2)} L:${fmtVal(s.low[idx], 2)}</span>` +
          `<span style="color:${col};font-weight:700">C:${fmtVal(s.close[idx], 2)} (${chg !== null ? (chg >= 0 ? "+" : "") + chg.toFixed(2) + "%" : "--"})</span>`
        );
      }
      if (spec.volumeBars) {
        parts.push(`<span>成交量:${fmtAxisNum(s.volume[idx])}</span>`);
      }
      if (spec.histKey) {
        const hv = s[spec.histKey]?.[idx];
        const col = (hv ?? 0) >= 0 ? "var(--up-color)" : "var(--down-color)";
        parts.push(`<span style="color:${col}">2×Hist:${fmtVal(hv, 3)}</span>`);
      }
      if (spec.lines) {
        for (const ln of spec.lines) {
          if (spec.candles && ln.key === "close") continue;
          const v = s[ln.key]?.[idx];
          const c = this._resolveColor(ln.color);
          const txt = ln.digits === 0 ? fmtAxisNum(v) : fmtVal(v, ln.digits ?? 2, ln.suffix || "");
          parts.push(`<span style="color:${c}">${ln.label}:${txt}</span>`);
        }
      }
      if (spec.isHeroKline && this.showHeroTrades) {
        const barTrades = this.payload.trades?.by_bar?.[String(idx)];
        if (barTrades?.length) {
          const tags = barTrades.map((o) => {
            const c = o.side === "BUY" ? "#fb7185" : "#38bdf8";
            const sTxt = o.side === "BUY" ? "买" : "卖";
            return `<span style="color:${c};font-weight:800">★${sTxt}${Math.round(o.quantity)}股@${o.price.toFixed(2)}</span>`;
          });
          parts.push(tags.join(" "));
        }
      }
      p.readoutEl.innerHTML = parts.join(" ");
    }

    _attachEvents(p) {
      const el = p.overCanvas;

      el.addEventListener("mousemove", (e) => {
        if (!this.payload || !this.payload.has_kline || !p.visible) return;
        const rect = el.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const box = this._plotBox(p);

        if (this.isDragging) {
          const dx = e.clientX - this.dragStartX;
          if (Math.abs(dx) > 4) this.dragMoved = true;
          const total = this.payload.series.dates.length;
          const span = this.dragStartRange[1] - this.dragStartRange[0];
          const shiftBars = Math.round((-dx / Math.max(1, box.w)) * (span + 1));
          const ns = Math.max(0, Math.min(total - 1 - span, this.dragStartRange[0] + shiftBars));
          const ne = Math.min(total - 1, ns + span);
          if (ns !== this.startIdx || ne !== this.endIdx) {
            this.startIdx = ns;
            this.endIdx = ne;
            this.drawAllBase();
            this.drawAllOverlays();
          }
          return;
        }

        const idx = this._indexForX(x, box);
        this.hoverIdx = idx;
        this.hoverPanelId = p.spec.id;
        this.hoverY = y;
        this.drawAllOverlays();
        if (this.lockedIdx === null) {
          this.onCursorChange(this.activeInspectIndex());
        }
      });

      el.addEventListener("mouseleave", () => {
        if (this.isDragging) return;
        this.hoverIdx = null;
        this.hoverPanelId = null;
        this.hoverY = null;
        this.drawAllOverlays();
        if (this.lockedIdx === null) {
          this.onCursorChange(this.activeInspectIndex());
        }
      });

      el.addEventListener("mousedown", (e) => {
        if (e.button !== 0 || !this.payload || !this.payload.has_kline) return;
        this.isDragging = true;
        this.dragMoved = false;
        this.dragStartX = e.clientX;
        this.dragStartRange = [this.startIdx, this.endIdx];
      });

      window.addEventListener("mouseup", (e) => {
        if (!this.isDragging) return;
        const wasClick = !this.dragMoved && e.target === el;
        this.isDragging = false;
        if (wasClick && this.payload && this.payload.has_kline) {
          const rect = el.getBoundingClientRect();
          const idx = this._indexForX(e.clientX - rect.left, this._plotBox(p));
          if (idx !== null) {
            this.lockDay(idx, e.clientX, e.clientY);
          }
        }
      });

      el.addEventListener("dblclick", () => {
        this.resetZoom();
      });

      el.addEventListener(
        "wheel",
        (e) => {
          if (!this.payload || !this.payload.has_kline) return;
          e.preventDefault();
          const total = this.payload.series.dates.length;
          if (total <= 30) return;

          const rect = el.getBoundingClientRect();
          const box = this._plotBox(p);
          const anchorIdx = this._indexForX(e.clientX - rect.left, box) ?? this.endIdx;
          const curSpan = this.endIdx - this.startIdx + 1;
          const factor = e.deltaY > 0 ? 1.18 : 0.84;
          const newSpan = Math.max(30, Math.min(total, Math.round(curSpan * factor)));
          const anchorRatio = (anchorIdx - this.startIdx) / Math.max(1, curSpan - 1);

          let ns = Math.round(anchorIdx - anchorRatio * (newSpan - 1));
          ns = Math.max(0, Math.min(total - newSpan, ns));
          const ne = Math.min(total - 1, ns + newSpan - 1);

          if (ns !== this.startIdx || ne !== this.endIdx) {
            this.startIdx = ns;
            this.endIdx = ne;
            this.drawAllBase();
            this.drawAllOverlays();
          }
        },
        { passive: false }
      );
    }
  }

  window.MultiPanelChartBoard = MultiPanelChartBoard;
})();
