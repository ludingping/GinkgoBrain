/**
 * GinkgoBrain High-DPI Cryptocurrency Multi-Timeframe & Derivatives Chart Engine
 * Supports:
 * - Dominant Multi-TF K-Line Hero Stage (EMA9/21 + SMA50/200 / Donchian / Bollinger / Volume Dir)
 * - Binance Derivatives Charts: Funding Rate Histogram, Open Interest USD Area, Dual-Side Liquidations,
 *   Long/Short Ratios + Fear & Greed Index
 * - Switchable Red-Up/Green-Down vs International Green-Up/Red-Down palettes
 */
(function () {
  "use strict";

  const BASE_PALETTES = {
    dark: {
      bg: "#0e141f",
      grid: "rgba(148, 163, 184, 0.12)",
      axisText: "#8396b3",
      closeLine: "#f1f5f9",
      neutral: "#94a3b8",
      crosshair: "rgba(147, 197, 253, 0.76)",
      lockedLine: "#fbbf24",
      pillBg: "#1e293b",
      pillBorder: "#475569",
      pillText: "#f8fafc",
      markerStroke: "#0b1019",
      momRange: "rgba(168, 85, 247, 0.12)",
      volTrend: "rgba(251, 146, 60, 0.12)",
      volRange: "rgba(56, 189, 248, 0.13)",
    },
    light: {
      bg: "#ffffff",
      grid: "rgba(15, 23, 42, 0.08)",
      axisText: "#64748b",
      closeLine: "#0f172a",
      neutral: "#64748b",
      crosshair: "rgba(37, 99, 235, 0.68)",
      lockedLine: "#d97706",
      pillBg: "#0f172a",
      pillBorder: "#334155",
      pillText: "#ffffff",
      markerStroke: "#ffffff",
      momRange: "rgba(148, 103, 189, 0.11)",
      volTrend: "rgba(255, 127, 14, 0.10)",
      volRange: "rgba(31, 119, 180, 0.11)",
    },
  };

  const KLINE_OVERLAYS = {
    crypto_ma: {
      title: "多周期 K 线 + 趋势均线族 (EMA9 / EMA21 / SMA50 / SMA200)",
      runKey: "long_direction",
      runKind: "dir",
      bandFill: null,
      signalKey: "long_signal",
      lines: [
        { key: "ema9", label: "EMA9", color: "#38bdf8", width: 1.25 },
        { key: "ema21", label: "EMA21", color: "#3b82f6", width: 1.4 },
        { key: "sma50", label: "SMA50", color: "#f59e0b", width: 1.35 },
        { key: "sma200", label: "SMA200", color: "#a855f7", width: 1.65 },
      ],
    },
    donchian: {
      title: "多周期 K 线 + 唐奇安 20 周期突破通道",
      runKey: "donchian_direction",
      runKind: "dir",
      bandFill: { upper: "donchian_upper20", lower: "donchian_lower20", color: "rgba(148,163,184,0.11)" },
      signalKey: "donchian_signal",
      lines: [
        { key: "donchian_upper20", label: "DonUp20", color: "UP", width: 1.4 },
        { key: "donchian_middle20", label: "DonMid20", color: "#94a3b8", width: 1.1, dash: [4, 3] },
        { key: "donchian_lower20", label: "DonLow20", color: "DOWN", width: 1.4 },
        { key: "sma200", label: "SMA200", color: "#a855f7", width: 1.2, dash: [2, 2] },
      ],
    },
    bollinger: {
      title: "多周期 K 线 + 布林带 (BB20 ±2σ · 扩张/压缩背景)",
      runKey: "volatility_regime",
      runKind: "vol",
      bandFill: { upper: "bb_upper", lower: "bb_lower", color: "rgba(56,189,248,0.10)" },
      signalKey: null,
      lines: [
        { key: "bb_upper", label: "BB+2σ", color: "UP", width: 1.35 },
        { key: "bb_middle", label: "BBMid20", color: "#3b82f6", width: 1.3 },
        { key: "bb_lower", label: "BB-2σ", color: "DOWN", width: 1.35 },
        { key: "sma200", label: "SMA200", color: "#a855f7", width: 1.15, dash: [3, 3] },
      ],
    },
    volume_dir: {
      title: "多周期 K 线 + 20 周期量价同向确认背景 & 切换起点",
      runKey: "volume_direction",
      runKind: "dir",
      bandFill: null,
      signalKey: "volume_signal",
      lines: [
        { key: "ema21", label: "EMA21", color: "#3b82f6", width: 1.35 },
        { key: "sma50", label: "SMA50", color: "#f59e0b", width: 1.3 },
        { key: "sma200", label: "SMA200", color: "#a855f7", width: 1.55 },
      ],
    },
  };

  function fmtAxisNum(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const av = Math.abs(v);
    if (av >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (av >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (av >= 1e4) return (v / 1e3).toFixed(1) + "K";
    if (av >= 100) return v.toFixed(1);
    if (av >= 1) return v.toFixed(2);
    return v.toFixed(4);
  }

  function fmtVal(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    return v.toFixed(digits) + suffix;
  }

  function fgSegmentColor(v, isLight) {
    if (v <= 24) return isLight ? "#0891b2" : "#22d3ee"; // 极度恐慌
    if (v <= 44) return isLight ? "#0284c7" : "#38bdf8"; // 恐慌
    if (v <= 55) return isLight ? "#ca8a04" : "#facc15"; // 中性
    if (v <= 74) return isLight ? "#ea580c" : "#fb923c"; // 贪婪
    return isLight ? "#db2777" : "#f472b6";              // 极度贪婪
  }

  function fgShortLabel(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "";
    if (v <= 24) return "极恐";
    if (v <= 44) return "恐慌";
    if (v <= 55) return "中性";
    if (v <= 74) return "贪婪";
    return "极贪";
  }

  const PANEL_SPECS = [
    // ── Hero Stage: Large Multi-TF K-Line + Volume ──────────────────────────
    {
      id: "hero_kline",
      host: "hostKlineHero",
      group: null,
      isHeroKline: true,
      title: KLINE_OVERLAYS.crypto_ma.title,
      weight: 3.5,
      priceScale: true,
      showPositionLines: true,
      candles: true,
      runKey: KLINE_OVERLAYS.crypto_ma.runKey,
      runKind: KLINE_OVERLAYS.crypto_ma.runKind,
      bandFill: KLINE_OVERLAYS.crypto_ma.bandFill,
      signalKey: KLINE_OVERLAYS.crypto_ma.signalKey,
      lines: KLINE_OVERLAYS.crypto_ma.lines,
    },
    {
      id: "hero_vol",
      host: "hostKlineHero",
      group: null,
      title: "成交量 (Base Asset) + VMA20",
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
      id: "dir_dd",
      host: "hostDirSub",
      group: "dirSub",
      tabKey: "dir_dd",
      title: "100 周期滚动最大回撤 Drawdown (%)",
      weight: 1,
      showXAxis: true,
      areaToZero: { key: "drawdown100_pct", fill: "rgba(244, 63, 94, 0.16)" },
      hlines: [
        { y: 0, color: "#64748b", dash: [] },
        { y: -20, color: "#f59e0b", dash: [4, 3] },
        { y: -40, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "drawdown100_pct", label: "回撤100", color: "DOWN", width: 1.5, digits: 2, suffix: "%" }],
    },
    {
      id: "dir_slope",
      host: "hostDirSub",
      group: "dirSub",
      tabKey: "dir_slope",
      title: "SMA200 20周期斜率 (%) · 长期均线方向",
      weight: 1,
      showXAxis: true,
      runKey: "long_direction",
      runKind: "dir",
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "sma200_slope20_pct", label: "Slope20", color: "#a855f7", width: 1.5, digits: 2, suffix: "%" }],
    },

    // ── Layer 2: Crypto Derivatives & Sentiment (derivatives) ───────────────
    {
      id: "drv_funding",
      host: "hostDerivatives",
      group: "derivatives",
      tabKey: "drv_funding",
      title: "币安永续预测资金费率 (bp / 8h · ±3bp 拥挤参考)",
      weight: 1,
      showXAxis: true,
      hlines: [
        { y: 3, color: "UP", dash: [4, 3] },
        { y: 0, color: "#64748b", dash: [] },
        { y: -3, color: "DOWN", dash: [4, 3] },
      ],
      histKey: "funding_bp",
      lines: [{ key: "funding_bp_ma", label: "平滑均值", color: "#fbbf24", width: 1.45, digits: 2, suffix: "bp" }],
    },
    {
      id: "drv_oi",
      host: "hostDerivatives",
      group: "derivatives",
      tabKey: "drv_oi",
      title: "合约未平仓量 Open Interest ($ USD) + MA20",
      weight: 1,
      showXAxis: true,
      lines: [
        { key: "oi_usd", label: "OI($)", color: "#38bdf8", width: 1.55, digits: 0 },
        { key: "oi_usd_ma20", label: "OI_MA20", color: "#f59e0b", width: 1.25, dash: [4, 3], digits: 0 },
      ],
    },
    {
      id: "drv_liq",
      host: "hostDerivatives",
      group: "derivatives",
      tabKey: "drv_liq",
      title: "多空强平爆仓额 ($ 多单爆仓向上 / 空单爆仓向下)",
      weight: 1,
      showXAxis: true,
      dualLiquidation: true,
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [],
    },
    {
      id: "drv_ratios",
      host: "hostDerivatives",
      group: "derivatives",
      tabKey: "drv_ratios",
      title: "币安大户持仓比 / 全市场人数多空比 / 主动买卖比",
      weight: 1.1,
      showXAxis: false,
      hlines: [{ y: 1.0, color: "#64748b", dash: [3, 3] }],
      lines: [
        { key: "top_pos_ratio", label: "大户持仓比", color: "#f59e0b", width: 1.5, digits: 2 },
        { key: "global_acc_ratio", label: "全市场人数比", color: "#c084fc", width: 1.35, digits: 2 },
        { key: "taker_vol_ratio", label: "主动买卖比", color: "#38bdf8", width: 1.25, digits: 2 },
      ],
    },
    {
      id: "drv_fg",
      host: "hostDerivatives",
      group: "derivatives",
      tabKey: "drv_ratios",
      title: "加密市场恐慌与贪婪指数 (≤24 极度恐慌 / ≥75 极度贪婪)",
      weight: 0.85,
      showXAxis: true,
      fixedY: [0, 100],
      hlines: [
        { y: 75, color: "UP", dash: [4, 3] },
        { y: 50, color: "#64748b", dash: [2, 3] },
        { y: 24, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "fear_greed", label: "Fear&Greed", color: "#eab308", width: 1.5, digits: 0 }],
    },

    // ── Layer 3: Momentum & Divergence (momentum) ───────────────────────────
    {
      id: "mom_rsi",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_rsi",
      title: "RSI14 (30/50/70) · ▲底背离 / ▼顶背离",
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
      title: "KDJ (9,3,3 · 20/80) · K值摆动背离",
      weight: 1,
      showXAxis: true,
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [
        { y: 80, color: "UP", dash: [4, 3] },
        { y: 20, color: "DOWN", dash: [4, 3] },
      ],
      lines: [
        { key: "kdj_k", label: "K", color: "#3b82f6", width: 1.45, digits: 1 },
        { key: "kdj_d", label: "D", color: "#f59e0b", width: 1.45, digits: 1 },
        { key: "kdj_j", label: "J", color: "#c084fc", width: 1.05, digits: 1 },
      ],
      divKey: "kdj_div",
    },
    {
      id: "mom_cci",
      host: "hostMomentum",
      group: "momentum",
      tabKey: "mom_cci",
      title: "CCI20 (±100 统计偏离) · 摆动背离",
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
      title: "ROC20 (20周期价格变化率 %) · 摆动背离",
      weight: 1,
      showXAxis: true,
      runKey: "momentum_range",
      runKind: "mom",
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "roc20", label: "ROC20", color: "#c084fc", width: 1.5, digits: 2, suffix: "%" }],
      divKey: "roc_div",
    },

    // ── Layer 4: Volatility & Volume Confirmation (volVolume) ───────────────
    {
      id: "vv_bwrank",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_bwrank",
      title: "BandWidth 126周期滚动分位 (≤0.10 Squeeze · ●起点 / ✕终点)",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 1.02],
      runKey: "volatility_regime",
      runKind: "vol",
      hlines: [{ y: 0.1, color: "UP", dash: [5, 3] }],
      lines: [{ key: "bb_width_rank126", label: "BW分位126", color: "#eab308", width: 1.5, digits: 3 }],
      volEvents: true,
    },
    {
      id: "vv_natr",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_natr",
      title: "相对真实波幅 NATR14 (%)",
      weight: 1,
      showXAxis: false,
      runKey: "volatility_regime",
      runKind: "vol",
      lines: [{ key: "natr14", label: "NATR14", color: "#fb923c", width: 1.5, digits: 2, suffix: "%" }],
    },
    {
      id: "vv_pctb",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_natr",
      title: "布林 %B (0—1 边界)",
      weight: 0.85,
      showXAxis: true,
      runKey: "volatility_regime",
      runKind: "vol",
      hlines: [
        { y: 1, color: "UP", dash: [4, 3] },
        { y: 0, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "bb_pct_b", label: "%B", color: "#38bdf8", width: 1.4, digits: 3 }],
    },
    {
      id: "vv_obv",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_obv",
      title: "OBV 累积能量潮 · 20周期量价背景 & 背离",
      weight: 1,
      showXAxis: true,
      runKey: "volume_direction",
      runKind: "dir",
      lines: [{ key: "obv", label: "OBV", color: "#3b82f6", width: 1.5, digits: 0 }],
      divKey: "obv_div",
    },
    {
      id: "vv_mfi",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_mfi",
      title: "MFI14 资金流量 (20/50/80) · 量价背离",
      weight: 1,
      showXAxis: false,
      fixedY: [0, 100],
      runKey: "volume_direction",
      runKind: "dir",
      hlines: [
        { y: 80, color: "UP", dash: [4, 3] },
        { y: 50, color: "#64748b", dash: [] },
        { y: 20, color: "DOWN", dash: [4, 3] },
      ],
      lines: [{ key: "mfi14", label: "MFI14", color: "#c084fc", width: 1.45, digits: 2 }],
      divKey: "mfi_div",
    },
    {
      id: "vv_ratio",
      host: "hostVolVolume",
      group: "volVolume",
      tabKey: "vv_mfi",
      title: "20周期量比 (Vol / SMA20 · 1x/2x 参考)",
      weight: 0.85,
      showXAxis: true,
      runKey: "volume_direction",
      runKind: "dir",
      hlines: [
        { y: 2.0, color: "UP", dash: [4, 3] },
        { y: 1.0, color: "#64748b", dash: [] },
      ],
      lines: [{ key: "volume_ratio20", label: "量比20", color: "#f59e0b", width: 1.4, digits: 2, suffix: "x" }],
    },

    // ── Layer 5: Regime State (regime) ──────────────────────────────────────
    {
      id: "reg_adx",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_adx",
      title: "ADX14 趋势强度 (20/25/40) & +DI / −DI",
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
      title: "路径效率 Kaufman ER10 & VHF20",
      weight: 1,
      showXAxis: true,
      fixedY: [0, 1],
      lines: [
        { key: "er10", label: "ER10", color: "#38bdf8", width: 1.5, digits: 3 },
        { key: "vhf20", label: "VHF20", color: "#f59e0b", width: 1.4, digits: 3 },
      ],
    },
    {
      id: "reg_slope",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_ols",
      title: "20周期对数回归斜率 (bp/bar)",
      weight: 1,
      showXAxis: false,
      hlines: [{ y: 0, color: "#64748b", dash: [] }],
      lines: [{ key: "reg_slope20_bp", label: "斜率(bp)", color: "#3b82f6", width: 1.45, digits: 1, suffix: "bp" }],
    },
    {
      id: "reg_r2",
      host: "hostRegime",
      group: "regime",
      tabKey: "reg_ols",
      title: "20周期对数回归拟合质量 R² (0.2 / 0.5)",
      weight: 0.9,
      showXAxis: true,
      fixedY: [0, 1],
      hlines: [
        { y: 0.5, color: "#10b981", dash: [4, 3] },
        { y: 0.2, color: "#64748b", dash: [3, 3] },
      ],
      lines: [{ key: "reg_r2_20", label: "R²", color: "#eab308", width: 1.45, digits: 3 }],
    },
  ];

  class CryptoChartBoard {
    constructor(options) {
      this.onCursorChange = options.onCursorChange || (() => {});
      this.onDayLock = options.onDayLock || (() => {});
      this.theme = "dark";
      this.greenUp = false; // false = Red-Up/Green-Down; true = Green-Up/Red-Down
      this.priceScale = "log";
      this.showPositionLines = true;
      this.showHeroFearGreed = false;
      this.showHeroTrades = true;
      this.payload = null;
      this.panels = [];

      this.activeTabs = {
        dirSub: "dir_macd",
        derivatives: "drv_funding",
        momentum: "mom_rsi",
        volVolume: "vv_bwrank",
        regime: "reg_adx",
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
      const base = BASE_PALETTES[this.theme] || BASE_PALETTES.dark;
      const red = this.theme === "light" ? "#d62728" : "#f43f5e";
      const green = this.theme === "light" ? "#1e8e3e" : "#10b981";
      const up = this.greenUp ? green : red;
      const down = this.greenUp ? red : green;
      const bullFill = this.greenUp ? "rgba(16, 185, 129, 0.095)" : "rgba(244, 63, 94, 0.095)";
      const bearFill = this.greenUp ? "rgba(244, 63, 94, 0.095)" : "rgba(16, 185, 129, 0.095)";
      return {
        ...base,
        up,
        down,
        runs: {
          bull: bullFill,
          bear: bearFill,
          neutral: "rgba(148, 163, 184, 0.045)",
          range_mom: base.momRange,
          vol_trend: base.volTrend,
          vol_range: base.volRange,
        },
      };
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
        const vis = this.stackedGroups.has(g) || this.activeTabs[g] === p.spec.tabKey;
        p.visible = vis;
        p.panelEl.hidden = !vis;
      }
    }

    setGroupTab(group, tabKey) {
      if (!group || !tabKey) return;
      this.activeTabs[group] = tabKey;
      this.stackedGroups.delete(group);
      this._applyVisibility();
      this.resizeAndDraw();
    }

    setGroupStack(group, shouldStack) {
      if (!group) return false;
      if (shouldStack) this.stackedGroups.add(group);
      else this.stackedGroups.delete(group);
      this._applyVisibility();
      this.resizeAndDraw();
      return this.stackedGroups.has(group);
    }

    setKlineOverlay(mode) {
      const cfg = KLINE_OVERLAYS[mode] || KLINE_OVERLAYS.crypto_ma;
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

    setGreenUp(flag) {
      this.greenUp = Boolean(flag);
      this.drawAllBase();
      this.drawAllOverlays();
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

    setShowHeroFearGreed(flag) {
      this.showHeroFearGreed = Boolean(flag);
      const hero = this.panels.find((p) => p.spec.isHeroKline);
      if (hero) {
        this._drawPanelBase(hero);
        this._drawPanelOverlay(hero, this.activeInspectIndex());
        this._updatePanelHeaderReadout(hero, this.activeInspectIndex());
      }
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

    _yForFearGreed(val, box) {
      const topPad = 14;
      const botPad = 10;
      const usableH = Math.max(20, box.h - topPad - botPad);
      const clamped = Math.max(0, Math.min(100, val));
      return box.bottom - botPad - (clamped / 100) * usableH;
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
      const right = p.width - 62;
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
        if (spec.dualLiquidation) {
          pushVal(0);
          pushVal(s.liq_long_usd?.[i]);
          if (s.liq_short_usd?.[i] !== null && s.liq_short_usd?.[i] !== undefined) {
            pushVal(-s.liq_short_usd[i]);
          }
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
          for (const ln of spec.lines) pushVal(s[ln.key]?.[i]);
        }
      }

      if (spec.hlines) {
        for (const hl of spec.hlines) pushVal(hl.y);
      }

      if (spec.showPositionLines && this.showPositionLines && this.payload.crypto?.holding) {
        const h = this.payload.crypto.holding;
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
        const lMin = Math.log(Math.max(minV, 1e-8));
        const lMax = Math.log(Math.max(maxV, 1e-8));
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

      if (!this.payload || !this.payload.has_kline || !this.payload.series.dates.length) return;

      this._computeYDomain(p);
      const box = this._plotBox(p);
      const s = this.payload.series;
      const spec = p.spec;
      const count = Math.max(1, this.endIdx - this.startIdx + 1);
      const stepW = box.w / count;
      const pdig = this.payload.crypto?.price_digits ?? 2;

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
          if (spec.runKind === "dir") fill = pal.runs[run.state] || null;
          else if (spec.runKind === "mom" && run.state === "range") fill = pal.runs.range_mom;
          else if (spec.runKind === "vol") {
            fill = run.state === "trend" ? pal.runs.vol_trend : run.state === "range" ? pal.runs.vol_range : pal.runs.neutral;
          }
          if (fill) {
            const x0 = box.left + ((rs - this.startIdx) / count) * box.w;
            const x1 = box.left + ((re - this.startIdx) / count) * box.w;
            ctx.fillStyle = fill;
            ctx.fillRect(x0, box.top, Math.max(1, x1 - x0), box.h);
          }
        }
      }

      // 2. Grid lines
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

      // 3. Area to zero (Drawdown100)
      if (spec.areaToZero && s[spec.areaToZero.key]) {
        const arr = s[spec.areaToZero.key];
        const yZero = this._yForVal(0, p, box);
        ctx.fillStyle = spec.areaToZero.fill;
        ctx.beginPath();
        let firstX = null, lastX = null;
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          if (arr[i] === null) continue;
          const x = this._xForIndex(i, box);
          const y = this._yForVal(arr[i], p, box);
          if (firstX === null) {
            firstX = x;
            ctx.moveTo(x, yZero);
          }
          ctx.lineTo(x, y);
          lastX = x;
        }
        if (firstX !== null && lastX !== null) {
          ctx.lineTo(lastX, yZero);
          ctx.closePath();
          ctx.fill();
        }
      }

      // 4. Band fill
      if (spec.bandFill) {
        const upArr = s[spec.bandFill.upper];
        const loArr = s[spec.bandFill.lower];
        if (upArr && loArr) {
          ctx.fillStyle = spec.bandFill.color;
          ctx.beginPath();
          const valid = [];
          for (let i = this.startIdx; i <= this.endIdx; i++) {
            if (upArr[i] !== null && loArr[i] !== null) {
              const x = this._xForIndex(i, box);
              const y = this._yForVal(upArr[i], p, box);
              if (!valid.length) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
              valid.push(i);
            }
          }
          for (let k = valid.length - 1; k >= 0; k--) {
            const idx = valid[k];
            ctx.lineTo(this._xForIndex(idx, box), this._yForVal(loArr[idx], p, box));
          }
          if (valid.length) {
            ctx.closePath();
            ctx.fill();
          }
        }
      }

      // 5. Reference lines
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

      // 6. Position Cost & Target Lines
      if (spec.showPositionLines && this.showPositionLines && this.payload.crypto?.holding) {
        const h = this.payload.crypto.holding;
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
          ctx.fillText(`持仓均价 $${h.avg_cost_price.toFixed(pdig)}`, box.left + 6, Math.max(box.top + 12, cy - 4));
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
          ctx.fillText(`目标价 $${h.target_price.toFixed(pdig)}`, box.left + 125, Math.max(box.top + 12, ty - 4));
          ctx.restore();
        }
      }

      // 7. Candlesticks
      if (spec.candles) {
        const bodyW = Math.max(1.2, Math.min(16, stepW * 0.74));
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const o = s.open[i], hi = s.high[i], lo = s.low[i], cl = s.close[i];
          if (o === null || hi === null || lo === null || cl === null) continue;
          const x = this._xForIndex(i, box);
          const col = cl >= o ? pal.up : pal.down;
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

          ctx.fillStyle = col;
          ctx.fillRect(x - bodyW / 2, Math.min(yO, yC), bodyW, Math.max(1.2, Math.abs(yC - yO)));
        }
      }

      // 8. Volume bars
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
        }
      }

      // 9. Histogram bars (MACD Hist & Funding Rate bp)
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
          ctx.globalAlpha = 0.56;
          ctx.fillRect(x - barW / 2, Math.min(yZero, yV), barW, Math.max(1, Math.abs(yV - yZero)));
          ctx.globalAlpha = 1.0;
        }
      }

      // 10. Dual-side Liquidation Bars (+Long liquidated above 0, -Short liquidated below 0)
      if (spec.dualLiquidation) {
        const barW = Math.max(1.4, Math.min(13, stepW * 0.76));
        const yZero = this._yForVal(0, p, box);
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const lqL = s.liq_long_usd?.[i] || 0;
          const lqS = s.liq_short_usd?.[i] || 0;
          const x = this._xForIndex(i, box);
          if (lqL > 0) {
            const yL = this._yForVal(lqL, p, box);
            ctx.fillStyle = "#f43f5e";
            ctx.globalAlpha = 0.78;
            ctx.fillRect(x - barW / 2, yL, barW, Math.max(1, yZero - yL));
          }
          if (lqS > 0) {
            const yS = this._yForVal(-lqS, p, box);
            ctx.fillStyle = "#10b981";
            ctx.globalAlpha = 0.78;
            ctx.fillRect(x - barW / 2, yZero, barW, Math.max(1, yS - yZero));
          }
          ctx.globalAlpha = 1.0;
        }
      }

      // 11. Lines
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

      // 12. Markers (Direction Signals, Divergences, Volatility Events)
      if (spec.signalKey && this.payload.markers?.[spec.signalKey]) {
        const sig = this.payload.markers[spec.signalKey];
        this._drawTriangles(ctx, p, box, sig.bull, "up", pal.up, pal.markerStroke, 6.4);
        this._drawTriangles(ctx, p, box, sig.bear, "down", pal.down, pal.markerStroke, 6.4);
      }
      if (spec.divKey && this.payload.markers?.[spec.divKey]) {
        const dv = this.payload.markers[spec.divKey];
        this._drawTriangles(ctx, p, box, dv.bullish, "up", pal.up, pal.markerStroke, 6.8);
        this._drawTriangles(ctx, p, box, dv.bearish, "down", pal.down, pal.markerStroke, 6.8);
      }
      if (spec.volEvents && this.payload.markers?.volatility_events) {
        const ve = this.payload.markers.volatility_events;
        this._drawCircles(ctx, p, box, ve.trend_start, "#fb923c", pal.markerStroke);
        this._drawCrosses(ctx, p, box, ve.trend_end, "#fb923c");
        this._drawCircles(ctx, p, box, ve.range_start, "#38bdf8", pal.markerStroke);
        this._drawCrosses(ctx, p, box, ve.range_end, "#38bdf8");
      }

      // 12.5 Optional Hero K-Line Fear & Greed Index Overlay (0–100 Left Scale)
      if (spec.isHeroKline && this.showHeroFearGreed && s.fear_greed) {
        const isLight = this.theme === "light";
        const fgArr = s.fear_greed;

        // Subtle horizontal threshold lines for FG 75 / 50 / 24
        for (const [lvl, col] of [
          [75, isLight ? "#db2777" : "#f472b6"],
          [50, isLight ? "#ca8a04" : "#facc15"],
          [24, isLight ? "#0891b2" : "#22d3ee"],
        ]) {
          const fy = Math.round(this._yForFearGreed(lvl, box)) + 0.5;
          ctx.save();
          ctx.strokeStyle = col;
          ctx.globalAlpha = 0.34;
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 4]);
          ctx.beginPath();
          ctx.moveTo(box.left, fy);
          ctx.lineTo(box.right, fy);
          ctx.stroke();
          ctx.restore();
        }

        // Halo underlay so curve stays crisp over candles
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(255,255,255,0.82)" : "rgba(8,11,17,0.82)";
        ctx.lineWidth = 4.0;
        ctx.lineJoin = "round";
        ctx.beginPath();
        let pen = false;
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const fv = fgArr[i];
          if (fv === null || fv === undefined || !Number.isFinite(fv)) {
            pen = false;
            continue;
          }
          const x = this._xForIndex(i, box);
          const y = this._yForFearGreed(fv, box);
          if (!pen) {
            ctx.moveTo(x, y);
            pen = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
        ctx.restore();

        // Sentiment-colored Fear & Greed curve segments
        ctx.save();
        ctx.lineWidth = 2.2;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        let prevX = null, prevY = null;
        for (let i = this.startIdx; i <= this.endIdx; i++) {
          const fv = fgArr[i];
          if (fv === null || fv === undefined || !Number.isFinite(fv)) {
            prevX = null;
            prevY = null;
            continue;
          }
          const x = this._xForIndex(i, box);
          const y = this._yForFearGreed(fv, box);
          if (prevX !== null && prevY !== null) {
            ctx.strokeStyle = fgSegmentColor(fv, isLight);
            ctx.beginPath();
            ctx.moveTo(prevX, prevY);
            ctx.lineTo(x, y);
            ctx.stroke();
          }
          prevX = x;
          prevY = y;
        }
        ctx.restore();

        // Left-side 0–100 scale pill labels
        for (const [lvl, txt, col] of [
          [100, "FG 100", isLight ? "#475569" : "#94a3b8"],
          [75, "75 极贪", isLight ? "#db2777" : "#f472b6"],
          [50, "50 中性", isLight ? "#ca8a04" : "#facc15"],
          [24, "24 极恐", isLight ? "#0891b2" : "#22d3ee"],
          [0, "FG 0", isLight ? "#475569" : "#94a3b8"],
        ]) {
          const fy = this._yForFearGreed(lvl, box);
          ctx.save();
          ctx.fillStyle = isLight ? "rgba(248, 250, 252, 0.88)" : "rgba(14, 20, 31, 0.86)";
          ctx.strokeStyle = col;
          ctx.lineWidth = 0.8;
          ctx.fillRect(box.left + 3, fy - 8, 48, 15);
          ctx.strokeRect(box.left + 3, fy - 8, 48, 15);
          ctx.fillStyle = col;
          ctx.font = "700 9.5px ui-monospace, monospace";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(txt, box.left + 6, fy);
          ctx.restore();
        }
      }

      // 12.6 Optional Real Spot/Futures Buy & Sell Execution Markers (B / S flags + bullseyes)
      if (spec.isHeroKline && this.showHeroTrades && this.payload.trades?.markers?.length) {
        this._drawTradeMarkers(ctx, p, box);
      }

      ctx.restore();

      // 13. Right Y-axis ticks
      ctx.fillStyle = pal.axisText;
      ctx.font = "10.5px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const tickFracs = p.height >= 300 ? [0.1, 0.3, 0.5, 0.7, 0.9] : [0.14, 0.5, 0.86];
      for (const frac of tickFracs) {
        const y = box.top + box.h * frac;
        const val = this._valForY(y, p, box);
        ctx.fillText(fmtAxisNum(spec.dualLiquidation ? Math.abs(val) : val), box.right + 5, y);
      }

      // 14. Bottom X-axis timestamps
      if (spec.showXAxis) {
        ctx.fillStyle = pal.axisText;
        ctx.font = "10.5px ui-monospace, monospace";
        ctx.textBaseline = "bottom";
        const tickCount = Math.max(3, Math.min(7, Math.floor(box.w / 165)));
        for (let t = 0; t < tickCount; t++) {
          const idx = Math.round(this.startIdx + ((this.endIdx - this.startIdx) * t) / Math.max(1, tickCount - 1));
          const x = this._xForIndex(idx, box);
          ctx.textAlign = t === 0 ? "left" : t === tickCount - 1 ? "right" : "center";
          ctx.fillText(s.dates[idx] || "", x, p.height - 2);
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
      const buyCol = this.greenUp ? "#059669" : "#e11d48";
      const sellCol = this.greenUp ? "#e11d48" : "#0284c7";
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

        const yWick = isBuy ? this._yForVal(lo, p, box) : this._yForVal(hi, p, box);
        const label = mk.count > 1 ? `${isBuy ? "B" : "S"}×${mk.count}` : isBuy ? "B" : "S";
        const pillW = mk.count > 1 ? 27 : 17;
        const pillH = 15;
        const rawCy = isBuy ? yWick + 17 : yWick - 17;
        const cy = Math.max(box.top + 10, Math.min(box.bottom - 10, rawCy));
        const px = Math.max(box.left + pillW / 2 + 1, Math.min(box.right - pillW / 2 - 1, x));

        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.15;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(x, isBuy ? yWick + 2 : yWick - 2);
        ctx.lineTo(px, isBuy ? cy - pillH / 2 - 3 : cy + pillH / 2 + 3);
        ctx.stroke();
        ctx.setLineDash([]);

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
          ctx.fillRect(box.right + 1, hy - 9, 59, 18);
          ctx.strokeRect(box.right + 1, hy - 9, 59, 18);
          ctx.fillStyle = pal.pillText;
          ctx.font = "600 10px ui-monospace, monospace";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(fmtAxisNum(p.spec.dualLiquidation ? Math.abs(val) : val), box.right + 4, hy);
        }
        ctx.restore();
      }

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

        // Highlight dot & left-axis live pill for Fear & Greed overlay on Hero K-Line
        if (p.spec.isHeroKline && this.showHeroFearGreed && s.fear_greed) {
          const fv = s.fear_greed[inspectIdx];
          if (fv !== null && fv !== undefined && Number.isFinite(fv)) {
            const isLight = this.theme === "light";
            const fy = this._yForFearGreed(fv, box);
            const fCol = fgSegmentColor(fv, isLight);
            ctx.save();
            ctx.beginPath();
            ctx.arc(ix, fy, 4.6, 0, Math.PI * 2);
            ctx.fillStyle = fCol;
            ctx.fill();
            ctx.strokeStyle = pal.markerStroke;
            ctx.lineWidth = 1.4;
            ctx.stroke();

            // Live FG value badge on left scale
            const badgeTxt = `FG ${Math.round(fv)} ${fgShortLabel(fv)}`;
            ctx.fillStyle = pal.pillBg;
            ctx.strokeStyle = fCol;
            ctx.lineWidth = 1.2;
            ctx.fillRect(box.left + 3, fy - 9, 64, 18);
            ctx.strokeRect(box.left + 3, fy - 9, 64, 18);
            ctx.fillStyle = fCol;
            ctx.font = "700 10px ui-monospace, monospace";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(badgeTxt, box.left + 7, fy);
            ctx.restore();
          }
        }

        // Highlight active bar's real trade executions on Hero K-Line
        if (p.spec.isHeroKline && this.showHeroTrades) {
          const barTrades = this.payload.trades?.by_bar?.[String(inspectIdx)];
          if (barTrades?.length) {
            for (const ord of barTrades) {
              if (!Number.isFinite(ord.plot_price) || (p.useLog && ord.plot_price <= 0)) continue;
              const ty = this._yForVal(ord.plot_price, p, box);
              const tCol = ord.side === "BUY" ? (this.greenUp ? "#10b981" : "#e11d48") : (this.greenUp ? "#e11d48" : "#0284c7");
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
      const pal = this._palette();
      const pdig = this.payload.crypto?.price_digits ?? 2;
      const parts = [];

      if (spec.candles) {
        const chg = s.change_pct[idx];
        const col = (chg ?? 0) >= 0 ? pal.up : pal.down;
        parts.push(
          `<span class="txt-muted">${s.dates[idx]}</span>` +
          `<span>O:${fmtVal(s.open[idx], pdig)} H:${fmtVal(s.high[idx], pdig)} L:${fmtVal(s.low[idx], pdig)}</span>` +
          `<span style="color:${col};font-weight:700">C:${fmtVal(s.close[idx], pdig)} (${chg !== null ? (chg >= 0 ? "+" : "") + chg.toFixed(2) + "%" : "--"})</span>`
        );
      }
      if (spec.volumeBars) {
        parts.push(`<span>Vol:${fmtAxisNum(s.volume[idx])}</span>`);
      }
      if (spec.dualLiquidation) {
        parts.push(
          `<span style="color:#f43f5e">多爆:$${fmtAxisNum(s.liq_long_usd?.[idx])}</span>` +
          `<span style="color:#10b981">空爆:$${fmtAxisNum(s.liq_short_usd?.[idx])}</span>` +
          `<span>Imb:${fmtVal(s.liq_imbalance?.[idx], 2)}</span>`
        );
      }
      if (spec.histKey) {
        const hv = s[spec.histKey]?.[idx];
        const col = (hv ?? 0) >= 0 ? pal.up : pal.down;
        const lbl = spec.histKey === "funding_bp" ? "费率" : "2×Hist";
        const sfx = spec.histKey === "funding_bp" ? "bp" : "";
        parts.push(`<span style="color:${col}">${lbl}:${fmtVal(hv, 2, sfx)}</span>`);
      }
      if (spec.lines) {
        for (const ln of spec.lines) {
          if (spec.candles && ln.key === "close") continue;
          const v = s[ln.key]?.[idx];
          const c = this._resolveColor(ln.color);
          const dg = ln.digits !== undefined ? ln.digits : pdig;
          const txt = dg === 0 ? fmtAxisNum(v) : fmtVal(v, dg, ln.suffix || "");
          parts.push(`<span style="color:${c}">${ln.label}:${txt}</span>`);
        }
      }
      if (spec.isHeroKline && this.showHeroFearGreed && s.fear_greed) {
        const fv = s.fear_greed[idx];
        const fCol = fgSegmentColor(fv ?? 50, this.theme === "light");
        const fTxt = fv !== null && fv !== undefined ? `${Math.round(fv)}(${fgShortLabel(fv)})` : "--";
        parts.push(`<span style="color:${fCol};font-weight:800">恐慌贪婪:${fTxt}</span>`);
      }
      if (spec.isHeroKline && this.showHeroTrades) {
        const barTrades = this.payload.trades?.by_bar?.[String(idx)];
        if (barTrades?.length) {
          const tags = barTrades.map((o) => {
            const c = o.side === "BUY" ? (this.greenUp ? "#34d399" : "#fb7185") : (this.greenUp ? "#fb7185" : "#38bdf8");
            const sTxt = o.side === "BUY" ? "买" : "卖";
            return `<span style="color:${c};font-weight:800">★${sTxt}${o.quantity}@$${fmtVal(o.price, pdig)}</span>`;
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

        this.hoverIdx = this._indexForX(x, box);
        this.hoverPanelId = p.spec.id;
        this.hoverY = y;
        this.drawAllOverlays();
        if (this.lockedIdx === null) this.onCursorChange(this.activeInspectIndex());
      });

      el.addEventListener("mouseleave", () => {
        if (this.isDragging) return;
        this.hoverIdx = null;
        this.hoverPanelId = null;
        this.hoverY = null;
        this.drawAllOverlays();
        if (this.lockedIdx === null) this.onCursorChange(this.activeInspectIndex());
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
          if (idx !== null) this.lockDay(idx, e.clientX, e.clientY);
        }
      });

      el.addEventListener("dblclick", () => this.resetZoom());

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

  window.CryptoChartBoard = CryptoChartBoard;
})();
