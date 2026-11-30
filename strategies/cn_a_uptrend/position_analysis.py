"""将 v3/v5/v6/v7 的进入、逐次退出和完整持仓结果合并为可审计时间线。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_ENTRY_COLUMNS = [
    "code", "signal_date", "entry_date", "rank", "score", "momentum", "volatility", "trend_r2", "bias",
]
MACD_ENTRY_COLUMNS = ["dif", "dea", "macd_hist"]
PULLBACK_ENTRY_COLUMNS = [
    "previous_close", "previous_sma10", "sma10", "sma20", "bias20", "drawdown20", "sma20_slope5",
]
EXIT_REASON_LABELS = {
    "sma5_x_sma20": "一级：SMA5 下穿 SMA20，卖出初始仓位 1/3",
    "sma5_x_sma60": "二级：SMA5 下穿 SMA60，再卖初始仓位 1/3",
    "sma5_x_sma120": "三级：SMA5 下穿 SMA120，清空全部剩余仓位",
}


@dataclass
class PositionAnalysis:
    positions: pd.DataFrame
    reductions: pd.DataFrame


def _read(report_dir: Path, name: str, dates: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(report_dir / f"{name}.csv", dtype={"code": str})
    for column in dates:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


def _number(value: float, digits: int = 4) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def _price(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.2f}"


def _pct(value: float, signed: bool = True) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _money(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:+,.2f}"


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _macd_features(close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ema_fast = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, min_periods=26, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=9, min_periods=9, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    previous_valid = dif.shift(1).notna() & dea.shift(1).notna()
    current_valid = dif.notna() & dea.notna()
    start = dif.shift(1).le(dea.shift(1)) & dif.gt(dea)
    start = start.astype("boolean").where(previous_valid & current_valid)
    return dif, dea, hist, start


def _entry_basis(row: pd.Series, require_macd: bool, pullback_rules: dict | None = None) -> str:
    text = (
        f"趋势：信号收盘 {_price(row.entry_signal_close)} > SMA120 {_price(row.entry_sma120)}，"
        f"SMA120 的 20 日变化 {_pct(row.entry_sma120_slope20)}；"
        f"过热：SMA5 {_price(row.entry_sma5)}，SMA5/SMA120 乖离 {_pct(row.bias)} ≤ 60%；"
        f"平稳：120 日年化波动率 {_pct(row.volatility, False)} ≤ 50%，"
        f"趋势 R² {_number(row.trend_r2)} ≥ 0.50；"
    )
    if require_macd:
        text += (
            f"MACD：前日 DIF {_number(row.previous_dif)} ≤ DEA {_number(row.previous_dea)}，"
            f"当日 DIF {_number(row.dif)} > DEA {_number(row.dea)}，柱 {_number(row.macd_hist)}；"
        )
    else:
        text += "v7 不使用 MACD 作为入场条件；" if pullback_rules is not None else "v3 不使用 MACD 作为入场条件；"
    if pullback_rules is not None:
        text += (
            f"位置：120 日动量 {_pct(row.momentum)} ≤ {pullback_rules['max_momentum120']:.0%}，"
            f"收盘/SMA20 乖离 {_pct(row.bias20)} ∈ [0, {pullback_rules['max_sma20_bias']:.0%}]，"
            f"相对 {pullback_rules['pullback_window']} 日最高收盘回撤 {_pct(row.drawdown20)}；"
            f"SMA20 {_price(row.sma20)}，{pullback_rules['sma20_slope_lookback']} 日变化 "
            f"{_pct(row.sma20_slope5)} > 0；"
            f"企稳：前收盘 {_price(row.previous_close)} ≤ 前 SMA{pullback_rules['reclaim_window']} "
            f"{_price(row.previous_sma10)} → 当收盘 {_price(row.entry_signal_close)} > "
            f"SMA{pullback_rules['reclaim_window']} {_price(row.sma10)}；"
        )
    return text + f"风险调整动量 {_number(row.score)}，当日合格候选第 {int(row['rank'])} 名。"


def build_position_analysis(report_dir: Path, close: pd.DataFrame, *, version: str = "v5",
                            exit_reason_labels: dict[str, str] | None = None,
                            require_macd: bool = True, pullback_rules: dict | None = None) -> PositionAnalysis:
    positions = _read(report_dir, f"positions_{version}", ["signal_date", "entry_date", "exit_date", "mark_date"])
    selections = _read(report_dir, f"selections_{version}", ["signal_date", "entry_date"])
    reductions = _read(
        report_dir, f"reductions_{version}",
        ["signal_date", "entry_date", "exit_signal_date", "exit_date"],
    )
    exit_signals = _read(report_dir, f"exit_signals_{version}", ["signal_date", "execution_date"])
    labels = EXIT_REASON_LABELS if exit_reason_labels is None else exit_reason_labels
    entry_columns = (BASE_ENTRY_COLUMNS + (MACD_ENTRY_COLUMNS if require_macd else [])
                     + (PULLBACK_ENTRY_COLUMNS if pullback_rules is not None else []))
    selections = selections.loc[selections["status"].eq("filled"), entry_columns]
    details = positions.merge(
        selections, on=["code", "signal_date", "entry_date"], how="left",
        validate="one_to_one", indicator=True,
    )
    if not details["_merge"].eq("both").all():
        raise ValueError("实际持仓与已成交进入信号无法一一对应")
    details = details.drop(columns="_merge")

    close = close.copy(deep=False)
    close.index = pd.to_datetime(close.index)
    close.columns = close.columns.astype(str)
    close = close.sort_index().where(lambda frame: frame > 0)
    stock_cache: dict[str, pd.DataFrame] = {}

    def stock_indicators(code: str) -> pd.DataFrame:
        if code not in close.columns:
            raise ValueError(f"行情缓存缺少股票 {code}")
        if code not in stock_cache:
            stock = close[[code]]
            data = pd.DataFrame({
                "close": stock[code], "sma5": stock[code].rolling(5, min_periods=5).mean(),
                "sma120": stock[code].rolling(120, min_periods=120).mean(),
                "momentum120": stock[code] / stock[code].shift(120) - 1.0,
            })
            if require_macd:
                dif, dea, hist, bull_start = _macd_features(stock)
                data = data.assign(dif=dif[code], dea=dea[code], macd_hist=hist[code],
                                   bull_start=bull_start[code])
            if pullback_rules is not None:
                data["sma10"] = stock[code].rolling(
                    pullback_rules["reclaim_window"], min_periods=pullback_rules["reclaim_window"]).mean()
                data["sma20"] = stock[code].rolling(20, min_periods=20).mean()
                data["high20"] = stock[code].rolling(
                    pullback_rules["pullback_window"], min_periods=pullback_rules["pullback_window"]).max()
            stock_cache[code] = data
        return stock_cache[code]

    entry_rows = []
    for row in details.itertuples():
        frame = stock_indicators(row.code)
        loc = close.index.get_loc(row.signal_date)
        if not isinstance(loc, (int, np.integer)) or loc < 1:
            raise ValueError(f"{row.code} 的进入信号缺少有效前一日: {row.signal_date}")
        current = frame.iloc[loc]
        previous = frame.iloc[loc - 1]
        sma120_previous = frame["sma120"].iloc[loc - 20] if loc >= 20 else np.nan
        sma120_slope = current["sma120"] / sma120_previous - 1.0
        recomputed_bias = current["sma5"] / current["sma120"] - 1.0
        if not np.isclose(row.bias, recomputed_bias, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{row.position_id} 的均线乖离与行情重算不一致")
        if not np.isclose(row.momentum, current["momentum120"], rtol=1e-10, atol=1e-12):
            raise ValueError(f"{row.position_id} 的 120 日动量与行情重算不一致")
        previous_dif = previous["dif"] if require_macd else np.nan
        previous_dea = previous["dea"] if require_macd else np.nan
        if require_macd:
            if not np.isclose(row.dif, current["dif"], rtol=1e-10, atol=1e-12):
                raise ValueError(f"{row.position_id} 的 DIF 与行情重算不一致")
            if not np.isclose(row.dea, current["dea"], rtol=1e-10, atol=1e-12):
                raise ValueError(f"{row.position_id} 的 DEA 与行情重算不一致")
            if not bool(current["bull_start"]) or previous["dif"] > previous["dea"]:
                raise ValueError(f"{row.position_id} 不是有效的 MACD 牛市参考起点")
        if pullback_rules is not None:
            slope_lookback = pullback_rules["sma20_slope_lookback"]
            sma20_previous = frame["sma20"].iloc[loc - slope_lookback] if loc >= slope_lookback else np.nan
            expected = {
                "previous_close": previous["close"], "previous_sma10": previous["sma10"],
                "sma10": current["sma10"], "sma20": current["sma20"],
                "bias20": current["close"] / current["sma20"] - 1.0,
                "drawdown20": current["close"] / current["high20"] - 1.0,
                "sma20_slope5": current["sma20"] / sma20_previous - 1.0,
            }
            for name, value in expected.items():
                if not np.isclose(getattr(row, name), value, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"{row.position_id} 的 {name} 与行情重算不一致")
            valid_entry = (
                row.momentum <= pullback_rules["max_momentum120"] + 1e-12
                and -1e-12 <= row.bias20 <= pullback_rules["max_sma20_bias"] + 1e-12
                and -pullback_rules["max_pullback"] - 1e-12 <= row.drawdown20
                <= -pullback_rules["min_pullback"] + 1e-12
                and row.sma20_slope5 > 0
                and row.previous_close <= row.previous_sma10
                and current["close"] > row.sma10
            )
            if not valid_entry:
                raise ValueError(f"{row.position_id} 不满足 v7 回调位置或重新站上条件")
        entry_rows.append({
            "entry_signal_close": current["close"], "entry_sma5": current["sma5"],
            "entry_sma120": current["sma120"], "entry_sma120_slope20": sma120_slope,
            "previous_dif": previous_dif, "previous_dea": previous_dea,
            "entry_gap": row.entry_open / current["close"] - 1.0,
        })
    details = pd.concat([details.reset_index(drop=True), pd.DataFrame(entry_rows)], axis=1)

    signal_lookup = {
        (row.position_id, row.signal_date, int(row.stage)): row
        for row in exit_signals.itertuples()
    }
    exit_basis = []
    exit_reasons_cn = []
    for row in reductions.itertuples():
        stages = [int(value) for value in str(row.exit_stages).split("|")]
        reason_codes = str(row.exit_reason).split("|")
        if len(reason_codes) != len(stages):
            raise ValueError(f"{row.position_id} 的退出原因与级别数量不一致")
        exit_reasons_cn.append("；".join(labels.get(code, code) for code in reason_codes))
        dates = str(row.exit_signal_dates).split("|")
        if len(dates) != len(stages):
            raise ValueError(f"{row.position_id} 的退出日期与级别数量不一致")
        basis = []
        for value, stage in zip(dates, stages):
            signal = signal_lookup.get((row.position_id, pd.Timestamp(value), stage))
            if signal is None:
                raise ValueError(f"{row.position_id} 缺少 {value} 的 {stage} 级退出信号")
            if getattr(signal, "signal_type", "sma_cross") == "sma_state":
                basis.append(
                    f"分段切换检查：当日 SMA{int(signal.short_window)} {_number(signal.short_ma)} < "
                    f"SMA{int(signal.long_window)} {_number(signal.long_ma)}，无需等待新的交叉"
                )
            elif getattr(signal, "signal_type", "sma_cross") == "profit_trailing":
                basis.append(
                    f"浮盈回撤：持仓最高收盘 {_price(signal.reference_price)}，"
                    f"峰值回撤触发价 {_price(signal.trigger_price)}；当日收盘已回落至触发价或以下"
                )
            else:
                basis.append(
                    f"SMA{int(signal.long_window)}：前日 SMA{int(signal.short_window)} "
                    f"{_number(signal.previous_short_ma)} ≥ SMA{int(signal.long_window)} "
                    f"{_number(signal.previous_long_ma)} → 当日 {_number(signal.short_ma)} < "
                    f"{_number(signal.long_ma)}"
                )
        exit_basis.append("；".join(basis))
    reductions["exit_reason_cn"] = exit_reasons_cn
    reductions["exit_basis"] = exit_basis

    timelines = []
    last_reduction_dates = []
    exit_dates_all = []
    exit_prices_all = []
    for row in details.itertuples():
        events = reductions.loc[reductions["position_id"].eq(row.position_id)]
        lines = []
        for event in events.itertuples():
            lines.append(
                f"{event.exit_signal_dates} 信号 → {_date(event.exit_date)} 开盘 @{_price(event.exit_open)}；"
                f"{event.exit_reason_cn}；卖出初始仓位 {_pct(event.exit_fraction, False)}，"
                f"剩余 {_pct(event.remaining_fraction, False)}；本次净收益 {_pct(event.net_ret)}，"
                f"净盈亏 {_money(event.net_pnl)}"
            )
        if row.status == "open":
            lines.append(
                f"期末 {_date(row.mark_date)} 收盘 @{_price(row.mark_close)} 估值；"
                f"剩余 {_pct(row.remaining_fraction, False)}，浮动盈亏 {_money(row.unrealized_pnl)}"
            )
        timelines.append("\n".join(lines) if lines else "无卖出事件")
        last_reduction_dates.append(events["exit_date"].max() if not events.empty else pd.NaT)
        exit_dates_all.append("|".join(_date(value) for value in events["exit_date"]))
        exit_prices_all.append("|".join(_price(value) for value in events["exit_open"]))
    details["last_reduction_date"] = pd.to_datetime(last_reduction_dates)
    details["exit_execution_dates"] = exit_dates_all
    details["exit_prices"] = exit_prices_all
    details["exit_timeline"] = timelines
    details["entry_basis"] = details.apply(
        lambda row: _entry_basis(row, require_macd, pullback_rules), axis=1)
    details = details.sort_values(["entry_date", "position_id"], kind="stable").reset_index(drop=True)
    return PositionAnalysis(details, reductions)


def _overview_table(positions: pd.DataFrame) -> list[str]:
    lines = [
        "| 持仓ID | 代码 | 行业 | 信号日 | 买入日 | 买入价 | 最后卖出日 | 持有交易日 | 剩余 | 净收益 | 净盈亏 | 状态 |",
        "|---|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in positions.itertuples():
        lines.append(
            f"| {row.position_id} | {row.code} | {row.industry} | {_date(row.signal_date)} | "
            f"{_date(row.entry_date)} | {_price(row.entry_open)} | {_date(row.last_reduction_date)} | "
            f"{row.holding_days} | {_pct(row.remaining_fraction, False)} | {_pct(row.net_ret)} | "
            f"{_money(row.net_pnl)} | {'未平仓' if row.status == 'open' else '已清仓'} |"
        )
    return lines


def _pnl_table(frame: pd.DataFrame, industry: bool = False) -> list[str]:
    if industry:
        grouped = frame.groupby("industry", dropna=False).agg(
            positions=("position_id", "size"), net_pnl=("net_pnl", "sum"),
            avg_net_ret=("net_ret", "mean"),
        ).reset_index().sort_values("net_pnl", ascending=False)
        lines = ["| 行业 | 持仓数 | 平均净收益 | 净盈亏 |", "|---|---:|---:|---:|"]
        for row in grouped.itertuples():
            lines.append(f"| {row.industry} | {row.positions} | {_pct(row.avg_net_ret)} | {_money(row.net_pnl)} |")
        return lines
    lines = ["| 持仓ID | 代码 | 行业 | 买入日 | 买入价 | 净收益 | 净盈亏 | 状态 |",
             "|---|---|---|---|---:|---:|---:|---|"]
    for row in frame.itertuples():
        lines.append(
            f"| {row.position_id} | {row.code} | {row.industry} | {_date(row.entry_date)} | "
            f"{_price(row.entry_open)} | {_pct(row.net_ret)} | {_money(row.net_pnl)} | "
            f"{'未平仓' if row.status == 'open' else '已清仓'} |"
        )
    return lines


def build_position_analysis_report(analysis: PositionAnalysis, summary: dict, report_dir: Path,
                                   asset_dir: Path, *, version: str = "v5") -> str:
    positions, reductions = analysis.positions, analysis.reductions
    metrics = summary[version]
    closed = positions.loc[positions["status"].eq("closed")]
    open_positions = positions.loc[positions["status"].eq("open")]
    top = positions.nlargest(5, "net_pnl")
    bottom = positions.nsmallest(5, "net_pnl")
    stage = reductions.groupby("exit_stage").agg(
        events=("position_id", "size"), net_pnl=("net_pnl", "sum"), avg_net_ret=("net_ret", "mean"),
    ).reset_index()
    lines = [
        f"# {version} 逐持仓明细与盈亏分析", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 来源：`{report_dir.name}`；窗口 {summary['start']} → {summary['end']}。",
        "- 买入价是 T+1 实际开盘价；指标判断使用前一收盘信号日。卖出同时列出信号日和实际成交日。",
        f"- 完整持仓净收益包含买卖费用；未平仓持仓还包含期末浮动盈亏，不等于已锁定收益。{version} 没有固定百分比止损。",
        f"- [逐持仓完整 CSV]({asset_dir.name}/position_details_{version}.csv) · "
        f"[逐次卖出完整 CSV]({asset_dir.name}/position_reductions_{version}.csv)", "",
        "## 盈亏概览", "",
        "| 总收益 | 最大回撤 | 期末权益 | 成本 | 已清仓 | 清仓胜率 | 已清仓净盈亏 | 未平仓净盈亏 | 其中浮动盈亏 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {_pct(metrics['total_return'])} | {_pct(metrics['max_drawdown'])} | "
        f"{summary['final_equity']:,.2f} | {summary['total_cost']:,.2f} | {len(closed)} | "
        f"{_pct(metrics['win_rate'], False)} | {_money(summary['closed_net_pnl'])} | "
        f"{_money(summary['open_net_pnl'])} | {_money(summary['open_unrealized_pnl'])} |", "",
        f"- 共 **{len(positions)}** 笔实际持仓，{len(closed)} 笔已清仓，{len(open_positions)} 笔期末未平仓；"
        f"清仓平均净收益 **{_pct(metrics['avg_net_ret'])}**，中位数 **{_pct(metrics['median_net_ret'])}**。",
        "- 以下是持仓层面的描述性归因，不能证明单一入场或退出条件的独立因果效果。", "",
        "### 盈利最多的 5 笔", "", *_pnl_table(top), "",
        "### 亏损最多的 5 笔", "", *_pnl_table(bottom), "",
        "### 按行业归因（含未平仓估值）", "", *_pnl_table(positions, industry=True), "",
        "### 按本次最高退出级别归因（含未平仓持仓的已实现部分）", "",
        "| 级别 | 减仓事件 | 平均本次净收益 | 净盈亏 |", "|---:|---:|---:|---:|",
    ]
    for row in stage.itertuples():
        lines.append(f"| {row.exit_stage} | {row.events} | {_pct(row.avg_net_ret)} | {_money(row.net_pnl)} |")
    lines += ["", f"## 全部持仓总览（{len(positions)} 笔）", "", *_overview_table(positions), "",
              "## 每笔持仓的买入依据与卖出时间线", ""]
    for row in positions.itertuples():
        lines += [
            f"<details><summary><strong>{row.position_id} | {row.code} {row.industry} | "
            f"{_date(row.entry_date)} 买 @{_price(row.entry_open)} | 净收益 {_pct(row.net_ret)}</strong></summary>", "",
            f"- **买入**：{_date(row.signal_date)} 收盘信号，{_date(row.entry_date)} 开盘成交；"
            f"数量 {row.entry_units:,.4f}，金额 {row.entry_value:,.2f}，买入费用 {row.entry_cost:,.2f}；"
            f"相对信号收盘的开盘跳空 {_pct(row.entry_gap)}。",
            f"- **买入指标依据**：{row.entry_basis}",
            f"- **行业与排序**：{row.industry}；风险调整动量 = 120 日动量 {_pct(row.momentum)} / "
            f"年化波动率 {_pct(row.volatility, False)} = {_number(row.score)}。",
        ]
        if "mfe_price" in positions.columns:
            lines.append(
                f"- **持有期价格路径**：最大浮盈 {_pct(row.mfe_price)}（{_date(row.mfe_date)}），"
                f"最大浮亏 {_pct(row.mae_price)}（{_date(row.mae_date)}），最终价格相对买入 {_pct(row.end_price_return)}，"
                f"从峰值到终点 {_pct(row.peak_to_end)}。价格路径不等于分级减仓后的实际净收益。"
            )
        lines += ["- **卖出时间线**：", ""]
        events = reductions.loc[reductions["position_id"].eq(row.position_id)]
        if events.empty:
            lines.append("  - 无卖出事件。")
        for event in events.itertuples():
            lines += [
                f"  - **{_date(event.exit_date)} 开盘 @{_price(event.exit_open)}**：{event.exit_reason_cn}。",
                f"    - 信号：{event.exit_signal_dates}；{event.exit_basis}。",
                f"    - 成交：卖出初始仓位 {_pct(event.exit_fraction, False)}，剩余 {_pct(event.remaining_fraction, False)}；"
                f"本次净收益 {_pct(event.net_ret)}，净盈亏 {_money(event.net_pnl)}；延迟 {event.exit_delay_days} 日。",
            ]
        if row.status == "open":
            lines.append(
                f"- **期末估值**：{_date(row.mark_date)} 收盘 @{_price(row.mark_close)}；剩余 "
                f"{_pct(row.remaining_fraction, False)}，市值 {row.market_value:,.2f}，浮动盈亏 {_money(row.unrealized_pnl)}。"
            )
        lines += [
            f"- **整笔持仓结果**：已实现净盈亏 {_money(row.realized_net_pnl)}，浮动盈亏 "
            f"{_money(row.unrealized_pnl)}，合计净盈亏 **{_money(row.net_pnl)}**，净收益 **{_pct(row.net_ret)}**；"
            f"持有 {row.holding_days} 个交易日。", "", "</details>", "",
        ]
    return "\n".join(lines) + "\n"


def write_position_analysis(report_dir: Path, close: pd.DataFrame, output: Path, *, version: str = "v5",
                            exit_reason_labels: dict[str, str] | None = None,
                            require_macd: bool = True, pullback_rules: dict | None = None) -> PositionAnalysis:
    summary_path = report_dir.with_suffix(".json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    analysis = build_position_analysis(
        report_dir, close, version=version, exit_reason_labels=exit_reason_labels,
        require_macd=require_macd, pullback_rules=pullback_rules,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = output.with_suffix("")
    asset_dir.mkdir(parents=True, exist_ok=True)
    analysis.positions.to_csv(asset_dir / f"position_details_{version}.csv", index=False)
    analysis.reductions.to_csv(asset_dir / f"position_reductions_{version}.csv", index=False)
    report = build_position_analysis_report(analysis, summary, report_dir, asset_dir, version=version)
    output.write_text(report, encoding="utf-8")
    return analysis


__all__ = ["PositionAnalysis", "build_position_analysis", "build_position_analysis_report",
           "write_position_analysis"]
