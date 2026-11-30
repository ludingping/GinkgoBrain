"""v8 逐持仓短动量依据、快速退出时间线和买入后价格路径。"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.position_analysis import PositionAnalysis
from strategies.cn_a_uptrend_v3.position_analysis import add_price_paths

EXIT_REASON_LABELS = {
    "ema3_x_ema8": "EMA3 下穿 EMA8",
    "close_below_prev3_low": "收盘跌破此前 3 日最低收盘",
    "time_exit_5d": "第 5 个持仓交易日时间退出",
}


def _read(report_dir: Path, name: str, dates: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(report_dir / name, dtype={"code": str})
    for column in dates:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


def _pct(value: float, signed: bool = True) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _number(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.4f}"


def _price(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.2f}"


def _money(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:+,.2f}"


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def build_position_analysis(report_dir: Path, close: pd.DataFrame, amount: pd.DataFrame,
                            mask: pd.DataFrame, industry: pd.Series) -> PositionAnalysis:
    positions = _read(report_dir, "positions_v8.csv", ["signal_date", "entry_date", "exit_date", "mark_date"])
    selections = _read(report_dir, "selections_v8.csv", ["signal_date", "entry_date"])
    reductions = _read(
        report_dir, "reductions_v8.csv", ["signal_date", "entry_date", "exit_signal_date", "exit_date"],
    )
    exit_signals = _read(report_dir, "exit_signals_v8.csv", ["signal_date", "execution_date"])
    entry_columns = [
        "code", "signal_date", "entry_date", "rank", "r5", "industry_r5", "excess5", "signal_close",
        "previous_high20", "sma20", "amount", "amount_ma20", "amount_ratio", "entry_gap",
    ]
    selections = selections.loc[selections["status"].eq("filled"), entry_columns]
    details = positions.merge(
        selections, on=["code", "signal_date", "entry_date"], how="left", validate="one_to_one", indicator=True,
    )
    if not details["_merge"].eq("both").all():
        raise ValueError("v8 实际持仓与已成交进入信号无法一一对应")
    details = details.drop(columns="_merge")
    close = close.copy(deep=False).sort_index()
    amount = amount.copy(deep=False).reindex(index=close.index, columns=close.columns)
    mask = mask.copy(deep=False).reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    close.columns = close.columns.astype(str)
    amount.columns = amount.columns.astype(str)
    mask.columns = mask.columns.astype(str)
    industry = industry.copy()
    industry.index = industry.index.astype(str)
    cache: dict[str, pd.DataFrame] = {}

    def stock_indicators(code: str) -> pd.DataFrame:
        if code not in cache:
            stock = close[code]
            ema3 = stock.ewm(span=3, min_periods=3, adjust=False).mean()
            ema8 = stock.ewm(span=8, min_periods=8, adjust=False).mean()
            cache[code] = pd.DataFrame({
                "close": stock, "sma20": stock.rolling(20, min_periods=20).mean(),
                "previous_high20": stock.shift(1).rolling(20, min_periods=20).max(),
                "previous_low3": stock.shift(1).rolling(3, min_periods=3).min(),
                "r5": stock / stock.shift(5) - 1.0, "ema3": ema3, "ema8": ema8,
            })
        return cache[code]

    entry_basis = []
    forward_rows = []
    for row in details.itertuples():
        frame = stock_indicators(row.code)
        loc = close.index.get_loc(row.signal_date)
        if not isinstance(loc, (int, np.integer)) or loc < 20:
            raise ValueError(f"{row.position_id} 缺少完整突破历史")
        current = frame.iloc[loc]
        previous_breakouts = []
        for previous_i in range(loc - 5, loc):
            window = close[row.code].iloc[previous_i - 20:previous_i]
            high = window.max() if window.count() == 20 else np.nan
            previous_breakouts.append(bool(np.isfinite(high) and close[row.code].iloc[previous_i] > high))
        peers = industry.loc[industry.eq(row.industry)].index.intersection(close.columns)
        peer_r5 = close[peers].iloc[loc] / close[peers].iloc[loc - 5] - 1.0
        valid_peers = mask[peers].iloc[loc] & peer_r5.notna()
        expected_industry_r5 = peer_r5.loc[valid_peers].mean()
        expected_amount_ma20 = amount[row.code].iloc[loc - 20:loc].mean()
        expected = {
            "r5": current["r5"], "industry_r5": expected_industry_r5,
            "excess5": current["r5"] - expected_industry_r5, "signal_close": current["close"],
            "previous_high20": current["previous_high20"], "sma20": current["sma20"],
            "amount": amount[row.code].iloc[loc], "amount_ma20": expected_amount_ma20,
            "amount_ratio": amount[row.code].iloc[loc] / expected_amount_ma20,
            "entry_gap": row.entry_open / current["close"] - 1.0,
        }
        for name, value in expected.items():
            if not np.isclose(getattr(row, name), value, rtol=1e-10, atol=1e-12):
                raise ValueError(f"{row.position_id} 的 {name} 与行情重算不一致")
        valid_entry = (
            current["close"] > current["previous_high20"] and not any(previous_breakouts)
            and current["close"] > current["sma20"] and row.r5 > 0 and row.excess5 >= 0.05
            and row.amount_ratio >= 1.5 and row.entry_gap <= 0.03
            and close.index[loc + 1] == row.entry_date
        )
        if not valid_entry:
            raise ValueError(f"{row.position_id} 不满足 v8 首次突破、相对强度、量能或 T+1 跳空条件")
        entry_basis.append(
            f"首次突破：收盘 {_price(row.signal_close)} > 此前20日最高收盘 {_price(row.previous_high20)}，"
            f"此前5日无突破，且收盘 > SMA20 {_price(row.sma20)}；"
            f"短动量：5日收益 {_pct(row.r5)} > 0，行业成分等权 {_pct(row.industry_r5)}，"
            f"超额 {_pct(row.excess5)} ≥ 5%，当日合格候选第 {int(row.rank)} 名；"
            f"量能代理：成交额 {row.amount:,.0f} / 此前20日均额 {row.amount_ma20:,.0f} = "
            f"{_number(row.amount_ratio)} ≥ 1.50；T+1开盘 {_price(row.entry_open)}，"
            f"跳空 {_pct(row.entry_gap)} ≤ 3%。"
        )
        forward = {}
        entry_i = close.index.get_loc(row.entry_date)
        for horizon in (1, 3, 5):
            target_i = entry_i + horizon
            forward[f"fwd_{horizon}d"] = (
                close[row.code].iloc[target_i] / row.entry_open - 1.0 if target_i < len(close)
                and np.isfinite(close[row.code].iloc[target_i]) else np.nan
            )
        forward_rows.append(forward)
    details["entry_basis"] = entry_basis
    details = pd.concat([details.reset_index(drop=True), pd.DataFrame(forward_rows)], axis=1)

    signal_lookup = {row.position_id: row for row in exit_signals.itertuples()}
    exit_reasons_cn = []
    exit_basis = []
    for row in reductions.itertuples():
        signal = signal_lookup.get(row.position_id)
        if signal is None:
            raise ValueError(f"{row.position_id} 缺少退出信号")
        position = details.loc[details["position_id"].eq(row.position_id)].iloc[0]
        frame = stock_indicators(position["code"])
        loc = close.index.get_loc(signal.signal_date)
        entry_i = close.index.get_loc(position["entry_date"])
        current = frame.iloc[loc]
        previous = frame.iloc[loc - 1]
        holding_days = loc - entry_i
        reasons = []
        basis = []
        ema_cross = previous["ema3"] >= previous["ema8"] and current["ema3"] < current["ema8"]
        structure_exit = np.isfinite(current["previous_low3"]) and current["close"] < current["previous_low3"]
        if ema_cross:
            reasons.append("ema3_x_ema8")
            basis.append(
                f"EMA：前日 EMA3 {_number(previous['ema3'])} ≥ EMA8 {_number(previous['ema8'])}，"
                f"当日 {_number(current['ema3'])} < {_number(current['ema8'])}"
            )
        if structure_exit:
            reasons.append("close_below_prev3_low")
            basis.append(
                f"价格结构：收盘 {_price(current['close'])} < 此前3日最低收盘 {_price(current['previous_low3'])}"
            )
        if holding_days >= 4:
            reasons.append("time_exit_5d")
            basis.append(f"时间：第 {holding_days + 1} 个持仓交易日，达到第5日时限")
        if "|".join(reasons) != signal.exit_reason or row.exit_reason != signal.exit_reason:
            raise ValueError(f"{row.position_id} 的退出原因与行情重算不一致")
        if int(signal.holding_days) != holding_days:
            raise ValueError(f"{row.position_id} 的退出持仓日不一致")
        expected_execution_i = loc + 1 + int(row.exit_delay_days)
        if close.index[expected_execution_i] != row.exit_date:
            raise ValueError(f"{row.position_id} 的退出成交日或延迟不一致")
        exit_reasons_cn.append("；".join(EXIT_REASON_LABELS[value] for value in reasons))
        exit_basis.append("；".join(basis))
    reductions["exit_reason_cn"] = exit_reasons_cn
    reductions["exit_basis"] = exit_basis
    details = details.sort_values(["entry_date", "position_id"], kind="stable").reset_index(drop=True)
    return add_price_paths(PositionAnalysis(details, reductions), close)


def _overview_table(positions: pd.DataFrame) -> list[str]:
    lines = [
        "| 持仓ID | 代码 | 行业 | 信号日 | 买入日 | 买入价 | 卖出日 | 持有交易日 | 净收益 | 净盈亏 | 状态 |",
        "|---|---|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for row in positions.itertuples():
        lines.append(
            f"| {row.position_id} | {row.code} | {row.industry} | {_date(row.signal_date)} | "
            f"{_date(row.entry_date)} | {_price(row.entry_open)} | {_date(row.exit_date)} | "
            f"{row.holding_days} | {_pct(row.net_ret)} | {_money(row.net_pnl)} | "
            f"{'未平仓' if row.status == 'open' else '已清仓'} |"
        )
    return lines


def _pnl_table(frame: pd.DataFrame) -> list[str]:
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
                                   asset_dir: Path) -> str:
    positions, reductions = analysis.positions, analysis.reductions
    metrics = summary["v8"]
    closed = positions.loc[positions["status"].eq("closed")]
    open_positions = positions.loc[positions["status"].eq("open")]
    lines = [
        "# v8 脉冲突破逐持仓明细与快进快出检验", "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- 来源：`{report_dir.name}`；窗口 {summary['start']} → {summary['end']}。",
        "- 买入价和卖出价均为实际 T+1 开盘价；信号指标使用此前收盘。退出受阻时同时列示延迟。",
        "- 买入后1/3/5日收益和 MFE/MAE 都是描述性价格路径，不是另一套可执行策略收益。",
        f"- [逐持仓完整 CSV]({asset_dir.name}/position_details_v8.csv) · "
        f"[逐次卖出完整 CSV]({asset_dir.name}/position_reductions_v8.csv)", "",
        "## 盈亏与持仓周期概览", "",
        "| 总收益 | 最大回撤 | 期末权益 | 成本 | 已清仓 | 清仓胜率 | 平均持有日 | 已清仓净盈亏 | 未平仓净盈亏 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {_pct(metrics['total_return'])} | {_pct(metrics['max_drawdown'])} | {summary['final_equity']:,.2f} | "
        f"{summary['total_cost']:,.2f} | {len(closed)} | {_pct(metrics['win_rate'], False)} | "
        f"{metrics['avg_holding_days']:.2f} | {_money(summary['closed_net_pnl'])} | "
        f"{_money(summary['open_net_pnl'])} |", "",
        f"- 共 **{len(positions)}** 笔实际持仓，{len(closed)} 笔已清仓，{len(open_positions)} 笔期末未平仓；"
        f"清仓平均/中位净收益 **{_pct(metrics['avg_net_ret'])} / {_pct(metrics['median_net_ret'])}**。",
        "", "### 买入后的描述性远期收益", "",
        "| 期限 | 样本数 | 平均收益 | 中位收益 | 正收益占比 |", "|---|---:|---:|---:|---:|",
    ]
    for horizon in (1, 3, 5):
        values = summary["forward_returns"][f"fwd_{horizon}d"]
        lines.append(
            f"| {horizon} 日 | {values['count']} | {_pct(values['mean'])} | {_pct(values['median'])} | "
            f"{_pct(values['positive_share'], False)} |"
        )
    lines += [
        "", "### 盈利最多的 5 笔", "", *_pnl_table(positions.nlargest(5, "net_pnl")), "",
        "### 亏损最多的 5 笔", "", *_pnl_table(positions.nsmallest(5, "net_pnl")), "",
        "## 全部持仓总览", "", *_overview_table(positions), "",
        "## 每笔持仓的买入依据与快速卖出时间线", "",
    ]
    for row in positions.itertuples():
        lines += [
            f"<details><summary><strong>{row.position_id} | {row.code} {row.industry} | "
            f"{_date(row.entry_date)} 买 @{_price(row.entry_open)} | 净收益 {_pct(row.net_ret)}</strong></summary>", "",
            f"- **买入**：{_date(row.signal_date)} 收盘信号，{_date(row.entry_date)} 开盘成交；"
            f"数量 {row.entry_units:,.4f}，金额 {row.entry_value:,.2f}，费用 {row.entry_cost:,.2f}。",
            f"- **买入指标依据**：{row.entry_basis}",
            f"- **买入后价格**：1日 {_pct(row.fwd_1d)}，3日 {_pct(row.fwd_3d)}，5日 {_pct(row.fwd_5d)}；"
            f"MFE {_pct(row.mfe_price)}（{_date(row.mfe_date)}），MAE {_pct(row.mae_price)}（{_date(row.mae_date)}），"
            f"峰值到终点 {_pct(row.peak_to_end)}。",
            "- **卖出时间线**：", "",
        ]
        events = reductions.loc[reductions["position_id"].eq(row.position_id)]
        if events.empty:
            lines.append("  - 无已成交卖出。")
        for event in events.itertuples():
            lines += [
                f"  - **{_date(event.exit_signal_date)} 信号 → {_date(event.exit_date)} 开盘 "
                f"@{_price(event.exit_open)}**：{event.exit_reason_cn}。",
                f"    - 判断：{event.exit_basis}。",
                f"    - 成交：全部清仓；净收益 {_pct(event.net_ret)}，净盈亏 {_money(event.net_pnl)}；"
                f"额外延迟 {event.exit_delay_days} 个交易日。",
            ]
        if row.status == "open":
            lines.append(
                f"- **期末估值**：{_date(row.mark_date)} 收盘 @{_price(row.mark_close)}；"
                f"市值 {row.market_value:,.2f}，浮动盈亏 {_money(row.unrealized_pnl)}。"
            )
        lines += [
            f"- **整笔持仓结果**：净盈亏 **{_money(row.net_pnl)}**，净收益 **{_pct(row.net_ret)}**；"
            f"持有 {row.holding_days} 个交易日。", "", "</details>", "",
        ]
    return "\n".join(lines) + "\n"


def write_position_analysis(report_dir: Path, close: pd.DataFrame, amount: pd.DataFrame,
                            mask: pd.DataFrame, industry: pd.Series, output: Path) -> PositionAnalysis:
    summary = json.loads(report_dir.with_suffix(".json").read_text(encoding="utf-8"))
    analysis = build_position_analysis(report_dir, close, amount, mask, industry)
    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = output.with_suffix("")
    asset_dir.mkdir(parents=True, exist_ok=True)
    analysis.positions.to_csv(asset_dir / "position_details_v8.csv", index=False)
    analysis.reductions.to_csv(asset_dir / "position_reductions_v8.csv", index=False)
    report = build_position_analysis_report(analysis, summary, report_dir, asset_dir)
    output.write_text(report, encoding="utf-8")
    return analysis


__all__ = ["PositionAnalysis", "build_position_analysis", "write_position_analysis"]
