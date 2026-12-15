"""v3 逐持仓分析、持有期价格路径和组合层面的描述性归因。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.cn_a_uptrend.position_analysis import PositionAnalysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis as build_base_analysis
from strategies.cn_a_uptrend.position_analysis import build_position_analysis_report as build_base_report


@dataclass
class DeepPositionAnalysis:
    positions: pd.DataFrame
    reductions: pd.DataFrame
    metrics: dict


def _pct(value: float | None, signed: bool = True) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _money(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:+,.2f}"


def _number(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.4f}"


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if abs(denominator) > 1e-12 else None


def build_position_analysis(report_dir: Path, close: pd.DataFrame) -> PositionAnalysis:
    return build_base_analysis(report_dir, close, version="v3", require_macd=False)


def add_price_paths(analysis: PositionAnalysis, close: pd.DataFrame) -> PositionAnalysis:
    positions = analysis.positions.copy()
    reductions = analysis.reductions.copy()
    close = close.copy(deep=False)
    close.index = pd.to_datetime(close.index)
    close.columns = close.columns.astype(str)
    close = close.sort_index().where(lambda frame: frame > 0)
    path_rows = []
    for row in positions.itertuples():
        if row.code not in close.columns:
            raise ValueError(f"行情缓存缺少股票 {row.code}")
        events = reductions.loc[reductions["position_id"].eq(row.position_id)].sort_values("exit_date")
        entry_i = close.index.get_loc(row.entry_date)
        if not isinstance(entry_i, (int, np.integer)):
            raise ValueError(f"{row.position_id} 的买入日期不唯一")
        dates = [row.entry_date]
        prices = [row.entry_open]
        if row.status == "closed":
            if events.empty:
                raise ValueError(f"{row.position_id} 已清仓但没有卖出记录")
            final = events.iloc[-1]
            final_date = final["exit_date"]
            final_i = close.index.get_loc(final_date)
            daily = close[row.code].iloc[entry_i:final_i]
            dates.extend(daily.index)
            prices.extend(daily.to_numpy(float))
            dates.append(final_date)
            prices.append(float(final["exit_open"]))
        else:
            final_date = row.mark_date
            final_i = close.index.get_loc(final_date)
            daily = close[row.code].iloc[entry_i:final_i + 1]
            dates.extend(daily.index)
            prices.extend(daily.to_numpy(float))
        values = np.asarray(prices, dtype=float)
        valid = np.isfinite(values) & (values > 0)
        values = values[valid]
        valid_dates = pd.DatetimeIndex(dates)[valid]
        if values.size < 1:
            raise ValueError(f"{row.position_id} 缺少有效持有期价格")
        running_peak = np.maximum.accumulate(values)
        max_i = int(np.argmax(values))
        min_i = int(np.argmin(values))
        end_price = float(values[-1])
        peak = float(values[max_i])
        first_date = events["exit_date"].min() if not events.empty else pd.NaT
        first_net_ret = float(events.iloc[0]["net_ret"]) if not events.empty else np.nan
        path_rows.append({
            "mfe_price": values[max_i] / row.entry_open - 1.0,
            "mae_price": values[min_i] / row.entry_open - 1.0,
            "mfe_date": valid_dates[max_i], "mae_date": valid_dates[min_i],
            "entry_to_mfe_days": close.index.get_loc(valid_dates[max_i]) - entry_i,
            "end_price": end_price, "end_price_return": end_price / row.entry_open - 1.0,
            "peak_to_end": end_price / peak - 1.0,
            "price_max_drawdown": float(np.min(values / running_peak - 1.0)),
            "first_reduction_date": first_date,
            "first_reduction_days": (close.index.get_loc(first_date) - entry_i
                                     if not pd.isna(first_date) else np.nan),
            "first_reduction_net_ret": first_net_ret,
        })
    positions = pd.concat([positions.reset_index(drop=True), pd.DataFrame(path_rows)], axis=1)
    return PositionAnalysis(positions, reductions)


def build_deep_metrics(analysis: PositionAnalysis, summary: dict, report_dir: Path) -> dict:
    positions = analysis.positions
    reductions = analysis.reductions
    closed = positions.loc[positions["status"].eq("closed")]
    open_positions = positions.loc[positions["status"].eq("open")]
    winners = closed.loc[closed["net_pnl"].gt(0)]
    losers = closed.loc[closed["net_pnl"].le(0)]
    total_pnl = float(positions["net_pnl"].sum())
    top = positions.nlargest(1, "net_pnl").iloc[0]
    industry = positions.groupby("industry")["net_pnl"].sum().sort_values(ascending=False)

    def path_group(frame: pd.DataFrame) -> dict:
        if frame.empty:
            return {
                "count": 0, "mfe_median": None, "mae_median": None,
                "end_price_return_median": None, "peak_to_end_median": None,
                "price_max_drawdown_median": None, "holding_days_mean": None,
                "first_reduction_days_median": None, "first_reduction_net_ret_median": None,
            }
        return {
            "count": int(len(frame)), "mfe_median": float(frame["mfe_price"].median()),
            "mae_median": float(frame["mae_price"].median()),
            "end_price_return_median": float(frame["end_price_return"].median()),
            "peak_to_end_median": float(frame["peak_to_end"].median()),
            "price_max_drawdown_median": float(frame["price_max_drawdown"].median()),
            "holding_days_mean": float(frame["holding_days"].mean()),
            "first_reduction_days_median": float(frame["first_reduction_days"].median()),
            "first_reduction_net_ret_median": float(frame["first_reduction_net_ret"].median()),
        }

    daily = pd.read_csv(report_dir / "daily_v3.csv", parse_dates=["date"])
    gross_return = float((1.0 + daily["ret_gross"]).prod() - 1.0)
    net_return = float((1.0 + daily["ret_net"]).prod() - 1.0)
    monthly = pd.read_csv(report_dir / "monthly_returns.csv")
    monthly_values = monthly["v3"]
    worst_month_i = int(monthly_values.idxmin())
    best_month_i = int(monthly_values.idxmax())
    stage = reductions.groupby("exit_stage").agg(
        events=("position_id", "size"), net_pnl=("net_pnl", "sum"),
        avg_net_ret=("net_ret", "mean"), median_net_ret=("net_ret", "median"),
        avg_holding_days=("holding_days", "mean"),
    ).reset_index()
    stage3 = reductions.loc[reductions["exit_stage"].eq(3)]
    return {
        "window": {"start": summary["start"], "end": summary["end"]},
        "portfolio": {
            "total_return": float(summary["v3"]["total_return"]),
            "max_drawdown": float(summary["v3"]["max_drawdown"]),
            "net_profit": total_pnl, "total_cost": float(summary["total_cost"]),
            "gross_return_before_cost": gross_return, "net_return": net_return,
            "compounded_cost_drag": gross_return - net_return,
            "average_cash": float(summary["v3"]["cash_mean"]),
            "turnover_per_year": float(summary["v3"]["turnover_yr"]),
        },
        "positions": {
            "total": int(len(positions)), "closed": int(len(closed)), "open": int(len(open_positions)),
            "winners": int(len(winners)), "losers": int(len(losers)),
            "win_rate": _ratio(len(winners), len(closed)),
            "avg_net_ret": float(closed["net_ret"].mean()),
            "median_net_ret": float(closed["net_ret"].median()),
            "avg_winner_ret": float(winners["net_ret"].mean()) if not winners.empty else None,
            "avg_loser_ret": float(losers["net_ret"].mean()) if not losers.empty else None,
            "winner_pnl": float(winners["net_pnl"].sum()), "loser_pnl": float(losers["net_pnl"].sum()),
            "closed_net_pnl": float(closed["net_pnl"].sum()),
            "open_net_pnl": float(open_positions["net_pnl"].sum()),
            "open_unrealized_pnl": float(open_positions["unrealized_pnl"].sum()),
            "open_share_of_total_profit": _ratio(float(open_positions["net_pnl"].sum()), total_pnl),
        },
        "paths": {
            "closed": path_group(closed), "winners": path_group(winners), "losers": path_group(losers),
            "losers_never_above_entry": int(losers["mfe_price"].le(0).sum()),
            "losers_never_above_entry_share": _ratio(int(losers["mfe_price"].le(0).sum()), len(losers)),
            "losers_reached_5pct": int(losers["mfe_price"].ge(0.05).sum()),
            "losers_reached_5pct_share": _ratio(int(losers["mfe_price"].ge(0.05).sum()), len(losers)),
            "losers_reached_10pct": int(losers["mfe_price"].ge(0.10).sum()),
            "losers_reached_10pct_share": _ratio(int(losers["mfe_price"].ge(0.10).sum()), len(losers)),
        },
        "exits": {
            "by_stage": stage.to_dict("records"),
            "stage3_events": int(len(stage3)),
            "stage3_negative_share": _ratio(int(stage3["net_ret"].le(0).sum()), len(stage3)),
            "stage3_avg_net_ret": float(stage3["net_ret"].mean()) if not stage3.empty else None,
            "stage3_net_pnl": float(stage3["net_pnl"].sum()),
        },
        "entries": {
            "all_momentum_median": float(positions["momentum"].median()),
            "all_bias_median": float(positions["bias"].median()),
            "all_close_sma120_median": float(
                (positions["entry_signal_close"] / positions["entry_sma120"] - 1.0).median()),
            "all_volatility_median": float(positions["volatility"].median()),
            "all_r2_median": float(positions["trend_r2"].median()),
            "winner_momentum_median": float(winners["momentum"].median()) if not winners.empty else None,
            "loser_momentum_median": float(losers["momentum"].median()) if not losers.empty else None,
            "winner_bias_median": float(winners["bias"].median()) if not winners.empty else None,
            "loser_bias_median": float(losers["bias"].median()) if not losers.empty else None,
        },
        "concentration": {
            "top_position_id": str(top["position_id"]), "top_code": str(top["code"]),
            "top_industry": str(top["industry"]), "top_net_pnl": float(top["net_pnl"]),
            "top_net_ret": float(top["net_ret"]),
            "net_without_top1": total_pnl - float(top["net_pnl"]),
            "net_without_top5": total_pnl - float(positions.nlargest(5, "net_pnl")["net_pnl"].sum()),
            "top_two_industries": [str(value) for value in industry.index[:2]],
            "top_two_industry_pnl": float(industry.iloc[:2].sum()),
        },
        "time": {
            "positive_months": int(monthly_values.gt(0).sum()), "months": int(len(monthly_values)),
            "positive_month_share": _ratio(int(monthly_values.gt(0).sum()), len(monthly_values)),
            "worst_month": str(monthly.loc[worst_month_i, "month"]),
            "worst_month_return": float(monthly_values.loc[worst_month_i]),
            "best_month": str(monthly.loc[best_month_i, "month"]),
            "best_month_return": float(monthly_values.loc[best_month_i]),
        },
    }


def build_deep_sections(analysis: PositionAnalysis, metrics: dict) -> str:
    p, paths, exits = metrics["positions"], metrics["paths"], metrics["exits"]
    entries, concentration = metrics["entries"], metrics["concentration"]
    portfolio, time = metrics["portfolio"], metrics["time"]
    losers = analysis.positions.loc[
        analysis.positions["status"].eq("closed") & analysis.positions["net_pnl"].le(0)
    ]
    givebacks = losers.nsmallest(5, "peak_to_end")
    lines = [
        "## 深度归因：收益不好的原因", "",
        "### 1. 完整持仓期望与收益来源", "",
        "| 已清仓 | 盈利 / 亏损 | 清仓胜率 | 平均净收益 | 中位净收益 | 平均盈利 | 平均亏损 | 已清仓净盈亏 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {p['closed']} | {p['winners']} / {p['losers']} | {_pct(p['win_rate'], False)} | "
        f"{_pct(p['avg_net_ret'])} | {_pct(p['median_net_ret'])} | {_pct(p['avg_winner_ret'])} | "
        f"{_pct(p['avg_loser_ret'])} | {_money(p['closed_net_pnl'])} |", "",
        f"- 盈利持仓合计 **{_money(p['winner_pnl'])}**，亏损持仓合计 **{_money(p['loser_pnl'])}**。",
        f"- 期末未平仓净盈亏 **{_money(p['open_net_pnl'])}**，其中浮动盈亏 **{_money(p['open_unrealized_pnl'])}**；"
        "组合结果与已清仓结果必须分开判断。", "",
        "### 2. 买入后是没有趋势，还是浮盈回吐", "",
        "MFE/MAE 使用实际买入开盘价、持有期每日收盘和最终实际卖出开盘价；未平仓使用期末收盘。它们是股票价格路径，不含分级减仓和费用。", "",
        "| 分组 | 数量 | MFE 中位 | MAE 中位 | 终点价格收益中位 | 峰值至终点中位 | 平均持有日 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("全部已清仓", "closed"), ("盈利持仓", "winners"), ("亏损持仓", "losers")):
        values = paths[key]
        lines.append(
            f"| {label} | {values['count']} | {_pct(values['mfe_median'])} | {_pct(values['mae_median'])} | "
            f"{_pct(values['end_price_return_median'])} | {_pct(values['peak_to_end_median'])} | "
            f"{_number(values['holding_days_mean'])} |"
        )
    lines += [
        "",
        f"- 亏损持仓中，**{paths['losers_never_above_entry']}/{p['losers']}** 笔从未高于实际买入价"
        f"（{_pct(paths['losers_never_above_entry_share'], False)}），属于入场后没有形成有效上涨。",
        f"- **{paths['losers_reached_5pct']}/{p['losers']}** 笔曾达到 +5% MFE 却最终亏损"
        f"（{_pct(paths['losers_reached_5pct_share'], False)}）；达到 +10% 后仍亏损的有 "
        f"**{paths['losers_reached_10pct']}** 笔，属于浮盈回吐/退出滞后。",
        "", "浮盈回吐最明显的亏损持仓：", "",
        "| 持仓ID | 代码 | 行业 | MFE | 峰值至终点 | 实际净收益 | 净盈亏 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in givebacks.itertuples():
        lines.append(
            f"| {row.position_id} | {row.code} | {row.industry} | {_pct(row.mfe_price)} | "
            f"{_pct(row.peak_to_end)} | {_pct(row.net_ret)} | {_money(row.net_pnl)} |"
        )
    lines += [
        "", "### 3. 退出机制与持有期", "",
        "| 本次最高退出级别 | 减仓事件 | 平均净收益 | 中位净收益 | 平均持有日 | 净盈亏 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in exits["by_stage"]:
        lines.append(
            f"| {row['exit_stage']} | {row['events']} | {_pct(row['avg_net_ret'])} | "
            f"{_pct(row['median_net_ret'])} | {_number(row['avg_holding_days'])} | {_money(row['net_pnl'])} |"
        )
    lines += [
        "",
        f"- 第三级 SMA120 清仓事件 {exits['stage3_events']} 次，非正收益占比 "
        f"**{_pct(exits['stage3_negative_share'], False)}**，平均本次净收益 **{_pct(exits['stage3_avg_net_ret'])}**，"
        f"合计 **{_money(exits['stage3_net_pnl'])}**。",
        f"- 全部已清仓首次减仓日的持仓日中位数为 **{_number(paths['closed']['first_reduction_days_median'])}**，"
        f"首次减仓净收益中位数 **{_pct(paths['closed']['first_reduction_net_ret_median'])}**。",
        "- 第一级/第二级只卖初始仓位各 1/3，第三级才清空；该结构能保留大趋势，也会让剩余仓位承受更长回撤。", "",
        "### 4. 买入位置与选股特征", "",
        "| 分组 | 120日动量中位 | SMA5/SMA120乖离中位 | 收盘/SMA120中位 | 波动率中位 | R²中位 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 全部持仓 | {_pct(entries['all_momentum_median'])} | {_pct(entries['all_bias_median'])} | "
        f"{_pct(entries['all_close_sma120_median'])} | {_pct(entries['all_volatility_median'], False)} | "
        f"{_number(entries['all_r2_median'])} |",
        f"| 已清仓盈利 | {_pct(entries['winner_momentum_median'])} | {_pct(entries['winner_bias_median'])} | — | — | — |",
        f"| 已清仓亏损 | {_pct(entries['loser_momentum_median'])} | {_pct(entries['loser_bias_median'])} | — | — | — |",
        "",
        "- 这些指标描述买入时已经存在的趋势，不是未来收益保证。动量和乖离较大意味着策略仍可能在长期上涨后建仓；"
        "但盈利/亏损组的重叠不能用于直接推导新的最优阈值。", "",
        "### 5. 集中度、成本和时间区间", "",
        f"- 最大盈利持仓为 **{concentration['top_position_id']} / {concentration['top_code']} / "
        f"{concentration['top_industry']}**，净收益 {_pct(concentration['top_net_ret'])}，净盈亏 "
        f"**{_money(concentration['top_net_pnl'])}**。去掉它后组合净盈亏为 **{_money(concentration['net_without_top1'])}**；"
        f"去掉前 5 笔后为 **{_money(concentration['net_without_top5'])}**。",
        f"- 盈利最高的两个行业为 **{'、'.join(concentration['top_two_industries'])}**，合计净盈亏 "
        f"**{_money(concentration['top_two_industry_pnl'])}**。行业数量上限不等于盈利来源分散。",
        f"- 不计成本的日收益复利为 **{_pct(portfolio['gross_return_before_cost'])}**，实际净收益复利为 "
        f"**{_pct(portfolio['net_return'])}**，成本导致的复合收益差约 **{_pct(portfolio['compounded_cost_drag'])}**；"
        f"现金比例日均 **{_pct(portfolio['average_cash'], False)}**。成本会放大问题，但不能单独解释持仓期望为负。",
        f"- 盈利月份 **{time['positive_months']}/{time['months']}**；最差月份 **{time['worst_month']} "
        f"{_pct(time['worst_month_return'])}**，最好月份 **{time['best_month']} {_pct(time['best_month_return'])}**。",
        "", "### 6. 原因归纳", "",
        "1. **入场后的趋势延续不足**：低清仓胜率和亏损持仓的 MFE/MAE 显示，过去 120 日上升与平稳并不意味着买入后继续上涨。",
        "2. **部分亏损来自浮盈回吐，另一部分从未有效上涨**：两类原因需要分开，不能统一解释为止损太紧或太松。",
        "3. **退出存在滞后与剩余仓位风险**：SMA5/SMA120 的最后确认较慢，分级减仓同时保留了后续趋势收益和回撤暴露。",
        "4. **组合结果依赖少数持仓、行业和未平仓估值**：平均收益、组合净利润和典型持仓体验可能明显不同。",
        "5. **成本与再建仓放大净亏损，但不是唯一根因**：即使扣除成本前，也应同时检查价格路径和清仓期望。",
        "6. **区间依赖明显**：同一 v3 在两个窗口结果不同，说明当前规则更像特定行情下的趋势暴露，而不是已验证的稳定选股优势。",
        "",
        "以上是基于既有交易的描述性诊断，不构成参数调优结论。若要确认某个原因的独立作用，应冻结其他规则做消融或向前验证。",
        "",
    ]
    return "\n".join(lines)


def write_position_analysis(report_dir: Path, close: pd.DataFrame, output: Path) -> DeepPositionAnalysis:
    summary = json.loads(report_dir.with_suffix(".json").read_text(encoding="utf-8"))
    analysis = add_price_paths(build_position_analysis(report_dir, close), close)
    metrics = build_deep_metrics(analysis, summary, report_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = output.with_suffix("")
    asset_dir.mkdir(parents=True, exist_ok=True)
    analysis.positions.to_csv(asset_dir / "position_details_v3.csv", index=False)
    analysis.reductions.to_csv(asset_dir / "position_reductions_v3.csv", index=False)
    (asset_dir / "deep_analysis_v3.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report = build_base_report(analysis, summary, report_dir, asset_dir, version="v3")
    deep_sections = build_deep_sections(analysis, metrics)
    marker = "\n## 全部持仓总览"
    if marker not in report:
        raise ValueError("基础持仓报告缺少总览章节")
    report = report.replace(marker, f"\n{deep_sections}\n## 全部持仓总览", 1)
    output.write_text(report, encoding="utf-8")
    return DeepPositionAnalysis(analysis.positions, analysis.reductions, metrics)


__all__ = ["DeepPositionAnalysis", "PositionAnalysis", "build_position_analysis", "add_price_paths",
           "build_deep_metrics", "build_deep_sections", "write_position_analysis"]
