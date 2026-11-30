"""完整交易明细、CSV 和图表输出。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import EXIT_ARMS, BacktestResult


def enrich_daily(daily: pd.DataFrame, initial_cash: float) -> pd.DataFrame:
    out = daily.copy()
    if "equity" not in out:
        out["equity"] = initial_cash * (1.0 + out["ret_net"]).cumprod()
    if "daily_pnl" not in out:
        out["daily_pnl"] = out["equity"].diff().fillna(out["equity"] - initial_cash)
    if "cash" not in out:
        out["cash"] = out["n"].eq(0).astype(float)
    if "cash_value" not in out:
        out["cash_value"] = out["equity"] * out["cash"]
    if "cost_value" not in out:
        previous = out["equity"].shift(1).fillna(initial_cash)
        out["cost_value"] = out["cost"] * previous
    if "turnover_value" not in out:
        previous = out["equity"].shift(1).fillna(initial_cash)
        out["turnover_value"] = out["turnover"] * previous
    out["nav"] = out["equity"] / initial_cash
    out["cum_return"] = out["nav"] - 1.0
    out["drawdown"] = out["equity"] / out["equity"].cummax() - 1.0
    return out


def period_returns(dailies: dict[str, pd.DataFrame], frequency: str) -> pd.DataFrame:
    columns = {}
    for name, daily in dailies.items():
        periods = daily.index.to_period(frequency)
        columns[name] = daily["ret_net"].groupby(periods).apply(lambda values: (1.0 + values).prod() - 1.0)
    return pd.DataFrame(columns).sort_index()


def trade_group_stats(trades: pd.DataFrame, key: str) -> pd.DataFrame:
    closed = trades.dropna(subset=["exit_date"])
    if closed.empty:
        return pd.DataFrame(columns=[key, "trades", "win_rate", "net_pnl", "avg_net_ret", "avg_holding_days"])
    grouped = closed.groupby(key, dropna=False)
    out = grouped.agg(
        trades=("code", "size"),
        win_rate=("net_ret", lambda values: float((values > 0).mean())),
        net_pnl=("net_pnl", "sum"),
        avg_net_ret=("net_ret", "mean"),
        avg_holding_days=("holding_days", "mean"),
    ).reset_index()
    return out.sort_values("net_pnl", ascending=False)


def _create_charts(dailies: dict[str, pd.DataFrame], results: dict[str, BacktestResult],
                   monthly: pd.DataFrame, asset_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dailies)
    colors = dict(zip(names, plt.cm.tab10.colors[:len(names)]))
    created = []

    fig, ax = plt.subplots(figsize=(13, 7))
    for name, daily in dailies.items():
        ax.plot(daily.index, daily["nav"], label=name, color=colors[name], linewidth=1.4)
    ax.axhline(1.0, color="black", linewidth=0.7, alpha=0.5)
    ax.set_title("Portfolio NAV")
    ax.set_ylabel("NAV (initial = 1.0)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(asset_dir / "equity_curve.png", dpi=160)
    plt.close(fig)
    created.append("equity_curve.png")

    fig, ax = plt.subplots(figsize=(13, 7))
    for name, daily in dailies.items():
        ax.plot(daily.index, daily["drawdown"] * 100, label=name, color=colors[name], linewidth=1.2)
    ax.set_title("Portfolio Drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(asset_dir / "drawdown_curve.png", dpi=160)
    plt.close(fig)
    created.append("drawdown_curve.png")

    values = monthly.T.reindex(names).to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(12, len(monthly) * 1.1), 5.5))
    finite = np.abs(values[np.isfinite(values)])
    limit = max(float(np.percentile(finite, 95)) if finite.size else 0.05, 0.01)
    image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(monthly.index)), [str(value) for value in monthly.index], rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Monthly Net Returns")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            if np.isfinite(values[row, col]):
                color = "white" if abs(values[row, col]) > 0.55 * limit else "black"
                ax.text(col, row, f"{values[row, col]:+.1%}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(image, ax=ax, format=lambda value, _: f"{value:.0%}")
    fig.tight_layout()
    fig.savefig(asset_dir / "monthly_returns.png", dpi=160)
    plt.close(fig)
    created.append("monthly_returns.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    samples = [res.trades.dropna(subset=["exit_date"])["net_ret"].to_numpy(float) for res in results.values()]
    if any(len(sample) for sample in samples):
        ax.boxplot(samples, tick_labels=list(results), showmeans=True, patch_artist=True,
                   boxprops={"facecolor": "lightblue"}, medianprops={"color": "darkred"})
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title("Closed-trade Net Return Distribution")
        ax.set_ylabel("Net return per trade")
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No closed trades", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(asset_dir / "trade_returns.png", dpi=160)
    plt.close(fig)
    created.append("trade_returns.png")

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for name, res in results.items():
        axes[0].plot(res.daily.index, res.daily["n"], label=name, color=colors[name], linewidth=1.1)
        axes[1].plot(res.daily.index, res.daily["cash"] * 100, label=name, color=colors[name], linewidth=1.1)
    axes[0].set_title("Held Positions")
    axes[0].set_ylabel("Count")
    axes[1].set_title("Cash Ratio")
    axes[1].set_ylabel("Cash (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(asset_dir / "positions_and_cash.png", dpi=160)
    plt.close(fig)
    created.append("positions_and_cash.png")
    return created


def write_report_assets(results: dict[str, BacktestResult], bm: pd.DataFrame, asset_dir: Path,
                        initial_cash: float) -> dict:
    asset_dir.mkdir(parents=True, exist_ok=True)
    actual_start = results["fixed60"].daily.index[0]
    actual_end = results["fixed60"].daily.index[-1]
    dailies = {arm: enrich_daily(res.daily, initial_cash) for arm, res in results.items()}
    dailies["BM"] = enrich_daily(bm.loc[actual_start:actual_end], initial_cash)
    monthly = period_returns(dailies, "M")
    yearly = period_returns(dailies, "Y")
    monthly.to_csv(asset_dir / "monthly_returns.csv", index_label="month")
    yearly.to_csv(asset_dir / "yearly_returns.csv", index_label="year")

    for arm, res in results.items():
        dailies[arm].to_csv(asset_dir / f"daily_{arm}.csv", index_label="date")
        res.trades.sort_values(["signal_date", "code"], kind="stable").to_csv(
            asset_dir / f"trades_{arm}.csv", index=False)
        res.selections.to_csv(asset_dir / f"selections_{arm}.csv", index=False)
        res.trades.loc[res.trades["exit_reason"] == "open"].to_csv(
            asset_dir / f"open_positions_{arm}.csv", index=False)
        trade_group_stats(res.trades, "code").to_csv(asset_dir / f"stock_stats_{arm}.csv", index=False)
        trade_group_stats(res.trades, "exit_reason").to_csv(asset_dir / f"exit_stats_{arm}.csv", index=False)
    dailies["BM"].to_csv(asset_dir / "daily_BM.csv", index_label="date")
    charts = _create_charts(dailies, results, monthly, asset_dir)
    return {"dailies": dailies, "monthly": monthly, "yearly": yearly, "charts": charts,
            "directory": asset_dir.name}


def _date(value) -> str:
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _money(value) -> str:
    return "—" if pd.isna(value) else f"{float(value):,.2f}"


def _number(value, digits: int = 4) -> str:
    return "—" if pd.isna(value) else f"{float(value):.{digits}f}"


def _pct(value, signed: bool = True) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):+.2%}" if signed else f"{float(value):.2%}"


def _integer(value) -> str:
    return "—" if pd.isna(value) else str(int(value))


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["无记录。"]
    alignments = ["---"] + ["---:"] * (len(headers) - 1)
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(alignments) + "|",
            *["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]]


def _collapsed(title: str, content: list[str]) -> list[str]:
    return ["<details>", f"<summary>{title}</summary>", "", *content, "", "</details>", ""]


def _period_table(frame: pd.DataFrame) -> list[str]:
    rows = [[str(period), *[_pct(row[name]) for name in frame.columns]]
            for period, row in frame.iterrows()]
    return _table(["期间", *frame.columns], rows)


def _open_positions_table(trades: pd.DataFrame) -> list[str]:
    open_positions = trades.loc[trades["exit_reason"] == "open"].sort_values("code")
    rows = []
    for row in open_positions.itertuples():
        rows.append([row.code, _date(row.signal_date), _date(row.entry_date), _number(row.entry_open),
                     _money(row.entry_value), _pct(row.entry_weight, False), _money(row.entry_cost),
                     _date(row.mark_date), _number(row.mark_close), _money(row.market_value),
                     _money(row.mark_pnl), _pct(row.mark_ret), row.pending_exit_reason or "—",
                     _date(row.exit_signal_date)])
    return _table(["代码", "入场信号", "入场日", "买入价", "买入金额", "入场权重", "买入成本",
                   "估值日", "最后收盘", "当前市值", "浮动盈亏", "浮动收益率", "待退出原因", "退出信号日"], rows)


def _group_table(frame: pd.DataFrame, key_name: str) -> list[str]:
    rows = []
    for _, row in frame.iterrows():
        rows.append([str(row.iloc[0]), _integer(row.trades), _pct(row.win_rate, False), _money(row.net_pnl),
                     _pct(row.avg_net_ret), _number(row.avg_holding_days, 1)])
    return _table([key_name, "交易数", "胜率", "净盈亏合计", "平均净收益", "平均持有交易日"], rows)


def _trades_table(trades: pd.DataFrame) -> list[str]:
    rows = []
    ordered = trades.sort_values(["signal_date", "code"], kind="stable")
    for row in ordered.itertuples():
        rows.append([
            row.code, _date(row.signal_date), _date(row.entry_date), _number(row.entry_open),
            _money(row.entry_value), _pct(row.entry_weight, False), _money(row.entry_cost),
            _date(row.exit_signal_date), _date(row.exit_date), _number(row.exit_open), _money(row.exit_value),
            _money(row.exit_cost), row.exit_reason, row.pending_exit_reason or "—", _integer(row.exit_delay_days),
            _integer(row.holding_days), _money(row.gross_pnl), _money(row.net_pnl),
            _pct(row.gross_ret), _pct(row.net_ret),
        ])
    return _table(["代码", "入场信号", "入场日", "买入价", "买入金额", "权重", "买入成本",
                   "退出信号", "退出日", "卖出价", "卖出金额", "卖出成本", "退出原因", "待退出",
                   "延迟交易日", "持有交易日", "毛盈亏", "净盈亏", "毛收益率", "净收益率"], rows)


def _selections_table(selections: pd.DataFrame) -> list[str]:
    rows = []
    for row in selections.itertuples():
        rows.append([_date(row.signal_date), row.code, _integer(row.rank), _pct(row.momentum), row.status,
                     _date(row.entry_date), _number(row.entry_open), _money(row.entry_value),
                     _money(row.entry_cost), row.note or "—"])
    return _table(["信号日", "代码", "排名", "120日动量", "状态", "成交日", "买入价", "买入金额",
                   "买入成本", "未成交说明"], rows)


def _daily_table(daily: pd.DataFrame) -> list[str]:
    rows = []
    for date, row in daily.iterrows():
        rows.append([_date(date), _number(row.nav, 6), _money(row.equity), _money(row.daily_pnl),
                     _pct(row.ret_net), _pct(row.ret_gross), _pct(row.cum_return), _pct(row.drawdown),
                     _integer(row.n), _money(row.cash_value), _pct(row.cash, False),
                     _money(row.turnover_value), _money(row.cost_value)])
    return _table(["日期", "净值", "权益", "日盈亏", "日净收益", "日毛收益", "累计收益", "回撤",
                   "持仓数", "现金", "现金比例", "成交额", "成本额"], rows)


def build_detail_sections(results: dict[str, BacktestResult], assets: dict,
                          initial_cash: float) -> str:
    directory = assets["directory"]
    lines = ["", "## 完整交易与收益明细", "",
             f"- 金额口径：初始模拟资金 **{initial_cash:,.2f}**；当前为权重撮合，未模拟 100 股整手、最低佣金或部分成交。",
             "- `entry_cost/exit_cost` 包含佣金与滑点，卖出另含印花税；open 的浮动盈亏未扣未来卖出成本。",
             "- `exit_delay_days=0` 表示退出信号次日开盘成交；大于 0 表示因跌停、停牌或缺价继续延迟。",
             "- CSV 与 Markdown 使用同一内存日志；长表默认折叠，展开即可查看全部行。", "",
             "### 图表", "",
             f"![组合净值]({directory}/equity_curve.png)", "",
             f"![组合回撤]({directory}/drawdown_curve.png)", "",
             f"![月度收益]({directory}/monthly_returns.png)", "",
             f"![逐笔收益分布]({directory}/trade_returns.png)", "",
             f"![持仓与现金]({directory}/positions_and_cash.png)", "",
             "### 月度净收益", "", *_period_table(assets["monthly"]), "",
             "### 年度净收益", "", *_period_table(assets["yearly"]), "",
             "### 明细文件", "",
             "每个退出臂均输出 `daily_*.csv`、`trades_*.csv`、`selections_*.csv`、`open_positions_*.csv`、"
             "`stock_stats_*.csv` 和 `exit_stats_*.csv`；另有 `daily_BM.csv`、`monthly_returns.csv`、`yearly_returns.csv`。", ""]

    for arm in EXIT_ARMS:
        res = results[arm]
        daily = assets["dailies"][arm]
        open_count = int(res.trades["exit_reason"].eq("open").sum())
        lines += [f"## {arm} 完整报表", "",
                  f"- 期末权益：**{daily['equity'].iloc[-1]:,.2f}**；净利润：**{daily['equity'].iloc[-1] - initial_cash:+,.2f}**；"
                  f"累计成本：**{res.daily['cost_value'].sum():,.2f}**；期末未平仓：**{open_count}** 只。",
                  f"- 文件：[每日]({directory}/daily_{arm}.csv) · [交易]({directory}/trades_{arm}.csv) · "
                  f"[进入信号]({directory}/selections_{arm}.csv) · [期末持仓]({directory}/open_positions_{arm}.csv) · "
                  f"[个股统计]({directory}/stock_stats_{arm}.csv) · [退出统计]({directory}/exit_stats_{arm}.csv)", "",
                  "### 期末持仓", "", *_open_positions_table(res.trades), "",
                  "### 按退出原因统计", "", *_group_table(trade_group_stats(res.trades, "exit_reason"), "退出原因"), ""]
        lines += _collapsed(f"个股收益统计（{len(trade_group_stats(res.trades, 'code'))} 只）",
                            _group_table(trade_group_stats(res.trades, "code"), "股票代码"))
        lines += _collapsed(f"全部模拟交易（{len(res.trades)} 条，含未平仓）", _trades_table(res.trades))
        lines += _collapsed(f"全部进入信号及成交状态（{len(res.selections)} 条）", _selections_table(res.selections))
        lines += _collapsed(f"每日组合与收益（{len(daily)} 个交易日）", _daily_table(daily))

    lines += ["## BM 每日参照", "", *_collapsed("全 A 等权 BM 每日记录", _daily_table(assets["dailies"]["BM"]))]
    return "\n".join(lines) + "\n"


__all__ = ["enrich_daily", "period_returns", "trade_group_stats", "write_report_assets", "build_detail_sections"]
