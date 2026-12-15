"""
从已有 v8 回测生成逐持仓短动量依据、快速卖出时间线和买入后价格路径。
Usage: uv run python scripts/cn_analyze_uptrend_v8.py [--report-dir reports/cn_backtest_uptrend_v8]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.cn_backtest_uptrend import _read_frame  # noqa: E402
from strategies.cn_a_uptrend_v3.data import industry_series, load_industry  # noqa: E402
from strategies.cn_a_uptrend_v8.position_analysis import write_position_analysis  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v8")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or args.report_dir.parent / f"{args.report_dir.name}_position_analysis.md"
    close = _read_frame(args.cache, "close")
    amount = _read_frame(args.cache, "amount")
    mask = _read_frame(args.cache, "universe")
    industry = industry_series(load_industry(args.cache))
    analysis = write_position_analysis(args.report_dir, close, amount, mask, industry, output)
    print(f"wrote {output}")
    print(f"positions={len(analysis.positions)}, reductions={len(analysis.reductions)}, "
          f"details={output.with_suffix('')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
