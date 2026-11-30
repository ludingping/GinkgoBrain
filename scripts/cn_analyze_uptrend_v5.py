"""
从已有 v5 回测生成逐持仓买入依据、卖出时间线和收益分析，不重跑或修改策略。
Usage: uv run python scripts/cn_analyze_uptrend_v5.py [--report-dir reports/cn_backtest_uptrend_v5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from strategies.cn_a_uptrend_v5.position_analysis import write_position_analysis  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache" / "cn")
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "reports" / "cn_backtest_uptrend_v5")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or args.report_dir.parent / f"{args.report_dir.name}_position_analysis.md"
    close = pd.read_parquet(args.cache / "close.parquet")
    analysis = write_position_analysis(args.report_dir, close, output)
    print(f"wrote {output}")
    print(f"positions={len(analysis.positions)}, reductions={len(analysis.reductions)}, "
          f"details={output.with_suffix('')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
