"""v4 沿用 v3 的平稳趋势、风险调整动量和均线特征。"""

from strategies.cn_a_uptrend_v3.features import (
    FeaturePanel,
    build_features,
    log_trend_r2,
    realized_volatility,
)

__all__ = ["FeaturePanel", "build_features", "log_trend_r2", "realized_volatility"]
