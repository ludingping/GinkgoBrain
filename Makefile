.PHONY: help install sync test train-stock train-crypto eval-stock eval-crypto plot-stock plot-crypto tb web web-install web-status web-restart web-stop web-logs clean

CONFIG    := config/default.yaml
MODEL_DIR := models/saved
LOG_DIR   := models/logs

help:
	@echo "GinkgoBrain - RL Trading Strategy Trainer"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "  install        初始化虚拟环境并安装依赖（uv sync）"
	@echo "  sync           同步依赖到 uv.lock（依赖变更后执行）"
	@echo "  test           运行 pytest 测试"
	@echo "  train-stock    训练股票策略（使用 config 中的 stock 配置）"
	@echo "  train-crypto   训练加密货币策略"
	@echo "  eval-stock     评估股票模型"
	@echo "  eval-crypto    评估加密货币模型"
	@echo "  plot-stock     绘制股票模型的回测图表"
	@echo "  plot-crypto    绘制加密货币模型的回测图表"
	@echo "  tb             启动 TensorBoard"
	@echo "  web            启动 4K A股持仓与技术指标研究看板 (默认 PORT=8050)"
	@echo "  clean          清理缓存文件"
	@echo ""
	@echo "可覆盖变量:"
	@echo "  CONFIG=...     配置文件路径（默认: $(CONFIG)）"
	@echo "  RUN=...        运行名称，传给 --run-name"
	@echo "  MODEL=...      模型路径，传给 --model（eval 时使用）"
	@echo "  EPISODES=...   评估 episode 数（默认: 5）"
	@echo ""
	@echo "示例:"
	@echo "  make train-crypto RUN=btc_sac CONFIG=config/sac.yaml"
	@echo "  make eval-crypto  MODEL=models/saved/BTCUSDT_ppo EPISODES=10"

# ── 环境 ────────────────────────────────────────────────────────────────────

install:
	uv sync --group dev
	@echo "Done. Activate with: source .venv/bin/activate"
	@echo "Or run directly:    uv run python train.py ..."

sync:
	uv sync --group dev

# ── 测试 ────────────────────────────────────────────────────────────────────

test:
	uv run pytest tests/ -v

# ── 训练 ────────────────────────────────────────────────────────────────────

train-stock:
	uv run python train.py --mode stock --config $(CONFIG) $(if $(RUN),--run-name $(RUN),)

train-crypto:
	uv run python train.py --mode crypto --config $(CONFIG) $(if $(RUN),--run-name $(RUN),)

# ── 评估 ────────────────────────────────────────────────────────────────────

EPISODES ?= 5

eval-stock:
ifndef MODEL
	$(error 请指定 MODEL，例如: make eval-stock MODEL=models/saved/AAPL__ppo)
endif
	uv run python evaluate.py --mode stock --model $(MODEL) --config $(CONFIG) --episodes $(EPISODES)

eval-crypto:
ifndef MODEL
	$(error 请指定 MODEL，例如: make eval-crypto MODEL=models/saved/BTCUSDT_ppo)
endif
	uv run python evaluate.py --mode crypto --model $(MODEL) --config $(CONFIG) --episodes $(EPISODES)

plot-stock:
ifndef MODEL
	$(error 请指定 MODEL，例如: make plot-stock MODEL=models/saved/AAPL__ppo)
endif
	uv run python plot_backtest.py --mode stock --model $(MODEL) --config $(CONFIG)

plot-crypto:
ifndef MODEL
	$(error 请指定 MODEL，例如: make plot-crypto MODEL=models/saved/BTCUSDT_ppo)
endif
	uv run python plot_backtest.py --mode crypto --model $(MODEL) --config $(CONFIG)

# ── 工具 ────────────────────────────────────────────────────────────────────

PORT ?= 8050
HOST ?= 0.0.0.0
WEB_SERVICE := ginkgobrain-web.service

tb:
	uv run tensorboard --logdir $(LOG_DIR)

web:
	uv run python -m web.server --host $(HOST) --port $(PORT)

web-install:
	mkdir -p $(HOME)/.config/systemd/user
	cp scripts/systemd/$(WEB_SERVICE) $(HOME)/.config/systemd/user/$(WEB_SERVICE)
	systemctl --user daemon-reload
	systemctl --user enable --now $(WEB_SERVICE)

web-status:
	systemctl --user status $(WEB_SERVICE) --no-pager

web-restart:
	systemctl --user restart $(WEB_SERVICE)

web-stop:
	systemctl --user stop $(WEB_SERVICE)

web-logs:
	journalctl --user -u $(WEB_SERVICE) -n 100 -f

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage
	@echo "清理完成（模型文件保留，如需删除请手动执行 rm -rf $(MODEL_DIR) $(LOG_DIR)）"
