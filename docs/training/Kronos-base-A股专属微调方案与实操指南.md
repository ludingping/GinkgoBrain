# Kronos-base (102.3M) A 股专属微调方案与跨机训练实操指南

本文档定义 **GinkgoBrain** 对开源金融 K 线基座模型 `NeoQuasar/Kronos-base`（102.3M 参数）进行 **沪深 A 股日频专属微调（Domain Fine-Tuning）** 的完整技术方案、防未来函数协议，以及“**本机导出数据 → 另一台 GPU 机器训练 → 挂载回 `192.168.1.69:7070` → 90 日盲测验收上线**”的全套可复制命令。

---

## 一、 为什么要做 A 股专属微调？架构怎么选？

### 1.1 领域差异痛点
原版 `Kronos-base` 是在全球 45 个交易所（美股、加密货币 7×24h、外汇、期货、A 股混合）超 120 亿根 K 线上预训练的通用底座。A 股日线具有鲜明的微观结构特征：
- **涨跌停截断分布**：主板 `±10%`、创业板/科创板 `±20%` 的价格截断与涨停溢价/封板量缩效应；
- **T+1 隔夜跳空与成交额量级**：A 股日内不可回转交易，次日开盘跳空（Overnight Gap）与换手放量动力学显著不同于美股与 Crypto；
- **时间戳锚点固定**：GinkgoBrain 线上 `/predict` 服务统一将 A 股日线时间戳编码为 `15:00:00`（`hour=15, minute=0`）。

### 1.2 核心微调策略：冻结 Tokenizer，仅微调 Predictor
Kronos 由两级模型串联组成：
1. **`Kronos-Tokenizer-base`（BSQ 层次量化分词器）**：将 6 维连续特征 `[open, high, low, close, volume, amount]` 离散化为粗粒度 `s1_ids` 与细粒度 `s2_ids` 两层 Token。
2. **`Kronos-base`（102.3M 自回归 Transformer 预测器）**：输入历史 K 线双层 Token + 5 维日历特征 `[minute, hour, weekday, day, month]`，自回归预测未来 Token。

**工程决策**：**全程冻结 `Kronos-Tokenizer-base`，仅微调 `Kronos-base` 预测器**。
- **原因**：原版分词器的蜡烛图几何词表已充分收敛；若在小规模单市场数据上改动分词器，会导致 Token 语义漂移、破坏预训练 Transformer 的先验知识（灾难性遗忘）。冻结分词器不仅更稳，还能省下一半显存与训练时间。

---

## 二、 严格无未来（Zero-Lookahead）三段式隔离协议

为确保微调后的模型能在我们现有的 90 交易日回测框架中做**绝对干净的样本外盲测**，数据在导出阶段按时间轴硬切分为三段：

```text
|<-------- 训练集 Train -------->|<---- 验证集 Val ---->|<--- 独立盲测回测期 Blind Test --->|
2018-01-01             2025-12-31 2026-01-01  2026-07-31 2026-08-01               2026-12-18+
  - 股票流动性筛选仅看此区间       - 带前240根历史预热前缀  - 完全不写入任何 .pkl 文件！
  - 所有窗口 lookback+target       - 仅对落入此区间的 5 日   - 留给 simulate_kronos_lgbm_90d.py
    100% <= 2025-12-31               预测目标计算 val_loss     做真金白银 T+1 扣费净值 A/B 验收
```

### 相比官方 `shiyu-coder/Kronos/finetune` 示例的 4 项关键修正
1. **免装微软 Qlib，直连本地 PostgreSQL**：`scripts/export_kronos_ashare_dataset.py` 直接读取 `public.cnstock_kline_day` 前复权日线，复用线上 `prepare_clean_kline_frame` 清洗逻辑并剔除停牌日（`suspension != 0`）。
2. **修复滑动窗口未来归一化泄露（官方仓库 Issue #227 / #228）**：
   - 官方示例在截取 `240 + 5 = 245` 根窗口时，若在整段 `245` 根上算均值和标准差，会把未来 `5` 根的高低点泄露进归一化分母，且与实盘推理口径不一致。
   - 本方案 `scripts/finetune_kronos_ashare.py` 中的 `normalize_window_causal()` **严格仅使用前 `lookback=240` 根历史 K 线（`float64` 精度防成交额溢出）计算 `mean/std`**，再去缩放后 `5` 根目标并截断至 `[-5, 5]`，与线上 `KronosPredictor.predict()` 100% 对齐。
3. **验证集上下文预热前缀机制（`_is_target_eligible`）**：
   - `2026-01-01 ~ 2026-07-31` 仅约 140 个交易日（小于 `240 + 5 = 245`）。导出脚本自动为每只验证股拼接 `2025` 年末最后 `240` 根 K 线作为**只读历史背景**（标记 `_is_target_eligible=0`），确保 2026 年 1 月初的第一笔验证预测就拥有完整的 240 日上下文，同时所有计分目标 100% 落在 2026-01~07。
4. **`Epoch 0` 零样本基线门控（Zero-Shot Gate）**：
   - 训练开始前先在验证集上测出原版 `NeoQuasar/Kronos-base` 的 `val_horizon_ce`（末尾 `H=5` 日预测交叉熵）作为守门红线；**只有当微调轮次的 `val_horizon_ce` 严格优于零样本基线时，才会保存 `best_model/`**。

---

## 三、 跨机训练四步实操手册

### Step 1：在本机（GinkgoBrain）导出 A 股微调数据包

在本机项目根目录执行导出脚本（默认选取训练期成交额前 **600 只** 非 ST 活跃沪深个股 + 自动并入你 `positions` 表中的持仓个股，耗时约 15~30 秒）：

```bash
cd /home/davidlyu/projects/GinkgoBrain

.venv/bin/python scripts/export_kronos_ashare_dataset.py \
  --top-n 600 \
  --train-start 2018-01-01 \
  --train-end 2025-12-31 \
  --val-end 2026-07-31 \
  --lookback 240 \
  --pred-len 5 \
  --out-dir data/kronos_ashare_ft
```

导出完成后，`data/kronos_ashare_ft/` 下会生成 3 个文件：
- `train_data.pkl`（训练集）
- `val_data.pkl`（带 240 日上下文前缀的验证集）
- `dataset_manifest.json`（样本统计与 SHA256 校验清单）

将**数据包**与**独立微调脚本**一并打包传到你的 GPU 训练机：

```bash
tar -czvf kronos_ashare_ft_bundle.tar.gz \
  data/kronos_ashare_ft \
  scripts/finetune_kronos_ashare.py

# 示例：scp 传至训练机
# scp kronos_ashare_ft_bundle.tar.gz user@<训练机IP>:~/
```

---

### Step 2：在另一台 GPU 训练机上执行微调

#### 2.1 环境准备
如果训练机就是 `192.168.1.69`（已部署 Kronos 服务），直接激活其现有的 Python 虚拟环境即可；如果是全新的 GPU 机器，仅需克隆官方仓库并安装基础依赖：

```bash
# 若新机器尚未克隆官方 Kronos 仓库：
git clone https://github.com/shiyu-coder/Kronos.git ~/Kronos
pip install torch numpy pandas huggingface_hub safetensors

# 解压本机传过来的数据包与脚本
tar -xzvf ~/kronos_ashare_ft_bundle.tar.gz -C ~/
```

> **离线/内网提示**：若训练机访问 Hugging Face 较慢，可提前设置环境变量 `export HF_ENDPOINT=https://hf-mirror.com`，或把已下载好的 `Kronos-Tokenizer-base` 和 `Kronos-base` 本地文件夹路径传给 `--pretrained-tokenizer` 和 `--pretrained-predictor`。

#### 2.2 启动微调命令（按训练机显存选择）

- **场景 A：单张 16GB ~ 24GB 显卡（如 RTX 4090 / 3090 / 4080 / A10，推荐）**
  ```bash
  python ~/scripts/finetune_kronos_ashare.py \
    --kronos-repo ~/Kronos \
    --data-dir ~/data/kronos_ashare_ft \
    --save-dir ~/checkpoints/kronos_base_cn \
    --epochs 6 \
    --batch-size 32 \
    --grad-accum-steps 2 \
    --lr 3e-5 \
    --horizon-loss-weight 0.35
  ```

- **场景 B：单张 8GB ~ 12GB 显卡（如 RTX 3060 12G / 4070）**
  调小 `batch-size` 并调大 `grad-accum-steps`，保持等效总批大小 `64` 不变：
  ```bash
  python ~/scripts/finetune_kronos_ashare.py \
    --kronos-repo ~/Kronos \
    --data-dir ~/data/kronos_ashare_ft \
    --save-dir ~/checkpoints/kronos_base_cn \
    --epochs 6 \
    --batch-size 12 \
    --grad-accum-steps 5 \
    --lr 3e-5
  ```

- **场景 C：多卡并行加速（例如 2 张或 4 张 GPU，使用 `torchrun`）**
  ```bash
  torchrun --standalone --nproc_per_node=2 ~/scripts/finetune_kronos_ashare.py \
    --kronos-repo ~/Kronos \
    --data-dir ~/data/kronos_ashare_ft \
    --save-dir ~/checkpoints/kronos_base_cn \
    --epochs 6 \
    --batch-size 32 \
    --grad-accum-steps 1 \
    --lr 3e-5
  ```

#### 2.3 训练日志判读与产出物
- 脚本启动后会先打印 **`[Epoch 0 · 零样本基线]`** 的 `val_horizon_ce`（例如 `5.12xx`）。
- 随后每轮结束对比验证集 `val_horizon_ce`：出现 `★ 已保存新最优权重 (best_model/)` 即代表模型在 2026 上半年 A 股验证集上的 5 日前瞻预测交叉熵已优于原版零样本模型。
- 最终产物位于 `~/checkpoints/kronos_base_cn/best_model/`（包含 `config.json` 与 `model.safetensors`，约 400MB）及 `training_history.json`。

---

### Step 3：将微调权重挂载至 `192.168.1.69:7070` 推理服务

1. 将训练产出的 `best_model/` 目录放到 `192.168.1.69` 上（例如 `/opt/models/kronos_base_cn`）。
2. 编辑 `192.168.1.69` 上 Kronos WebUI 服务的 `webui/app.py`，在模型配置字典（`AVAILABLE_MODELS`）中**新增**一项（保留原版 `kronos-base` 以便随时做 A/B 对照）：
   ```python
   "kronos-base-cn": {
       "name": "Kronos-base (A股微调)",
       "model_id": "/opt/models/kronos_base_cn",
       "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
       "context_length": 512,
       "params": "102.3M",
       "description": "A-share daily forward-adjusted fine-tuned Kronos-base",
   },
   ```
3. 重启 `192.168.1.69:7070` 服务，并用 `curl http://192.168.1.69:7070/api/available-models` 确认返回列表中已包含 `"kronos-base-cn"`。

---

### Step 4：回到本机进行 90 日盲测验收与 `/predict` 终端切换

GinkgoBrain 的模拟程序与 `/predict` 前端**已预置动态模型识别**，无需修改任何代码：

1. **在完全未参与训练和验证的 `2026-08 ~ 2026-12`（90 个交易日）上跑跨牛熊盲测**：
   ```bash
   cd /home/davidlyu/projects/GinkgoBrain

   .venv/bin/python scripts/simulate_kronos_lgbm_90d.py \
     --symbols 300760 300866 002594 600765 \
     --test-days 90 \
     --model-key kronos-base-cn
   ```
   脚本会自动生成 `reports/kronos_lgbm_90d_summary_4stocks_kronos-base-cn.md`，可与原版基线报告 `reports/kronos_lgbm_90d_summary_4stocks_kronos-base.md` 逐项比对。

2. **上线验收三项硬指标（对比原版 `kronos-base` 基线）**：
   - **预测层方向精度**：4 股样本外平均方向胜率 `> 54.0%` 或平均 `Rank IC > +0.03`；
   - **策略层等权净收益**：`单用 Kronos 低换手② EMA2非对称(净)` 4 股平均净收益优于原版 `+5.18%`（或风险收益比夏普 `> 0.52`）；
   - **风控底线**：4 股平均最大回撤不超过 `-10%`（原版为 `-8.23%`，一直持有为 `-21.61%`）。

3. **在 `/predict` Web 终端直接使用**：
   - 打开浏览器 `/predict` 页面，顶部 **「Kronos 基座模型」** 下拉框会自动检测并出现 `kronos-base-cn (Kronos-base (A股微调))` 选项，点击即可实时切换推理！

---

## 四、 常见问题与调参锦囊（FAQ）

1. **如果第 1~2 轮训练 Loss 下降很快，但 `val_horizon_ce` 反而比 Epoch 0 升高（过拟合）怎么办？**
   - 说明学习率偏大或单股重复采样过多：将 `--lr` 从 `3e-5` 降至 `1.5e-5`，`--weight-decay` 提高至 `0.03`，并将导出股票池 `--top-n` 从 `600` 扩大到 `1200`（增加跨股票多样性）。
2. **微调后特征缓存会和原版冲突吗？**
   - **不会**。GinkgoBrain 的本地特征缓存路径按 `model_key` 独立哈希隔离（`cnstock_002594_1d_kronos-base-cn_lb240_h5_xxxx.json`），原版与微调版缓存互不覆盖，可随时秒级切换对比。
3. **后续如果重新训练了第二版 `kronos-base-cn` 覆盖了权重目录，需要注意什么？**
   - 若覆盖了同名 `model_key` 的底层权重，首次跑回测或页面预测时请加 `--force-reextract`（或勾选页面上的“强制重调 Kronos 提取特征”），刷新该模型对应的历史特征缓存。
