"""Standalone Zero-Lookahead A-Share Fine-Tuning Script for Kronos-base (102.3M).

Designed to run on a dedicated GPU training machine (single GPU via ``python`` or multi-GPU DDP
via ``torchrun``) using ``train_data.pkl`` and ``val_data.pkl`` exported by
``scripts/export_kronos_ashare_dataset.py``.

Key Safeguards Over Official Demo Fine-Tuning Code:
1. Strict Lookback-Only Normalization (Fixes shiyu-coder/Kronos Issue #227 / #228):
   - Computes window ``mean`` and ``std`` (in float64) EXCLUSIVELY on the historical ``lookback``
     prefix ``x[:lookback]`` (240 bars) before normalizing the ``pred_len`` (5 bars) targets and
     clipping to ``[-clip, +clip]``. Matches ``KronosPredictor.predict()`` inference distribution 1:1.
2. Frozen Pretrained Tokenizer + Mixed Precision (bf16 / fp16) + Gradient Accumulation:
   - Keeps ``NeoQuasar/Kronos-Tokenizer-base`` frozen so its 12B-bar candlestick codebook remains
     intact (preventing catastrophic forgetting and cutting VRAM in half).
3. Epoch-0 Zero-Shot Baseline Gate:
   - Evaluates untouched ``NeoQuasar/Kronos-base`` on the 2026 validation split BEFORE step 1 of
     gradient descent, and ONLY saves ``best_model/`` when validation forecast horizon loss
     strictly improves upon the zero-shot baseline.
4. Direct HuggingFace ``save_pretrained`` Output:
   - Produces ``<save_dir>/best_model/`` (``config.json`` + ``model.safetensors``), ready to mount
     directly into the Kronos Web API server (``webui/app.py``) as ``kronos-base-cn``.

Single-GPU Usage:
    python finetune_kronos_ashare.py \
        --kronos-repo /path/to/Kronos \
        --data-dir /path/to/kronos_ashare_ft \
        --save-dir /path/to/checkpoints/kronos_base_cn

Multi-GPU DDP Usage:
    torchrun --standalone --nproc_per_node=2 finetune_kronos_ashare.py \
        --kronos-repo /path/to/Kronos \
        --data-dir /path/to/kronos_ashare_ft \
        --save-dir /path/to/checkpoints/kronos_base_cn
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLS = ["open", "high", "low", "close", "volume", "amount"]
FALLBACK_FEATURE_COLS = ["open", "high", "low", "close", "vol", "amt"]
STAMP_COLS = ["minute", "hour", "weekday", "day", "month"]


def normalize_window_causal(
    x_raw: np.ndarray,
    *,
    lookback: int,
    clip: float = 5.0,
    eps: float = 1e-5,
) -> np.ndarray:
    """Normalize a ``(lookback + pred_len, 6)`` K-line window using STRICTLY ``x_raw[:lookback]`` stats.

    Computing ``mean`` and ``std`` in ``float64`` prevents precision loss on large A-share turnover
    values (``amount ~ 1e9..1e10``), and excluding ``x_raw[lookback:]`` eliminates future leakage
    while matching ``KronosPredictor.predict()`` live inference normalization identically.
    """
    arr = np.asarray(x_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= lookback:
        raise ValueError(f"Expected 2D array with length > lookback ({lookback}), got shape {arr.shape}")

    hist = arr[:lookback]
    mean = np.mean(hist, axis=0, keepdims=True)
    std = np.std(hist, axis=0, keepdims=True)
    scaled = (arr - mean) / (std + eps)
    if clip > 0:
        scaled = np.clip(scaled, -clip, clip)
    return scaled.astype(np.float32)


def extract_6d_and_stamps(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract contiguous ``(N, 6)`` float64 OHLCVA array, ``(N, 5)`` float32 stamps, and target mask."""
    if all(c in df.columns for c in FEATURE_COLS):
        x_arr = df[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)
    elif all(c in df.columns for c in FALLBACK_FEATURE_COLS):
        x_arr = df[FALLBACK_FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)
    else:
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        raise KeyError(f"DataFrame missing required OHLCVA columns: {missing}")

    if all(c in df.columns for c in STAMP_COLS):
        s_arr = df[STAMP_COLS].to_numpy(dtype=np.float32, copy=True)
    else:
        idx = pd.to_datetime(df.index)
        s_arr = np.column_stack(
            [
                idx.minute.to_numpy(dtype=np.float32),
                idx.hour.to_numpy(dtype=np.float32),
                idx.dayofweek.to_numpy(dtype=np.float32),
                idx.day.to_numpy(dtype=np.float32),
                idx.month.to_numpy(dtype=np.float32),
            ]
        )

    if "_is_target_eligible" in df.columns:
        elig = df["_is_target_eligible"].to_numpy(dtype=np.int8, copy=True)
    else:
        elig = np.ones(len(df), dtype=np.int8)

    return x_arr, s_arr, elig


class AShareKronosWindowDataset:
    """Memory-efficient strided sliding-window dataset with strict lookback-only normalization."""

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame],
        *,
        lookback: int = 240,
        pred_len: int = 5,
        stride: int = 1,
        clip: float = 5.0,
    ) -> None:
        self.lookback = int(lookback)
        self.pred_len = int(pred_len)
        self.win_size = self.lookback + self.pred_len
        self.stride = max(1, int(stride))
        self.clip = float(clip)

        self.series_x: list[np.ndarray] = []
        self.series_stamp: list[np.ndarray] = []
        self.codes: list[str] = []
        self.index_pairs: list[tuple[int, int]] = []

        for code in sorted(data_dict.keys()):
            df = data_dict[code]
            if df is None or len(df) < self.win_size:
                continue
            x_arr, s_arr, elig = extract_6d_and_stamps(df)
            if not np.all(np.isfinite(x_arr)):
                continue

            valid_starts = [
                start_i
                for start_i in range(0, len(x_arr) - self.win_size + 1, self.stride)
                if elig[start_i + self.lookback] == 1
            ]
            if not valid_starts:
                continue

            s_idx = len(self.codes)
            self.codes.append(code)
            self.series_x.append(x_arr)
            self.series_stamp.append(s_arr)
            for st in valid_starts:
                self.index_pairs.append((s_idx, st))

    def __len__(self) -> int:
        return len(self.index_pairs)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        s_idx, start_i = self.index_pairs[idx]
        end_i = start_i + self.win_size
        raw_win = self.series_x[s_idx][start_i:end_i]
        stamp_win = self.series_stamp[s_idx][start_i:end_i]
        norm_win = normalize_window_causal(
            raw_win,
            lookback=self.lookback,
            clip=self.clip,
        )
        return norm_win, stamp_win


def _resolve_kronos_imports(kronos_repo: str | None) -> tuple[Any, Any]:
    """Locate and import ``Kronos`` and ``KronosTokenizer`` from ``shiyu-coder/Kronos``."""
    candidates: list[Path] = []
    if kronos_repo:
        candidates.append(Path(kronos_repo).expanduser().resolve())
    if os.environ.get("KRONOS_REPO"):
        candidates.append(Path(os.environ["KRONOS_REPO"]).expanduser().resolve())
    candidates.extend(
        [
            Path.cwd(),
            Path.cwd().parent,
            Path.home() / "Kronos",
            Path.home() / "projects" / "Kronos",
            Path("/opt/Kronos"),
        ]
    )

    for cand in candidates:
        if (cand / "model" / "kronos.py").is_file() or (cand / "model" / "__init__.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break

    try:
        from model import Kronos, KronosTokenizer  # type: ignore

        return Kronos, KronosTokenizer
    except ImportError:
        try:
            from model.kronos import Kronos, KronosTokenizer  # type: ignore

            return Kronos, KronosTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "未找到 shiyu-coder/Kronos 的 model 模块！请通过 --kronos-repo /path/to/Kronos 指定仓库根目录。"
            ) from exc


def _compute_dual_head_losses(
    s1_logits: Any,
    s2_logits: Any,
    s1_targets: Any,
    s2_targets: Any,
    *,
    pred_len: int,
    horizon_loss_weight: float,
) -> tuple[Any, float, float]:
    """Compute full causal AR cross-entropy AND forecast-horizon-specific cross-entropy.

    Returns ``(optim_loss_tensor, full_ce_float, horizon_ce_float)`` where:
    - ``full_ce`` averages ``0.5 * (CE_s1 + CE_s2)`` across all ``L - 1`` next-token positions.
    - ``horizon_ce`` averages ``0.5 * (CE_s1 + CE_s2)`` strictly over the final ``pred_len``
      forecast positions (the exact H=5 future K-lines predicted at inference time).
    - ``optim_loss = (1 - w) * full_ce + w * horizon_ce`` balances backbone representation stability
      with H-step forecasting accuracy.
    """
    import torch.nn.functional as F

    vocab_s1 = s1_logits.size(-1)
    vocab_s2 = s2_logits.size(-1)

    ce_s1_all = F.cross_entropy(s1_logits.reshape(-1, vocab_s1), s1_targets.reshape(-1))
    ce_s2_all = F.cross_entropy(s2_logits.reshape(-1, vocab_s2), s2_targets.reshape(-1))
    full_loss = 0.5 * (ce_s1_all + ce_s2_all)

    h = min(int(pred_len), s1_logits.size(1))
    ce_s1_h = F.cross_entropy(s1_logits[:, -h:, :].reshape(-1, vocab_s1), s1_targets[:, -h:].reshape(-1))
    ce_s2_h = F.cross_entropy(s2_logits[:, -h:, :].reshape(-1, vocab_s2), s2_targets[:, -h:].reshape(-1))
    horizon_loss = 0.5 * (ce_s1_h + ce_s2_h)

    w = float(np.clip(horizon_loss_weight, 0.0, 1.0))
    optim_loss = (1.0 - w) * full_loss + w * horizon_loss
    return optim_loss, float(full_loss.detach().item()), float(horizon_loss.detach().item())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Kronos-base (102.3M) A 股专属无未来微调训练脚本（支持单卡 python 与多卡 torchrun）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--kronos-repo", default=None, help="shiyu-coder/Kronos 官方仓库根目录路径")
    ap.add_argument("--data-dir", type=Path, required=True, help="包含 train_data.pkl 与 val_data.pkl 的目录")
    ap.add_argument("--save-dir", type=Path, required=True, help="微调权重与训练日志输出目录")
    ap.add_argument(
        "--pretrained-tokenizer",
        default="NeoQuasar/Kronos-Tokenizer-base",
        help="预训练分词器 HuggingFace ID 或本地路径（训练全程冻结）",
    )
    ap.add_argument(
        "--pretrained-predictor",
        default="NeoQuasar/Kronos-base",
        help="预训练预测器 HuggingFace ID 或本地路径",
    )
    ap.add_argument("--lookback", type=int, default=240, help="历史回看长度（需与导出数据及线上推理一致）")
    ap.add_argument("--pred-len", type=int, default=5, help="预测前瞻步长 H（需与导出数据及线上推理一致）")
    ap.add_argument("--clip", type=float, default=5.0, help="窗口 Z-Score 截断阈值")
    ap.add_argument("--train-stride", type=int, default=3, help="训练集滑动窗口采样步长（减小冗余加速收敛）")
    ap.add_argument("--val-stride", type=int, default=2, help="验证集滑动窗口步长（固定确定性评估）")
    ap.add_argument(
        "--max-train-samples-per-epoch",
        type=int,
        default=120000,
        help="每轮 Epoch 最多随机抽取多少个训练窗口（0=全量遍历）",
    )
    ap.add_argument("--epochs", type=int, default=6, help="微调总轮数")
    ap.add_argument("--batch-size", type=int, default=32, help="单卡微批次大小（显存 8~12GB 可设 16，24GB 可设 48~64）")
    ap.add_argument("--grad-accum-steps", type=int, default=2, help="梯度累积步数（等效总批大小 = batch_size * GPUs * accum）")
    ap.add_argument("--lr", type=float, default=3e-5, help="AdamW 峰值学习率（预训练大模型微调建议 2e-5 ~ 5e-5）")
    ap.add_argument("--min-lr", type=float, default=3e-6, help="Cosine 退火最低学习率")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW 权重衰减")
    ap.add_argument("--warmup-ratio", type=float, default=0.08, help="线性学习率预热步数比例")
    ap.add_argument("--max-grad-norm", type=float, default=1.0, help="梯度裁剪阈值")
    ap.add_argument(
        "--horizon-loss-weight",
        type=float,
        default=0.35,
        help="末尾 H=5 预测步专项交叉熵权重（0=纯全序列AR，0.35=兼顾全序列与未来5日预测头）",
    )
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="混合精度模式")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader 进程数")
    ap.add_argument("--patience", type=int, default=3, help="验证集 Horizon Loss 连续多少轮不下降则提前停止")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    return ap


def run_training(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, Subset
    from torch.utils.data.distributed import DistributedSampler

    Kronos, KronosTokenizer = _resolve_kronos_imports(args.kronos_repo)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        local_rank = 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    is_master = rank == 0
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    # Select mixed-precision dtype
    if device.type != "cuda" or args.amp == "fp32":
        use_amp = False
        amp_dtype = torch.float32
    elif args.amp == "bf16" or (args.amp == "auto" and torch.cuda.is_bf16_supported()):
        use_amp = True
        amp_dtype = torch.bfloat16
    else:
        use_amp = True
        amp_dtype = torch.float16

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    train_pkl = args.data_dir / "train_data.pkl"
    val_pkl = args.data_dir / "val_data.pkl"
    if not train_pkl.is_file() or not val_pkl.is_file():
        raise FileNotFoundError(f"未找到 {train_pkl} 或 {val_pkl}，请先运行 export_kronos_ashare_dataset.py")

    if is_master:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 88)
        print("🚀 Kronos-base (102.3M) A 股专属无未来微调启动")
        print(f"  设备 / 并行 : {device} (world_size={world_size}, AMP={amp_dtype})")
        print(f"  数据目录    : {args.data_dir}")
        print(f"  输出目录    : {args.save_dir}")
        print(f"  窗口与步长  : lookback={args.lookback}, pred_len={args.pred_len}, clip={args.clip}")
        print("=" * 88, flush=True)

    with train_pkl.open("rb") as f:
        train_dict = pickle.load(f)
    with val_pkl.open("rb") as f:
        val_dict = pickle.load(f)

    full_train_ds = AShareKronosWindowDataset(
        train_dict,
        lookback=args.lookback,
        pred_len=args.pred_len,
        stride=args.train_stride,
        clip=args.clip,
    )
    val_ds = AShareKronosWindowDataset(
        val_dict,
        lookback=args.lookback,
        pred_len=args.pred_len,
        stride=args.val_stride,
        clip=args.clip,
    )
    if len(full_train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"构建滑动窗口失败: train={len(full_train_ds)}, val={len(val_ds)}")

    if is_master:
        print(
            f"  [数据集就绪] 训练股={len(full_train_ds.codes)} (总候选窗口={len(full_train_ds):,}) | "
            f"验证股={len(val_ds.codes)} (确定性验证窗口={len(val_ds):,})",
            flush=True,
        )

    # Load frozen Tokenizer & trainable Predictor
    tokenizer = KronosTokenizer.from_pretrained(args.pretrained_tokenizer).to(device)
    tokenizer.eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)

    model = Kronos.from_pretrained(args.pretrained_predictor).to(device)
    raw_model = model
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    val_sampler = DistributedSampler(val_ds, shuffle=False) if is_ddp else None
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    def evaluate_validation() -> tuple[float, float]:
        model.eval()
        tot_full = 0.0
        tot_hor = 0.0
        tot_n = 0
        with torch.no_grad():
            for bx_np, bs_np in val_loader:
                bx = bx_np.to(device, dtype=torch.float32, non_blocking=True)
                bs = bs_np.to(device, dtype=torch.float32, non_blocking=True)
                s1_tok, s2_tok = tokenizer.encode(bx, half=True)
                s1_in, s2_in = s1_tok[:, :-1], s2_tok[:, :-1]
                s1_tg, s2_tg = s1_tok[:, 1:], s2_tok[:, 1:]
                st_in = bs[:, :-1, :]
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    s1_lg, s2_lg = model(
                        s1_in,
                        s2_in,
                        stamp=st_in,
                        padding_mask=None,
                        use_teacher_forcing=True,
                        s1_targets=s1_tg,
                    )
                    _, f_ce, h_ce = _compute_dual_head_losses(
                        s1_lg,
                        s2_lg,
                        s1_tg,
                        s2_tg,
                        pred_len=args.pred_len,
                        horizon_loss_weight=args.horizon_loss_weight,
                    )
                bsz = int(bx.size(0))
                tot_full += f_ce * bsz
                tot_hor += h_ce * bsz
                tot_n += bsz

        if is_ddp:
            stats_t = torch.tensor([tot_full, tot_hor, float(tot_n)], dtype=torch.float64, device=device)
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            tot_full, tot_hor, tot_n = float(stats_t[0]), float(stats_t[1]), int(stats_t[2])

        denom = max(1, tot_n)
        return tot_full / denom, tot_hor / denom

    # ── Epoch 0: Zero-Shot Pretrained Baseline Validation Gate ──
    zs_full_ce, zs_hor_ce = evaluate_validation()
    best_val_hor_ce = zs_hor_ce
    best_epoch = 0
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "note": "zero_shot_baseline",
            "val_full_ce": round(zs_full_ce, 5),
            "val_horizon_ce": round(zs_hor_ce, 5),
        }
    ]
    if is_master:
        print(
            f"  [Epoch 0 · 零样本基线 NeoQuasar/Kronos-base] val_full_ce={zs_full_ce:.4f} | "
            f"val_horizon_ce(H={args.pred_len})={zs_hor_ce:.4f}  <-- 必须击败此基线才保存微调权重",
            flush=True,
        )

    samples_per_epoch = (
        min(len(full_train_ds), args.max_train_samples_per_epoch)
        if args.max_train_samples_per_epoch > 0
        else len(full_train_ds)
    )
    steps_per_epoch = max(1, math.ceil(samples_per_epoch / max(1, args.batch_size * world_size * args.grad_accum_steps)))
    total_optim_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_optim_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    def set_step_lr(global_step: int) -> float:
        if warmup_steps > 0 and global_step < warmup_steps:
            cur_lr = args.lr * (global_step + 1) / warmup_steps
        else:
            prog = (global_step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
            prog = min(1.0, max(0.0, prog))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    global_optim_step = 0
    bad_epochs = 0
    best_dir = args.save_dir / "best_model"

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        if samples_per_epoch < len(full_train_ds):
            rng_ep = np.random.default_rng(args.seed + epoch * 1009)
            chosen = rng_ep.choice(len(full_train_ds), size=samples_per_epoch, replace=False).tolist()
            epoch_ds: Any = Subset(full_train_ds, chosen)
        else:
            epoch_ds = full_train_ds

        tr_sampler = DistributedSampler(epoch_ds, shuffle=True, seed=args.seed + epoch) if is_ddp else None
        tr_loader = DataLoader(
            epoch_ds,
            batch_size=args.batch_size,
            shuffle=(tr_sampler is None),
            sampler=tr_sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        if tr_sampler is not None:
            tr_sampler.set_epoch(epoch)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_full_ce = 0.0
        run_hor_ce = 0.0
        n_batches = 0
        cur_lr = args.lr

        for b_idx, (bx_np, bs_np) in enumerate(tr_loader, start=1):
            bx = bx_np.to(device, dtype=torch.float32, non_blocking=True)
            bs = bs_np.to(device, dtype=torch.float32, non_blocking=True)

            with torch.no_grad():
                s1_tok, s2_tok = tokenizer.encode(bx, half=True)
                s1_in, s2_in = s1_tok[:, :-1], s2_tok[:, :-1]
                s1_tg, s2_tg = s1_tok[:, 1:], s2_tok[:, 1:]
                st_in = bs[:, :-1, :]

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                s1_lg, s2_lg = model(
                    s1_in,
                    s2_in,
                    stamp=st_in,
                    padding_mask=None,
                    use_teacher_forcing=True,
                    s1_targets=s1_tg,
                )
                loss, f_ce, h_ce = _compute_dual_head_losses(
                    s1_lg,
                    s2_lg,
                    s1_tg,
                    s2_tg,
                    pred_len=args.pred_len,
                    horizon_loss_weight=args.horizon_loss_weight,
                )
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            run_full_ce += f_ce
            run_hor_ce += h_ce
            n_batches += 1

            if b_idx % args.grad_accum_steps == 0 or b_idx == len(tr_loader):
                cur_lr = set_step_lr(global_optim_step)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_optim_step += 1

            if is_master and (b_idx % max(1, len(tr_loader) // 5) == 0):
                print(
                    f"    Epoch {epoch}/{args.epochs} [{b_idx}/{len(tr_loader)}] "
                    f"lr={cur_lr:.2e} | train_full_ce={run_full_ce / n_batches:.4f} | "
                    f"train_horizon_ce={run_hor_ce / n_batches:.4f}",
                    flush=True,
                )

        val_full_ce, val_hor_ce = evaluate_validation()
        ep_sec = round(time.perf_counter() - t_ep, 1)
        improved = val_hor_ce < best_val_hor_ce - 1e-5

        if improved:
            best_val_hor_ce = val_hor_ce
            best_epoch = epoch
            bad_epochs = 0
            if is_master:
                best_dir.mkdir(parents=True, exist_ok=True)
                raw_model.save_pretrained(str(best_dir))
        else:
            bad_epochs += 1

        rec = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_full_ce": round(run_full_ce / max(1, n_batches), 5),
            "train_horizon_ce": round(run_hor_ce / max(1, n_batches), 5),
            "val_full_ce": round(val_full_ce, 5),
            "val_horizon_ce": round(val_hor_ce, 5),
            "improved_over_best": improved,
            "elapsed_sec": ep_sec,
        }
        history.append(rec)

        if is_master:
            tag = "★ 已保存新最优权重 (best_model/)" if improved else f"(未刷新最优, patience {bad_epochs}/{args.patience})"
            print(
                f"  [Epoch {epoch} 完成 · {ep_sec}s] val_full_ce={val_full_ce:.4f} | "
                f"val_horizon_ce={val_hor_ce:.4f} (零样本基线={zs_hor_ce:.4f}) {tag}",
                flush=True,
            )
            (args.save_dir / "training_history.json").write_text(
                json.dumps(
                    {
                        "zero_shot_horizon_ce": round(zs_hor_ce, 5),
                        "best_val_horizon_ce": round(best_val_hor_ce, 5),
                        "best_epoch": best_epoch,
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        "history": history,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        if bad_epochs >= args.patience:
            if is_master:
                print(f"⏹ 验证集连续 {bad_epochs} 轮未刷新最优，触发 Early Stopping。")
            break

    if is_master:
        print("\n" + "=" * 88)
        if best_epoch > 0:
            delta = best_val_hor_ce - zs_hor_ce
            print(f"✅ 微调完成！最优轮次 Epoch {best_epoch} | val_horizon_ce: {zs_hor_ce:.4f} → {best_val_hor_ce:.4f} ({delta:+.4f})")
            print(f"📦 HuggingFace 格式微调权重已保存至: {best_dir.resolve()}")
            print("\n👉 在 Kronos API 服务 (webui/app.py) 注册示例:")
            print(
                json.dumps(
                    {
                        "kronos-base-cn": {
                            "name": "Kronos-base (A股微调)",
                            "model_id": str(best_dir.resolve()),
                            "tokenizer_id": args.pretrained_tokenizer,
                            "context_length": 512,
                            "params": "102.3M",
                            "description": "Fine-tuned on A-share forward-adjusted daily K-lines",
                        }
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print("⚠ 本次微调未在验证集上击败零样本 Kronos-base 基线，建议调小 --lr (如 1.5e-5) 或扩大股票池后重试。")
        print("=" * 88)

    if is_ddp:
        dist.destroy_process_group()
    return 0


def main() -> int:
    args = build_arg_parser().parse_args()
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
