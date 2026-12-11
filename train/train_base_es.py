"""
Entrenamiento Fase 1 de Tauro-250M-MoE en español (`train/train_base_es.py`).

Lógica y propósito:
Ejecuta el preentrenamiento del modelo Tauro-250M-MoE sobre los shards binarios
(`train_*.bin` y `val_*.bin`) en Kaggle (GPU T4 / P100) o CPU de prueba:
- Precisión mixta `fp16` con `GradScaler` para GPUs T4/P100.
- Acumulación de gradientes para lograr batch efectivo grande sin quedar sin VRAM.
- Scheduler coseno con warmup lineal.
- Guardado automático de checkpoints y reanudación con `--resume auto`.
- Modo `--dry-run` con datos sintéticos aleatorios para validar el loop en segundos.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.config import TauroConfig, estimate_parameter_counts
from model.tauro import TauroModel
from train.checkpoint_utils import find_latest_checkpoint, load_checkpoint, save_checkpoint
from train.dataset import ShardDataset


def get_cosine_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Calcula el learning rate con warmup lineal seguido de decaimiento coseno."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


@torch.no_grad()
def evaluate_validation(
    model: TauroModel,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 20,
) -> float:
    """Calcula la pérdida promedio (Cross-Entropy) sobre un subconjunto de validación."""
    model.eval()
    losses: list[float] = []
    for batch_idx, (x, y) in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x, targets=y)
        losses.append(float(out["ce_loss"].item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(
    model_cfg_path: Path,
    train_cfg_path: Path,
    shards_dir: Path,
    output_dir: Path,
    resume: str = "auto",
    dry_run: bool = False,
) -> None:
    import yaml

    with train_cfg_path.open("r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)

    seed_everything(int(tcfg.get("seed", 42)))
    mcfg = TauroConfig.from_yaml(model_cfg_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and str(tcfg.get("precision", "fp16")) == "fp16"

    if dry_run:
        # En prueba rápida reducimos capas solo si no hay GPU para terminar en segundos.
        mcfg.max_seq_len = min(mcfg.max_seq_len, 128)
        seq_len = 64
        micro_bs = 2
        grad_accum = 2
        max_steps = 4
        eval_interval = 2
        save_interval = 2
        log_interval = 1
    else:
        seq_len = int(tcfg["seq_len"])
        micro_bs = int(tcfg["micro_batch_size"])
        grad_accum = int(tcfg["grad_accum_steps"])
        max_steps = int(tcfg["max_steps"])
        eval_interval = int(tcfg["eval_interval"])
        save_interval = int(tcfg["save_interval"])
        log_interval = int(tcfg["log_interval"])

    counts = estimate_parameter_counts(mcfg)
    print(
        f"[Tauro Train] Modelo={mcfg.model_name} | Total={counts['total_params']/1e6:.2f}M | "
        f"Activos/token={counts['active_params']/1e6:.2f}M | Device={device}"
    )

    model = TauroModel(mcfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(tcfg.get("weight_decay", 0.1)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = output_dir / "checkpoints"
    start_step = 0
    best_val_loss = float("inf")

    if resume == "auto":
        latest = find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            start_step, best_val_loss = load_checkpoint(
                latest, model, optimizer=optimizer, scaler=scaler, map_location=device
            )
            print(f"[Tauro Train] Reanudado desde {latest} (step={start_step})")
    elif resume and resume != "none":
        start_step, best_val_loss = load_checkpoint(
            Path(resume), model, optimizer=optimizer, scaler=scaler, map_location=device
        )
        print(f"[Tauro Train] Reanudado desde {resume} (step={start_step})")

    if dry_run:
        train_loader = None
        val_loader = None
    else:
        train_ds = ShardDataset(shards_dir, split="train", seq_len=seq_len)
        train_loader = DataLoader(
            train_ds,
            batch_size=micro_bs,
            shuffle=True,
            drop_last=True,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
        val_shards = list(shards_dir.glob("val_*.bin"))
        val_loader = (
            DataLoader(
                ShardDataset(shards_dir, split="val", seq_len=seq_len),
                batch_size=micro_bs,
                shuffle=False,
                drop_last=False,
                num_workers=1,
            )
            if val_shards
            else None
        )

    def infinite_batches():
        if dry_run:
            while True:
                x = torch.randint(0, mcfg.vocab_size, (micro_bs, seq_len), dtype=torch.long)
                y = torch.randint(0, mcfg.vocab_size, (micro_bs, seq_len), dtype=torch.long)
                yield x, y
        else:
            assert train_loader is not None
            while True:
                for batch in train_loader:
                    yield batch

    batch_iter = infinite_batches()
    model.train()
    t0 = time.time()

    for step in range(start_step + 1, max_steps + 1):
        lr = get_cosine_lr(
            step=step - 1,
            max_steps=max_steps,
            warmup_steps=int(tcfg["warmup_steps"]),
            max_lr=float(tcfg["learning_rate"]),
            min_lr=float(tcfg["min_lr"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_ce = 0.0
        accum_aux = 0.0

        for _ in range(grad_accum):
            x, y = next(batch_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x, targets=y)
                loss = out["loss"] / float(grad_accum)
            scaler.scale(loss).backward()
            accum_ce += float(out["ce_loss"].item()) / float(grad_accum)
            accum_aux += float(out["aux_loss"].item()) / float(grad_accum)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
        scaler.step(optimizer)
        scaler.update()

        if step % log_interval == 0 or step == 1:
            elapsed = time.time() - t0
            print(
                f"step {step:05d}/{max_steps} | ce_loss={accum_ce:.4f} | "
                f"aux_loss={accum_aux:.4f} | lr={lr:.2e} | {elapsed:.1f}s"
            )
            t0 = time.time()

        is_best = False
        if val_loader is not None and (step % eval_interval == 0 or step == max_steps):
            val_loss = evaluate_validation(
                model,
                val_loader,
                device=device,
                use_amp=use_amp,
                max_batches=int(tcfg.get("eval_batches", 20)),
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                is_best = True
            print(
                f"[Eval] step {step:05d} | val_loss={val_loss:.4f} | "
                f"ppl={math.exp(min(val_loss, 20.0)):.2f} | best={best_val_loss:.4f}"
            )

        if step % save_interval == 0 or step == max_steps or is_best:
            saved = save_checkpoint(
                checkpoint_dir=ckpt_dir,
                step=step,
                model=model,
                optimizer=optimizer,
                scaler=scaler if use_amp else None,
                best_val_loss=best_val_loss,
                model_cfg_dict=asdict(mcfg),
                keep_last=int(tcfg.get("keep_last_checkpoints", 3)),
                is_best=is_best,
            )
            print(f"[Checkpoint] Guardado en {saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena Tauro-250M-MoE (Fase 1 en español).")
    parser.add_argument("--model-config", type=Path, default=Path("configs/tauro_250m_moe.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_stage1_es.yaml"))
    parser.add_argument("--shards-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tauro_250m_stage1"))
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_training(
        model_cfg_path=args.model_config,
        train_cfg_path=args.train_config,
        shards_dir=args.shards_dir,
        output_dir=args.output_dir,
        resume=args.resume,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
