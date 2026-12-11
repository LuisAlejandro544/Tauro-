"""
Utilidades de guardado y reanudación de checkpoints para Kaggle (`train/checkpoint_utils.py`).

Lógica y propósito:
Las sesiones de GPU en Kaggle duran máximo ~12 horas. Este módulo guarda el estado completo
(pesos del modelo, optimizador, scaler, paso global y mejor pérdida de validación), rota
automáticamente checkpoints viejos para no llenar el disco (~20 GB) y encuentra el último
checkpoint disponible al reanudar.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Busca la carpeta `step_XXXXXX` más reciente dentro de `checkpoint_dir`."""
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(
        [p for p in checkpoint_dir.iterdir() if p.is_dir() and p.name.startswith("step_")],
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def save_checkpoint(
    checkpoint_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    best_val_loss: float,
    model_cfg_dict: dict[str, Any],
    keep_last: int = 3,
    is_best: bool = False,
) -> Path:
    """Guarda un checkpoint atómico y elimina los más antiguos si exceden `keep_last`."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    step_dir = checkpoint_dir / f"step_{step:07d}"
    tmp_dir = checkpoint_dir / f".tmp_step_{step:07d}"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg_dict,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp_dir / "checkpoint.pt")

    if step_dir.exists():
        shutil.rmtree(step_dir)
    tmp_dir.rename(step_dir)

    if is_best:
        best_dir = checkpoint_dir / "best"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        best_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": step,
                "best_val_loss": best_val_loss,
                "model_config": model_cfg_dict,
                "model_state": model.state_dict(),
            },
            best_dir / "model_best.pt",
        )

    # Rotación para no saturar el almacenamiento de Kaggle.
    step_dirs = sorted(
        [p for p in checkpoint_dir.iterdir() if p.is_dir() and p.name.startswith("step_")],
        key=lambda p: p.name,
    )
    while len(step_dirs) > max(1, keep_last):
        oldest = step_dirs.pop(0)
        shutil.rmtree(oldest)

    return step_dir


def load_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[int, float]:
    """Restaura pesos (y opcionalmente optimizador/scaler) devolviendo `(step, best_val_loss)`."""
    ckpt_file = ckpt_path / "checkpoint.pt" if ckpt_path.is_dir() else ckpt_path
    payload = torch.load(ckpt_file, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    return int(payload.get("step", 0)), float(payload.get("best_val_loss", float("inf")))
