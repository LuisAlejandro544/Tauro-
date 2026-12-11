"""
Lector de shards binarios en memoria mapeada para Tauro (`train/dataset.py`).

Lógica y propósito:
Carga archivos `.bin` (`uint16`) usando `np.memmap` en lugar de leer todo el dataset en RAM.
Esto permite entrenar en Kaggle con gigabytes de tokens consumiendo muy poca memoria del sistema
y extrae ventanas `(x, y)` de longitud `seq_len` para predicción del siguiente token.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardDataset(Dataset):
    """Dataset PyTorch sobre uno o más shards `.bin` (`uint16`)."""

    def __init__(self, shards_dir: Path, split: str, seq_len: int) -> None:
        self.seq_len = seq_len
        self.shard_paths = sorted(shards_dir.glob(f"{split}_*.bin"))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No se encontraron shards '{split}_*.bin' en {shards_dir}."
            )

        self.arrays: list[np.memmap] = []
        self.cumulative_samples: list[int] = []
        total_samples = 0

        for path in self.shard_paths:
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            usable_tokens = len(arr) - 1
            num_samples = max(0, usable_tokens // seq_len)
            if num_samples == 0:
                continue
            self.arrays.append(arr)
            total_samples += num_samples
            self.cumulative_samples.append(total_samples)

        if total_samples == 0:
            raise ValueError(
                f"Los shards '{split}_*.bin' son más cortos que seq_len={seq_len}."
            )
        self.total_samples = total_samples

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.total_samples
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(idx)

        # Ubicar en qué shard cae el índice.
        shard_idx = 0
        prev_cum = 0
        for s_i, cum in enumerate(self.cumulative_samples):
            if idx < cum:
                shard_idx = s_i
                break
            prev_cum = cum

        local_sample = idx - prev_cum
        start = local_sample * self.seq_len
        chunk = self.arrays[shard_idx][start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
