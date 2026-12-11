"""
Constructor de shards binarios para entrenamiento rápido (`data/build_shards.py`).

Lógica y propósito:
Convierte los archivos JSONL limpios (`train_corpus.jsonl` y `val_corpus.jsonl`) en arreglos
binarios `uint16` usando el tokenizador entrenado de Tauro. Guardar los tokens ya empaquetados
evita gastar tiempo de GPU tokenizando texto sobre la marcha durante el entrenamiento en Kaggle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def iter_jsonl_texts(jsonl_path: Path) -> Iterable[str]:
    """Lee línea por línea los documentos limpios desde un archivo JSONL."""
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text") or ""
            if text:
                yield text


def encode_jsonl_to_shards(
    jsonl_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    split_name: str,
    shard_size_tokens: int = 20_000_000,
) -> list[Path]:
    """
    Tokeniza todos los textos de un split y los escribe en archivos `.bin` (`uint16`).
    Devuelve la lista de shards generados.
    """
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    if tok.get_vocab_size() >= 65535:
        raise ValueError("vocab_size >= 65535 requiere uint32 en lugar de uint16.")

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []
    buffer: list[int] = []
    shard_idx = 0
    total_tokens = 0

    def flush_shard(tokens: list[int], idx: int) -> None:
        arr = np.array(tokens, dtype=np.uint16)
        out_path = output_dir / f"{split_name}_{idx:04d}.bin"
        arr.tofile(out_path)
        generated_paths.append(out_path)

    for text in iter_jsonl_texts(jsonl_path):
        ids = tok.encode(text, add_special_tokens=False).ids
        buffer.extend(ids)
        total_tokens += len(ids)

        while len(buffer) >= shard_size_tokens:
            flush_shard(buffer[:shard_size_tokens], shard_idx)
            buffer = buffer[shard_size_tokens:]
            shard_idx += 1

    if buffer:
        flush_shard(buffer, shard_idx)

    print(
        f"[Tauro Shards] {split_name}: {total_tokens:,} tokens en {len(generated_paths)} shard(s)."
    )
    return generated_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Convierte corpus JSONL a shards binarios uint16.")
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--shard-tokens", type=int, default=20_000_000)
    args = parser.parse_args()

    for split_name, filename in (("train", "train_corpus.jsonl"), ("val", "val_corpus.jsonl")):
        src = args.data_dir / filename
        if src.exists():
            encode_jsonl_to_shards(
                jsonl_path=src,
                tokenizer_path=args.tokenizer,
                output_dir=args.output_dir,
                split_name=split_name,
                shard_size_tokens=args.shard_tokens,
            )


if __name__ == "__main__":
    main()
