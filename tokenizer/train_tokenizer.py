"""
Entrenador del tokenizador nativo en español para Tauro (`tokenizer/train_tokenizer.py`).

Lógica y propósito:
Usa la librería `tokenizers` (motor en Rust) para entrenar un tokenizador ByteLevel BPE
exclusivamente sobre la muestra balanceada de español de Tauro (OpenSubtitles + FineWeb-2 +
conversaciones filtradas). Mantiene el vocabulario compacto (16,384 tokens) y registra los
tokens especiales de chat, visión y razonamiento (`<think>`, `</think>`, `<|image|>`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def train_spanish_tokenizer(
    input_txt: Path,
    config_path: Path,
    output_dir: Path,
) -> Path:
    """Entrena y guarda `tokenizer.json` junto con sus metadatos."""
    import yaml
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

    if not input_txt.exists():
        raise FileNotFoundError(f"No existe el archivo de muestra para el tokenizador: {input_txt}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vocab_size = int(cfg.get("vocab_size", 16384))
    min_frequency = int(cfg.get("min_frequency", 2))
    special_tokens = list(cfg["special_tokens"])

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    # Normalización NFC conserva tildes, 'ñ' y emojis sin deformarlos.
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(files=[str(input_txt)], trainer=trainer)

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {tok: tokenizer.token_to_id(tok) for tok in special_tokens},
    }
    with (output_dir / "tokenizer_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Tauro Tokenizer] Guardado en {tokenizer_path} (vocab={meta['vocab_size']})")
    return tokenizer_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el tokenizador nativo en español de Tauro.")
    parser.add_argument("--input", type=Path, default=Path("artifacts/data/tokenizer_sample.txt"))
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer_es.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizer"))
    args = parser.parse_args()

    train_spanish_tokenizer(
        input_txt=args.input,
        config_path=args.config,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
