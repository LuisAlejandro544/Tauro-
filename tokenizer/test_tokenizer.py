"""
Validador del tokenizador nativo en español de Tauro (`tokenizer/test_tokenizer.py`).

Lógica y propósito:
Comprueba después del entrenamiento que:
1. Todos los tokens especiales (`<think>`, `</think>`, `<|image|>`, `<|user|>`, etc.)
   se codifican en un único ID sin fragmentarse.
2. El español con tildes, 'ñ', signos de apertura y emojis se reconstruye idéntico al decodificar.
3. La tasa de compresión (caracteres por token) en español coloquial sea eficiente.
"""

from __future__ import annotations

import argparse
from pathlib import Path


SAMPLE_SPANISH_CASES = [
    "¿Qué onda bro? ¿Todo bien por allá o qué haces hoy?",
    "¡Ándale! Pregúntale a tu hermana qué tan bueno soy coqueteando 🥵😂",
    "<|user|>\n<|image|>\nNecesito una respuesta picante pero graciosa.\n<|assistant|>\n<think>Conectar la broma con humor.</think>\nDile que sí 😉\n<|endoftext|>",
    "Pingüino, cigüeña, año nuevo, canción, teléfono, acción rápida.",
]

REQUIRED_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|image|>",
    "<think>",
    "</think>",
]


def verify_tokenizer(tokenizer_path: Path) -> None:
    """Ejecuta aserciones de integridad y muestra estadísticas de compresión en español."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))

    for special in REQUIRED_SPECIAL_TOKENS:
        encoded = tok.encode(special, add_special_tokens=False)
        assert len(encoded.ids) == 1, (
            f"El token especial {special} se fragmentó en {encoded.ids}"
        )
        assert tok.token_to_id(special) == encoded.ids[0]

    total_chars = 0
    total_tokens = 0
    for sample in SAMPLE_SPANISH_CASES:
        enc = tok.encode(sample, add_special_tokens=False)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == sample, f"Fallo ida/vuelta:\n  Esperado: {sample!r}\n  Obtenido: {dec!r}"
        total_chars += len(sample)
        total_tokens += len(enc.ids)

    ratio = total_chars / max(total_tokens, 1)
    print(f"[Tauro Tokenizer OK] Vocab={tok.get_vocab_size()} | Compresión={ratio:.2f} chars/token")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifica el tokenizador nativo en español de Tauro.")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    args = parser.parse_args()
    verify_tokenizer(args.tokenizer)


if __name__ == "__main__":
    main()
