"""
Evaluación básica de español natural y tono no robótico para Tauro (`eval/eval_spanish.py`).

Lógica y propósito:
Después de entrenar Fase 1 en Kaggle, este script carga el mejor checkpoint guardado
(`model_best.pt` o el último `checkpoint.pt`) y verifica dos cosas:
1. Perplejidad en los shards de validación (`val_*.bin`), si están disponibles.
2. Completado y respuestas de prueba en español coloquial y chat, revisando con
   `is_robotic_or_refusal()` que no aparezcan muletillas como "Como modelo de lenguaje...".
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from data.clean_antislop import is_robotic_or_refusal
from model.config import TauroConfig


DEFAULT_SPANISH_PROMPTS = [
    "—¿Qué haces todavía despierto?\n—",
    "<|user|>\nMi compa me dijo que solo sirvo para los videojuegos, dame una respuesta graciosa.\n<|assistant|>\n",
    "<|user|>\n¿Cómo le respondo a alguien que me puso 'hola perdido' después de meses?\n<|assistant|>\n",
    "Oye, la verdad no sé si salir hoy o quedarme viendo algo porque",
]


def evaluate_model(
    checkpoint_path: Path,
    tokenizer_path: Path,
    shards_dir: Path | None = None,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
) -> dict[str, object]:
    """Ejecuta generación de prueba y opcionalmente perplejidad sobre `val_*.bin`."""
    import torch
    from torch.utils.data import DataLoader
    from tokenizers import Tokenizer

    from model.tauro import TauroModel
    from train.dataset import ShardDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = payload["model_config"]
    valid_fields = {k: v for k, v in cfg_dict.items() if k in TauroConfig.__dataclass_fields__}
    mcfg = TauroConfig(**valid_fields)

    model = TauroModel(mcfg).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id("<|endoftext|>")

    val_ppl = None
    if shards_dir is not None and list(shards_dir.glob("val_*.bin")):
        val_ds = ShardDataset(shards_dir, split="val", seq_len=min(512, mcfg.max_seq_len))
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
        losses: list[float] = []
        with torch.no_grad():
            for idx, (x, y) in enumerate(val_loader):
                if idx >= 20:
                    break
                x, y = x.to(device), y.to(device)
                out = model(x, targets=y)
                losses.append(float(out["ce_loss"].item()))
        if losses:
            mean_loss = sum(losses) / len(losses)
            val_ppl = math.exp(min(mean_loss, 20.0))
            print(f"[Eval Tauro] val_loss={mean_loss:.4f} | val_ppl={val_ppl:.2f}")

    robotic_hits = 0
    generations: list[dict[str, str | bool]] = []

    print("\n=== Pruebas de generación en español ===")
    for prompt in DEFAULT_SPANISH_PROMPTS:
        enc = tok.encode(prompt, add_special_tokens=False)
        input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=40,
            top_p=0.9,
            eos_token_id=eos_id,
        )
        new_ids = out_ids[0, len(enc.ids) :].tolist()
        reply = tok.decode(new_ids, skip_special_tokens=True).strip()
        is_robotic = is_robotic_or_refusal(reply) if reply else False
        if is_robotic:
            robotic_hits += 1

        generations.append({"prompt": prompt, "reply": reply, "robotic": is_robotic})
        print(f"\n[Prompt]: {prompt!r}")
        print(f"[Tauro]:  {reply}")
        if is_robotic:
            print("  [ALERTA] Detectada frase robótica/rechazo.")

    print(
        f"\n[Resumen Eval] Prompts={len(DEFAULT_SPANISH_PROMPTS)} | "
        f"Respuestas robóticas={robotic_hits}"
    )
    return {
        "val_ppl": val_ppl,
        "robotic_hits": robotic_hits,
        "generations": generations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa Tauro Fase 1 en español.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/tauro_250m_stage1/checkpoints/best/model_best.pt"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/tokenizer/tokenizer.json"),
    )
    parser.add_argument("--shards-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        shards_dir=args.shards_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
