"""
Descargador y mezclador en streaming para Fase 1 de Tauro (`data/download_es.py`).

Lógica y propósito:
Construye el corpus base 100% en español respetando las proporciones configuradas:
  - 45% Diálogo real y coloquial (OpenSubtitles en español, agrupado en bloques de charla).
  - 35% Español limpio general (HuggingFaceFW/fineweb-2, split spa_Latn).
  - 20% Conversaciones filtradas anti-robóticas (OpenAssistant/oasst2 + WildChat-1M en español).

Genera:
  - `train_corpus.jsonl` y `val_corpus.jsonl` (listos para tokenizar a shards).
  - `tokenizer_sample.txt` (muestra balanceada para entrenar el tokenizador nativo en español).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import urllib.request
from pathlib import Path
from typing import Iterator

from data.clean_antislop import (
    clean_text_basic,
    format_conversation_turns,
    is_robotic_or_refusal,
    looks_like_clean_spanish,
)


def compute_source_char_budgets(
    total_chars: int,
    weights: dict[str, float],
) -> dict[str, int]:
    """
    Calcula cuántos caracteres corresponden a cada fuente según su peso (45% / 35% / 20%).
    Normaliza los pesos automáticamente por seguridad.
    """
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("La suma de pesos de los datasets debe ser mayor que 0.")
    return {
        name: int(round(total_chars * (weight / weight_sum)))
        for name, weight in weights.items()
    }


def group_subtitle_lines(
    lines: Iterator[str],
    lines_per_block: int = 14,
    min_line_chars: int = 2,
    max_line_chars: int = 240,
) -> Iterator[str]:
    """
    Agrupa líneas sueltas de subtítulos en bloques continuos de diálogo.
    Así el modelo aprende flujo conversacional entre frases en lugar de líneas aisladas.
    """
    buffer: list[str] = []
    for raw_line in lines:
        line = clean_text_basic(raw_line, strip_urls=True)
        # Quitar guiones iniciales sueltos de subtítulos dobles manteniendo el texto natural.
        line = line.lstrip("-— ").strip()
        if len(line) < min_line_chars or len(line) > max_line_chars:
            continue
        if is_robotic_or_refusal(line):
            continue
        buffer.append(line)
        if len(buffer) >= lines_per_block:
            block = "\n".join(buffer)
            if looks_like_clean_spanish(block, min_chars=40):
                yield block + "\n<|endoftext|>"
            buffer = []

    if len(buffer) >= max(4, lines_per_block // 2):
        block = "\n".join(buffer)
        if looks_like_clean_spanish(block, min_chars=40):
            yield block + "\n<|endoftext|>"


def stream_opensubtitles_spanish(
    urls: list[str],
    lines_per_block: int = 14,
    min_line_chars: int = 2,
    max_line_chars: int = 240,
) -> Iterator[str]:
    """
    Descarga en streaming el corpus monolingüe en español de OPUS OpenSubtitles (.txt.gz)
    probando los espejos configurados en orden.
    """
    last_error: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "TauroDatasetBuilder/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                with gzip.GzipFile(fileobj=resp) as gz:
                    text_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="ignore")
                    yield from group_subtitle_lines(
                        text_stream,
                        lines_per_block=lines_per_block,
                        min_line_chars=min_line_chars,
                        max_line_chars=max_line_chars,
                    )
            return
        except Exception as exc:  # noqa: BLE001 - probar siguiente URL de respaldo
            last_error = exc
            print(f"[OpenSubtitles] No se pudo leer {url}: {exc}")

    raise RuntimeError(f"No se pudo descargar OpenSubtitles en español: {last_error}")


def stream_fineweb2_spanish(
    hf_dataset: str = "HuggingFaceFW/fineweb-2",
    hf_config: str = "spa_Latn",
    hf_split: str = "train",
    text_field: str = "text",
    min_doc_chars: int = 200,
    max_doc_chars: int = 12000,
) -> Iterator[str]:
    """
    Lee en streaming documentos limpios en español desde FineWeb-2 (`spa_Latn`).
    """
    from datasets import load_dataset  # import perezoso para permitir tests unitarios sin HF

    ds = load_dataset(hf_dataset, name=hf_config, split=hf_split, streaming=True)
    for row in ds:
        raw = row.get(text_field) or ""
        text = clean_text_basic(raw, strip_urls=True)
        if len(text) < min_doc_chars:
            continue
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars].rsplit("\n", 1)[0].strip()
        if not looks_like_clean_spanish(text, min_chars=min_doc_chars):
            continue
        if is_robotic_or_refusal(text):
            continue
        yield text + "\n<|endoftext|>"


def extract_oasst2_spanish_threads(rows: Iterator[dict]) -> Iterator[str]:
    """
    Reconstruye hilos de conversación completos en español desde OpenAssistant/oasst2
    y los limpia con el filtro anti-robótico.
    """
    messages_by_id: dict[str, dict] = {}
    children_ids: set[str] = set()

    for row in rows:
        if row.get("lang") != "es":
            continue
        if row.get("deleted"):
            continue
        msg_id = row.get("message_id")
        if not msg_id:
            continue
        messages_by_id[msg_id] = row
        parent_id = row.get("parent_id")
        if parent_id:
            children_ids.add(parent_id)

    # Empezamos desde nodos hoja para reconstruir cada conversación raíz -> respuesta final.
    for msg_id, msg in messages_by_id.items():
        if msg_id in children_ids:
            continue
        chain: list[dict[str, str]] = []
        cursor: dict | None = msg
        visited: set[str] = set()
        while cursor is not None:
            cid = cursor.get("message_id")
            if not cid or cid in visited:
                break
            visited.add(cid)
            chain.append(
                {
                    "role": cursor.get("role") or "user",
                    "content": cursor.get("text") or "",
                }
            )
            parent_id = cursor.get("parent_id")
            cursor = messages_by_id.get(parent_id) if parent_id else None

        chain.reverse()
        formatted = format_conversation_turns(chain)
        if formatted:
            yield formatted


def stream_oasst2_spanish(
    hf_dataset: str = "OpenAssistant/oasst2",
    hf_split: str = "train",
) -> Iterator[str]:
    """Descarga OpenAssistant/oasst2 y extrae hilos en español limpios."""
    from datasets import load_dataset

    ds = load_dataset(hf_dataset, split=hf_split)
    yield from extract_oasst2_spanish_threads(iter(ds))


def stream_wildchat_spanish(
    hf_dataset: str = "allenai/WildChat-1M",
    hf_split: str = "train",
    language_name: str = "Spanish",
) -> Iterator[str]:
    """
    Lee en streaming conversaciones de WildChat filtrando solo español
    y descartando respuestas robóticas o moralistas.
    """
    from datasets import load_dataset

    ds = load_dataset(hf_dataset, split=hf_split, streaming=True)
    for row in ds:
        if row.get("language") != language_name:
            continue
        conversation = row.get("conversation") or []
        formatted = format_conversation_turns(conversation)
        if formatted:
            yield formatted


def interleave_conversations(
    oasst_iter: Iterator[str],
    wildchat_iter: Iterator[str],
    oasst_share: float = 0.5,
) -> Iterator[str]:
    """Alterna conversaciones de OASST2 ES y WildChat ES según la proporción configurada."""
    oasst_done = False
    wildchat_done = False
    rng = random.Random(42)

    while not (oasst_done and wildchat_done):
        pick_oasst = (not oasst_done) and (wildchat_done or rng.random() < oasst_share)
        if pick_oasst:
            try:
                yield next(oasst_iter)
            except StopIteration:
                oasst_done = True
        else:
            try:
                yield next(wildchat_iter)
            except StopIteration:
                wildchat_done = True


def build_mixed_corpus(
    config_path: Path,
    output_dir: Path,
    target_total_chars_override: int | None = None,
) -> dict[str, int]:
    """
    Ejecuta la mezcla exacta (45% OpenSubtitles ES / 35% FineWeb-2 ES / 20% Conversaciones ES)
    y escribe `train_corpus.jsonl`, `val_corpus.jsonl` y `tokenizer_sample.txt`.
    """
    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rng = random.Random(cfg.get("seed", 42))
    total_chars = target_total_chars_override or int(cfg["target_total_chars"])
    tok_sample_limit = int(cfg.get("tokenizer_sample_chars", min(total_chars, 80_000_000)))
    val_ratio = float(cfg.get("val_ratio", 0.02))

    sources_cfg = cfg["sources"]
    budgets = compute_source_char_budgets(
        total_chars,
        {
            "dialogue_opensubtitles": float(sources_cfg["dialogue_opensubtitles"]["weight"]),
            "clean_web_spanish": float(sources_cfg["clean_web_spanish"]["weight"]),
            "filtered_conversations": float(sources_cfg["filtered_conversations"]["weight"]),
        },
    )

    sub_cfg = sources_cfg["dialogue_opensubtitles"]
    web_cfg = sources_cfg["clean_web_spanish"]
    conv_cfg = sources_cfg["filtered_conversations"]["subsources"]

    iterators = {
        "dialogue_opensubtitles": stream_opensubtitles_spanish(
            urls=list(sub_cfg["urls"]),
            lines_per_block=int(sub_cfg.get("lines_per_block", 14)),
            min_line_chars=int(sub_cfg.get("min_line_chars", 2)),
            max_line_chars=int(sub_cfg.get("max_line_chars", 240)),
        ),
        "clean_web_spanish": stream_fineweb2_spanish(
            hf_dataset=web_cfg["hf_dataset"],
            hf_config=web_cfg["hf_config"],
            hf_split=web_cfg.get("hf_split", "train"),
            text_field=web_cfg.get("text_field", "text"),
            min_doc_chars=int(web_cfg.get("min_doc_chars", 200)),
            max_doc_chars=int(web_cfg.get("max_doc_chars", 12000)),
        ),
        "filtered_conversations": interleave_conversations(
            stream_oasst2_spanish(
                hf_dataset=conv_cfg["oasst2"]["hf_dataset"],
                hf_split=conv_cfg["oasst2"].get("hf_split", "train"),
            ),
            stream_wildchat_spanish(
                hf_dataset=conv_cfg["wildchat"]["hf_dataset"],
                hf_split=conv_cfg["wildchat"].get("hf_split", "train"),
                language_name=conv_cfg["wildchat"].get("language_name", "Spanish"),
            ),
            oasst_share=float(conv_cfg["oasst2"].get("share", 0.5)),
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_corpus.jsonl"
    val_path = output_dir / "val_corpus.jsonl"
    tok_sample_path = output_dir / "tokenizer_sample.txt"

    collected = {name: 0 for name in budgets}
    active = set(budgets.keys())
    tok_chars_written = 0

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
        tok_sample_path.open("w", encoding="utf-8") as f_tok,
    ):
        while active:
            # Elegir proporcionalmente entre las fuentes que aún no llenan su presupuesto.
            remaining_weights = [
                max(1, budgets[name] - collected[name]) for name in active
            ]
            active_list = list(active)
            chosen = rng.choices(active_list, weights=remaining_weights, k=1)[0]

            try:
                doc_text = next(iterators[chosen])
            except StopIteration:
                print(f"[Tauro Data] Fuente agotada antes del límite: {chosen}")
                active.remove(chosen)
                continue

            record = json.dumps({"source": chosen, "text": doc_text}, ensure_ascii=False)
            if rng.random() < val_ratio:
                f_val.write(record + "\n")
            else:
                f_train.write(record + "\n")

            if tok_chars_written < tok_sample_limit:
                f_tok.write(doc_text.replace("<|endoftext|>", "") + "\n")
                tok_chars_written += len(doc_text)

            collected[chosen] += len(doc_text)
            if collected[chosen] >= budgets[chosen]:
                active.remove(chosen)
                print(
                    f"[Tauro Data] Completado {chosen}: "
                    f"{collected[chosen]:,} / {budgets[chosen]:,} caracteres."
                )

    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el corpus Fase 1 de Tauro en español.")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets_es.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument(
        "--total-chars",
        type=int,
        default=None,
        help="Sobrescribe el límite total de caracteres (útil para pruebas rápidas).",
    )
    args = parser.parse_args()

    stats = build_mixed_corpus(
        config_path=args.config,
        output_dir=args.output_dir,
        target_total_chars_override=args.total_chars,
    )
    total = sum(stats.values())
    print("\n[Tauro Data] Resumen final del corpus:")
    for source, chars in stats.items():
        pct = (chars / total * 100.0) if total else 0.0
        print(f"  - {source}: {chars:,} chars ({pct:.1f}%)")


if __name__ == "__main__":
    main()
