"""
Pruebas unitarias para la lógica de mezcla 45/35/20 y procesamiento (`tests/test_pipeline_helpers.py`).

Lógica y propósito:
Comprueba sin necesidad de internet que los presupuestos de caracteres (45/35/20),
la agrupación de líneas de subtítulos en diálogos continuos y la reconstrucción de hilos
de conversación OASST2 funcionen de forma exacta.
"""

import json
import tempfile
import unittest
from pathlib import Path

from data.build_shards import iter_jsonl_texts
from data.download_es import (
    compute_source_char_budgets,
    extract_oasst2_spanish_threads,
    group_subtitle_lines,
)


class TestPipelineHelpers(unittest.TestCase):
    def test_compute_source_char_budgets_45_35_20(self) -> None:
        budgets = compute_source_char_budgets(
            1_000_000,
            {
                "dialogue_opensubtitles": 0.45,
                "clean_web_spanish": 0.35,
                "filtered_conversations": 0.20,
            },
        )
        self.assertEqual(budgets["dialogue_opensubtitles"], 450_000)
        self.assertEqual(budgets["clean_web_spanish"], 350_000)
        self.assertEqual(budgets["filtered_conversations"], 200_000)

    def test_group_subtitle_lines_creates_dialogue_blocks(self) -> None:
        lines = [
            "- ¿Qué haces tan tarde?",
            "- Nada, jugando otra partida.",
            "- Siempre dices lo mismo.",
            "- Esta es la última, te lo juro.",
            "- Sí, claro, como ayer a las tres.",
            "- Bueno, ya voy saliendo.",
        ]
        blocks = list(group_subtitle_lines(iter(lines), lines_per_block=4))
        self.assertEqual(len(blocks), 1)
        self.assertIn("¿Qué haces tan tarde?", blocks[0])
        self.assertTrue(blocks[0].endswith("<|endoftext|>"))

    def test_extract_oasst2_spanish_threads_filters_non_es_and_robotic(self) -> None:
        rows = [
            {"message_id": "1", "parent_id": None, "lang": "es", "role": "prompter", "text": "¿Qué tal tu día?", "deleted": False},
            {"message_id": "2", "parent_id": "1", "lang": "es", "role": "assistant", "text": "¡Súper bien! Aquí echando cotorreo.", "deleted": False},
            {"message_id": "3", "parent_id": None, "lang": "es", "role": "prompter", "text": "Cuéntame un chiste", "deleted": False},
            {"message_id": "4", "parent_id": "3", "lang": "es", "role": "assistant", "text": "Como modelo de lenguaje no tengo humor.", "deleted": False},
            {"message_id": "5", "parent_id": None, "lang": "en", "role": "prompter", "text": "Hello", "deleted": False},
            {"message_id": "6", "parent_id": "5", "lang": "en", "role": "assistant", "text": "Hi there", "deleted": False},
        ]
        threads = list(extract_oasst2_spanish_threads(iter(rows)))
        self.assertEqual(len(threads), 1)
        self.assertIn("¡Súper bien! Aquí echando cotorreo.", threads[0])

    def test_iter_jsonl_texts_reads_clean_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.jsonl"
            records = [
                {"source": "dialogue_opensubtitles", "text": "Hola bro\n<|endoftext|>"},
                {"source": "clean_web_spanish", "text": "Texto limpio en español.\n<|endoftext|>"},
            ]
            path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            texts = list(iter_jsonl_texts(path))
            self.assertEqual(len(texts), 2)
            self.assertEqual(texts[0], "Hola bro\n<|endoftext|>")


if __name__ == "__main__":
    unittest.main()
