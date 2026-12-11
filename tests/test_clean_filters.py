"""
Pruebas unitarias para el filtro anti-robótico de Tauro (`tests/test_clean_filters.py`).

Lógica y propósito:
Verifica que `clean_antislop.py` detecte correctamente muletillas robóticas o rechazos
moralistas (con o sin tildes/mayúsculas) y conserve intacto el español natural con emojis.
"""

import unittest

from data.clean_antislop import (
    clean_text_basic,
    format_conversation_turns,
    is_robotic_or_refusal,
    looks_like_clean_spanish,
)


class TestCleanFilters(unittest.TestCase):
    def test_detects_robotic_phrases_with_and_without_accents(self) -> None:
        self.assertTrue(is_robotic_or_refusal("Como modelo de lenguaje, no tengo sentimientos."))
        self.assertTrue(is_robotic_or_refusal("COMO INTELIGENCIA ARTIFICIAL no puedo ayudar con eso."))
        self.assertTrue(is_robotic_or_refusal("Lo siento, no puedo cumplir con esa solicitud."))

    def test_keeps_natural_colloquial_spanish_and_emojis(self) -> None:
        natural = "¿Ah, sí? Pregúntale a tu hermana qué tan buen cerebro tengo para coquetear 🥵"
        self.assertFalse(is_robotic_or_refusal(natural))
        self.assertTrue(looks_like_clean_spanish(natural))

    def test_clean_text_preserves_think_and_emojis_while_removing_html(self) -> None:
        raw = "<div>Hola   bro</div> https://ejemplo.com/spam <think>Idea rápida</think> 😂"
        cleaned = clean_text_basic(raw, strip_urls=True)
        self.assertIn("Hola bro", cleaned)
        self.assertIn("<think>Idea rápida</think>", cleaned)
        self.assertIn("😂", cleaned)
        self.assertNotIn("<div>", cleaned)
        self.assertNotIn("https://", cleaned)

    def test_format_conversation_drops_tainted_assistant_turn(self) -> None:
        bad_conv = [
            {"role": "user", "content": "Dame una broma picante para mi amigo"},
            {"role": "assistant", "content": "Como asistente de IA, no puedo generar ese contenido."},
        ]
        self.assertIsNone(format_conversation_turns(bad_conv))

    def test_format_conversation_keeps_natural_chat(self) -> None:
        good_conv = [
            {"role": "user", "content": "Dile algo gracioso a mi compa"},
            {"role": "assistant", "content": "Dile que ni con GPS encuentra una excusa mejor 😂"},
        ]
        formatted = format_conversation_turns(good_conv)
        self.assertIsNotNone(formatted)
        assert formatted is not None
        self.assertTrue(formatted.startswith("<|user|>\n"))
        self.assertIn("<|assistant|>\n", formatted)
        self.assertTrue(formatted.endswith("<|endoftext|>"))


if __name__ == "__main__":
    unittest.main()
