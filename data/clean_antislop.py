"""
Módulo de limpieza y filtrado anti-robótico para Tauro (`data/clean_antislop.py`).

Lógica y propósito:
Este módulo filtra textos y conversaciones en español antes de tokenizarlos.
Su trabajo principal es evitar que Tauro aprenda frases robóticas o negativas
moralistas típicas de asistentes genéricos (por ejemplo: "Como modelo de lenguaje...",
"No puedo ayudarte con eso"), además de limpiar basura HTML, spam o líneas vacías.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable


# Patrones de frases robóticas o rechazos moralistas que contaminan el tono natural.
ROBOTIC_PHRASE_PATTERNS = [
    r"\bcomo\s+(?:un\s+)?modelo\s+de\s+lenguaje\b",
    r"\bcomo\s+(?:una\s+)?inteligencia\s+artificial\b",
    r"\bcomo\s+asistente\s+(?:de\s+)?(?:ia|inteligencia\s+artificial|virtual)\b",
    r"\bno\s+tengo\s+(?:sentimientos|emociones|cuerpo|opiniones\s+personales|conciencia)\b",
    r"\bno\s+puedo\s+(?:ayudarte|cumplir|responder|generar|proporcionar|asistirte)\s+con\s+(?:eso|esa\s+solicitud|este\s+tipo\s+de)\b",
    r"\bva\s+en\s+contra\s+de\s+mis\s+(?:principios|directrices|pol[ií]ticas)\b",
    r"\bes\s+importante\s+recordar\s+que\s+(?:cada\s+persona|el\s+respeto|como\s+ia)\b",
    r"\bas\s+an\s+ai\s+language\s+model\b",
    r"\bi\s+cannot\s+fulfill\s+this\s+request\b",
    r"\bi['’]?m\s+sorry,\s+but\s+i\s+(?:can'?t|cannot)\b",
]

_COMPILED_ROBOTIC_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in ROBOTIC_PHRASE_PATTERNS
]

# Expresiones para limpiar ruido web sin romper emojis ni signos del español.
_HTML_TAG_RE = re.compile(r"<(?!/?think\b)(?!\|(?:user|assistant|system|image|endoftext|pad)\|>)[a-zA-Z/][^>]{0,120}>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_for_matching(text: str) -> str:
    """Normaliza acentos y mayúsculas solo para comparar patrones sin alterar el texto real."""
    decomposed = unicodedata.normalize("NFD", text)
    without_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return without_accents.lower()


def is_robotic_or_refusal(text: str) -> bool:
    """
    Devuelve True si el texto contiene muletillas robóticas de IA o rechazos moralistas.
    """
    if not text or not text.strip():
        return True
    normalized = normalize_for_matching(text)
    return any(pattern.search(normalized) for pattern in _COMPILED_ROBOTIC_PATTERNS)


def clean_text_basic(text: str, strip_urls: bool = True) -> str:
    """
    Limpia ruido básico (HTML suelto, URLs opcionales y espacios excesivos)
    conservando tildes, 'ñ', signos de puntuación y emojis.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    if strip_urls:
        cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def looks_like_clean_spanish(text: str, min_chars: int = 12) -> bool:
    """
    Filtro rápido para descartar basura, código puro o fragmentos sin letras suficientes.
    """
    if len(text) < min_chars:
        return False
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if alpha_chars / max(len(text), 1) < 0.45:
        return False
    # Evitar bloques con demasiados símbolos típicos de código fuente o logs.
    code_symbols = sum(text.count(sym) for sym in ("{", "}", ";", "=>", "::", "Traceback"))
    if code_symbols > max(4, len(text) // 40):
        return False
    return True


def format_conversation_turns(
    turns: Iterable[dict[str, str]],
    eos_token: str = "<|endoftext|>",
) -> str | None:
    """
    Convierte una lista de turnos [{'role': 'user'|'assistant', 'content': '...'}]
    al formato nativo de Tauro, descartando la conversación si algún turno
    del asistente contiene frases robóticas o rechazos.
    """
    formatted_parts: list[str] = []
    valid_turns = 0
    has_assistant = False

    for turn in turns:
        role = (turn.get("role") or "").strip().lower()
        content = clean_text_basic(turn.get("content") or "", strip_urls=False)
        if not content:
            continue

        if role in ("user", "prompter", "human"):
            formatted_parts.append(f"<|user|>\n{content}")
            valid_turns += 1
        elif role in ("assistant", "bot", "model"):
            if is_robotic_or_refusal(content):
                return None
            formatted_parts.append(f"<|assistant|>\n{content}")
            valid_turns += 1
            has_assistant = True
        elif role == "system":
            formatted_parts.append(f"<|system|>\n{content}")

    if valid_turns < 2 or not has_assistant:
        return None

    return "\n".join(formatted_parts) + f"\n{eos_token}"
