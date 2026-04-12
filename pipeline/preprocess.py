"""Text normalization for articles and references."""

from __future__ import annotations

import re
import unicodedata


_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize unicode and whitespace; strip control chars."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text).strip()
    return text


def article_to_single_string(article: str) -> str:
    """CNN/DailyMail articles are already one string; enforce cleaning."""
    return clean_text(article)


def reference_summary_to_string(highlights: str | list[str]) -> str:
    """Flatten highlights to a single space-separated string for ROUGE."""
    if isinstance(highlights, list):
        return clean_text(" ".join(highlights))
    return clean_text(highlights)
