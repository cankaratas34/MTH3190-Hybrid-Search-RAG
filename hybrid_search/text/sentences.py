"""Metni cümlelere bölme."""

from __future__ import annotations

import re

# Noktalama + boşluk + büyük harf/rakam. "vs. 12" veya "et al. The" gibi
# kısaltmaların sonundaki nokta cümle bitişi sayılmaz.
_BOUNDARY = re.compile(
    r"(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)(?<!\bFig\.)(?<!\bno\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9])"
)


def split_sentences(text: str) -> list[str]:
    """Boş olmayan cümleleri sırasıyla döner."""
    return [part.strip() for part in _BOUNDARY.split(text.strip()) if part.strip()]
