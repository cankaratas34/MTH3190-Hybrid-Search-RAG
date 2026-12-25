"""Hazır yapay zeka modellerinin yüklenmesi."""

from __future__ import annotations

import logging

from hybrid_search.errors import ModelError


def load_model(kind: str, name: str, revision: str):
    """Sentence-Transformers modelini yükler; ilk seferde internetten iner.

    kind: "SentenceTransformer" (bi-encoder) veya "CrossEncoder".
    """
    # Kütüphaneler ağırdır; yalnızca gerçekten gerektiğinde yüklenir. Böylece
    # sadece BM25 kullanan komutlar hızlı açılır.
    import sentence_transformers
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    try:
        return getattr(sentence_transformers, kind)(name, revision=revision, device="cpu")
    except Exception as exc:
        raise ModelError(
            f"{name} modeli yüklenemedi. İlk kullanımda internet bağlantısı gerekir.\n{exc}"
        ) from exc
