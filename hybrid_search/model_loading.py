"""Hazır yapay zeka modellerinin yüklenmesi.

Kütüphaneler ağır olduğu için fonksiyonların içinde, yalnızca gerektiğinde
yüklenir. Böylece sadece BM25 kullanan komutlar hızlı açılır.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from hybrid_search.errors import ModelError


def load_sentence_model(kind: str, name: str, revision: str):
    """Bir Sentence-Transformers modeli yükler.

    kind: "SentenceTransformer" (bi-encoder) veya "CrossEncoder".
    """
    import sentence_transformers

    with _loading(name):
        return getattr(sentence_transformers, kind)(name, revision=revision, device="cpu")


def load_language_model(name: str, revision: str):
    """Metin üreten bir dil modelini yükler; (tokenizer, model) döner."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with _loading(name):
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.float32
        )
        return tokenizer, model.eval()


@contextmanager
def _loading(name: str) -> Iterator[None]:
    """Gereksiz çıktıları kapatır, hataları anlaşılır bir mesaja çevirir."""
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    try:
        yield
    except Exception as exc:
        raise ModelError(
            f"{name} modeli yüklenemedi. İlk kullanımda internet bağlantısı gerekir.\n{exc}"
        ) from exc
