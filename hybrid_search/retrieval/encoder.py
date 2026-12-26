"""Metni anlam vektörüne çeviren model (bi-encoder)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import cached_property

import numpy as np

from hybrid_search.config import EMBEDDING_MODEL, EMBEDDING_REVISION, QUERY_PREFIX
from hybrid_search.model_loading import load_sentence_model


class TextEncoder(ABC):
    """Metinleri aynı vektör uzayına yerleştiren model arayüzü."""

    @property
    @abstractmethod
    def identifier(self) -> str:
        """Modeli ve sürümünü tek başına belirleyen ad."""

    @abstractmethod
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Her satırı bir dokümanın vektörü olan matrisi döner."""

    @abstractmethod
    def encode_query(self, text: str) -> np.ndarray:
        """Sorgunun vektörünü döner."""


class SentenceTransformerEncoder(TextEncoder):
    """Sentence-Transformers kütüphanesindeki bir modeli kullanır.

    Doküman ve sorgu birbirinden bağımsız kodlanır. Bu yüzden doküman
    vektörleri bir kez hesaplanıp saklanır, aramada yalnızca sorgu kodlanır.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_REVISION,
        query_prefix: str = QUERY_PREFIX,
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._query_prefix = query_prefix
        self._batch_size = batch_size

    @property
    def identifier(self) -> str:
        return f"{self._model_name}@{self._revision}"

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            # İlerleme çubuğu yalnızca uzun süren işlerde anlamlı.
            show_progress_bar=len(texts) > 1000,
        )

    def encode_query(self, text: str) -> np.ndarray:
        return self._model.encode(self._query_prefix + text, show_progress_bar=False)

    @cached_property
    def _model(self):
        return load_sentence_model("SentenceTransformer", self._model_name, self._revision)


def to_unit_length(vectors: np.ndarray) -> np.ndarray:
    """Her satırı kendi uzunluğuna böler (L2 normalizasyonu)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.maximum(lengths, 1e-12))


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """left'in her satırı ile right'ın her satırı arasındaki kosinüs."""
    return to_unit_length(left) @ to_unit_length(right).T
