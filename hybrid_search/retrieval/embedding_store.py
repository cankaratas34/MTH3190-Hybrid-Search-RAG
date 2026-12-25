"""Doküman vektörlerinin hesaplanması ve diskte saklanması."""

from __future__ import annotations

import hashlib
import logging
import os
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hybrid_search.config import DATA_DIR
from hybrid_search.dataset import Document
from hybrid_search.retrieval.encoder import TextEncoder

logger = logging.getLogger(__name__)


class EmbeddingStore:
    """Vektörleri bir kez hesaplar, sonraki çalıştırmalarda diskten okur."""

    def __init__(self, directory: Path = DATA_DIR / "embeddings") -> None:
        self._path = Path(directory) / "documents.npz"

    def load_or_compute(
        self, documents: Sequence[Document], encoder: TextEncoder
    ) -> np.ndarray:
        """Kayıtlı vektörler bu model ve dokümanlara aitse onları döner."""
        fingerprint = _fingerprint(documents, encoder)
        saved = self._load(fingerprint)
        if saved is not None:
            return saved

        logger.info(
            "%d dokümanın vektörü hesaplanıyor. Yalnızca ilk seferde yapılır, "
            "birkaç dakika sürer.",
            len(documents),
        )
        embeddings = encoder.encode_documents([doc.content for doc in documents])
        self._save(embeddings, fingerprint)
        return embeddings

    def _load(self, fingerprint: str) -> np.ndarray | None:
        if not self._path.is_file():
            return None
        try:
            with np.load(self._path) as saved:
                if str(saved["fingerprint"]) == fingerprint:
                    return saved["embeddings"]
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            logger.warning("Kayıtlı vektörler okunamadı, yeniden hesaplanacak: %s", exc)
        return None

    def _save(self, embeddings: np.ndarray, fingerprint: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Önce geçici dosyaya yazılır: işlem yarıda kesilirse bozuk dosya kalmaz.
        temporary = self._path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez(file, embeddings=embeddings, fingerprint=np.array(fingerprint))
        os.replace(temporary, self._path)


def _fingerprint(documents: Sequence[Document], encoder: TextEncoder) -> str:
    """Model veya dokümanlar değişirse değişen özet değer."""
    digest = hashlib.sha256(encoder.identifier.encode())
    for doc in documents:
        digest.update(f"\0{doc.doc_id}\0{doc.content}".encode())
    return digest.hexdigest()
