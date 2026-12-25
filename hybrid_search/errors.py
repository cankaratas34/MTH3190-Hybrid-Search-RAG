"""Kullanıcıya anlaşılır mesajla gösterilen hatalar."""


class HybridSearchError(RuntimeError):
    """Projedeki beklenen hataların ortak sınıfı."""


class DatasetError(HybridSearchError):
    """Veri seti indirilemediğinde veya bozuk olduğunda fırlatılır."""


class ModelError(HybridSearchError):
    """Yapay zeka modeli indirilemediğinde veya yüklenemediğinde fırlatılır."""
