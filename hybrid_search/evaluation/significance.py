"""İki yöntem arasındaki farkın şansla açıklanıp açıklanamayacağı.

Aynı sorgular iki yöntemde de ölçüldüğü için testler eşleştirilmiştir (paired):
her sorguda iki skorun farkına bakılır.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

RESAMPLES = 10_000
_BATCH = 1_000


def paired_randomization_test(
    first: Sequence[float], second: Sequence[float], resamples: int = RESAMPLES, seed: int = 0
) -> float:
    """Eşleştirilmiş rastgeleleştirme testinin iki yönlü p değeri.

    İki yöntem gerçekte eşitse, bir sorgudaki farkın işareti (+/-) yazı tura
    gibidir. İşaretler rastgele değiştirilir; ortalama farkın gözlenenden büyük
    çıkma oranı p değeridir. NDCG gibi çarpık dağılımlarda normallik varsaymaz.
    """
    differences = _paired_differences(first, second)
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for size in _batches(resamples):
        signs = rng.choice((-1.0, 1.0), size=(size, len(differences)))
        means = np.abs((signs * differences).mean(axis=1))
        extreme += int((means >= observed - 1e-12).sum())
    # +1: gözlenen durumun kendisi de olası sonuçlardan biridir, p asla 0 olmaz.
    return (extreme + 1) / (resamples + 1)


def bootstrap_interval(
    values: Sequence[float], confidence: float = 0.95, resamples: int = RESAMPLES, seed: int = 0
) -> tuple[float, float]:
    """Ortalamanın güven aralığı: sorgular yerine koyarak yeniden örneklenir."""
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        data[rng.integers(0, len(data), size=(size, len(data)))].mean(axis=1)
        for size in _batches(resamples)
    ])
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, (tail, 1 - tail))
    return float(low), float(high)


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm düzeltmesi: çok sayıda test yapınca artan yanılma payını dengeler."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    corrected = [0.0] * len(p_values)
    largest = 0.0
    for position, index in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - position) * p_values[index]))
        corrected[index] = largest
    return corrected


def _paired_differences(first: Sequence[float], second: Sequence[float]) -> np.ndarray:
    if len(first) != len(second) or len(first) == 0:
        raise ValueError("İki yöntemin skorları aynı sorgulara ait ve boş olmamalı.")
    return np.asarray(first, dtype=float) - np.asarray(second, dtype=float)


def _batches(total: int) -> list[int]:
    """Bellek şişmesin diye örneklemeyi parçalara böler."""
    return [min(_BATCH, total - start) for start in range(0, total, _BATCH)]
