"""Metricas espectrais e semanticas para avaliacao do recomendador."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def cumulative_explained_variance(singular_values: NDArray[np.float64], k: int) -> float:
    """Calcula E(k) = sum_{i=1..k}(sigma_i^2) / sum_{i=1..r}(sigma_i^2)."""
    if singular_values.size == 0:
        return 0.0
    k_eff = max(1, min(k, singular_values.size))
    sq = singular_values**2
    return float(np.sum(sq[:k_eff]) / np.sum(sq))


def frobenius_relative_error(explained_variance: float) -> float:
    """Calcula sqrt(1 - E(k)) para erro relativo de Frobenius."""
    bounded = max(0.0, min(1.0, explained_variance))
    return float(math.sqrt(1.0 - bounded))


def overlap_at_k(reference_tags: set[str], recommended_tags: Iterable[str], k: int) -> float:
    """Mede consistencia semantica por sobreposicao de conjuntos em Top-K."""
    top_k = set(list(recommended_tags)[: max(0, k)])
    if not reference_tags:
        return 0.0
    return len(reference_tags & top_k) / len(reference_tags)


def long_tail_diversity(recommended_ids: Iterable[int], top_popular_ids: set[int]) -> float:
    """Proporcao de itens recomendados fora da cabeca de popularidade."""
    recs = list(recommended_ids)
    if not recs:
        return 0.0
    outside_head = [item_id for item_id in recs if item_id not in top_popular_ids]
    return len(outside_head) / len(recs)