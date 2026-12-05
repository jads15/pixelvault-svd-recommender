"""Metricas puras para avaliacao de modelos de recomendacao."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def rmse(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    mask_observed: NDArray[np.bool_],
) -> float:
    """Calcula RMSE apenas sobre posicoes observadas.

    Args:
        y_true: Matriz real com ratings.
        y_pred: Matriz prevista com ratings.
        mask_observed: Mascara booleana das posicoes validas de avaliacao.

    Returns:
        RMSE escalar.
    """
    if y_true.shape != y_pred.shape or y_true.shape != mask_observed.shape:
        raise ValueError("Shapes de y_true, y_pred e mask_observed devem coincidir")
    if not np.any(mask_observed):
        return 0.0
    error = y_true[mask_observed] - y_pred[mask_observed]
    return float(np.sqrt(np.mean(error**2)))


def precision_at_k(recommended_ids: Iterable[int], relevant_ids: set[int], k: int) -> float:
    """Calcula Precision@K para um usuario.

    Args:
        recommended_ids: Ranking ordenado de IDs recomendados.
        relevant_ids: Conjunto de itens relevantes.
        k: Corte do ranking.

    Returns:
        Fracao de recomendacoes relevantes entre as K primeiras.
    """
    if k <= 0:
        return 0.0
    top_k = list(recommended_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return float(hits / len(top_k))


def recall_at_k(recommended_ids: Iterable[int], relevant_ids: set[int], k: int) -> float:
    """Calcula Recall@K para um usuario.

    Args:
        recommended_ids: Ranking ordenado de IDs recomendados.
        relevant_ids: Conjunto de itens relevantes.
        k: Corte do ranking.

    Returns:
        Fracao de itens relevantes recuperados no Top-K.
    """
    if not relevant_ids:
        return 0.0
    if k <= 0:
        return 0.0
    top_k = set(list(recommended_ids)[:k])
    return float(len(top_k.intersection(relevant_ids)) / len(relevant_ids))


def explained_variance_curve(singular_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Retorna curva acumulada de variancia explicada E(k).

    Args:
        singular_values: Vetor de valores singulares ordenados.

    Returns:
        Vetor com E(k) acumulado para cada k.
    """
    if singular_values.ndim != 1:
        raise ValueError("singular_values deve ser vetor 1D")
    if singular_values.size == 0:
        return np.array([], dtype=np.float64)
    energies = singular_values.astype(np.float64) ** 2
    total = float(np.sum(energies))
    if math.isclose(total, 0.0):
        return np.zeros_like(energies)
    cumulative = np.cumsum(energies) / total
    return cumulative.astype(np.float64)


def cumulative_explained_variance(singular_values: NDArray[np.float64], k: int) -> float:
    """Alias de compatibilidade para E(k)."""
    curve = explained_variance_curve(singular_values)
    if curve.size == 0:
        return 0.0
    idx = max(1, min(k, curve.size)) - 1
    return float(curve[idx])


def frobenius_relative_error(explained_variance: float) -> float:
    """Calcula sqrt(1 - E(k)) para erro relativo de Frobenius."""
    bounded = max(0.0, min(1.0, explained_variance))
    return float(math.sqrt(1.0 - bounded))