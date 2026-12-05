"""Modelo de recomendacao baseado em SVD truncado (esqueleto inicial)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .exceptions import ModelNotFittedError


class SVDRecommender:
    """Recomendador por fatoracao de matriz via SVD truncado."""

    def __init__(self, k: int = 20) -> None:
        self.k = k
        self._is_fitted = False
        self.embeddings_: NDArray[np.float64] | None = None

    def fit(self, _x: NDArray[np.float64]) -> "SVDRecommender":
        """Ajusta o modelo e constroi embeddings latentes."""
        self._is_fitted = True
        return self

    def similar_items(self, _item_id: int, _top_k: int = 10) -> list[int]:
        """Retorna IDs de itens similares via cosseno no espaco latente."""
        self._ensure_fitted()
        raise NotImplementedError("Implementacao pendente")

    def recommend_profile(self, _profile: NDArray[np.float64], _top_k: int = 10) -> list[int]:
        """Retorna recomendacoes para um perfil vetorial de usuario."""
        self._ensure_fitted()
        raise NotImplementedError("Implementacao pendente")

    def save_artifacts(self, _path: str) -> None:
        """Persiste artefatos do modelo."""
        self._ensure_fitted()
        raise NotImplementedError("Implementacao pendente")

    @classmethod
    def load_artifacts(cls, _path: str) -> "SVDRecommender":
        """Carrega artefatos persistidos de um modelo ajustado."""
        raise NotImplementedError("Implementacao pendente")

    def _ensure_fitted(self) -> None:
        if not self._is_fitted:
            raise ModelNotFittedError("SVDRecommender ainda nao foi ajustado com fit()")