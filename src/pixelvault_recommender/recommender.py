"""Motor SVD colaborativo com predicao de rating e similaridade vetorizada."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .exceptions import ModelNotFittedError


@dataclass(slots=True)
class SimilarItem:
    """Representa similaridade item-item no espaco latente."""

    game_id: int
    cosine_similarity: float


@dataclass(slots=True)
class UserRecommendation:
    """Representa recomendacao para usuario com score previsto."""

    game_id: int
    predicted_rating: float


class SVDRecommender:
    """Recomendador por fatoracao de matriz via SVD truncado.

    Implementa predicao com reintroducao da media por usuario e clipping
    no dominio de ratings.
    """

    def __init__(self, k: int = 20, rating_min: float = 0.5, rating_max: float = 5.0) -> None:
        if k < 1:
            raise ValueError("k deve ser >= 1")
        if rating_min >= rating_max:
            raise ValueError("rating_min deve ser menor que rating_max")
        self.k = k
        self.rating_min = rating_min
        self.rating_max = rating_max
        self._is_fitted = False
        self.embeddings_: NDArray[np.float64] | None = None  # (k, n)
        self.embeddings_norm_: NDArray[np.float64] | None = None  # (k, n)
        self.user_factors_: NDArray[np.float64] | None = None  # (m, k) = U_k Sigma_k
        self.Vt_k_: NDArray[np.float64] | None = None
        self.U_k_: NDArray[np.float64] | None = None
        self.s_k_: NDArray[np.float64] | None = None
        self.user_means_: NDArray[np.float64] | None = None
        self.mask_observed_: NDArray[np.bool_] | None = None
        self.user_ids_: list[int] = []
        self.game_ids_: list[int] = []
        self.user_to_idx: dict[int, int] = {}
        self.game_to_idx: dict[int, int] = {}
        self.total_energy_: float = 0.0

    def fit(
        self,
        r_centered: NDArray[np.float64],
        user_means: NDArray[np.float64],
        mask_observed: NDArray[np.bool_],
        user_ids: list[int],
        game_ids: list[int],
    ) -> "SVDRecommender":
        """Ajusta o modelo SVD truncado a partir da matriz centrada.

        Args:
            r_centered: Matriz centrada por usuario (m, n).
            user_means: Vetor coluna de medias por usuario (m, 1).
            mask_observed: Mascara booleana de observacao (m, n).
            user_ids: IDs na ordem das linhas.
            game_ids: IDs na ordem das colunas.

        Returns:
            Instancia ajustada.
        """
        if r_centered.ndim != 2:
            raise ValueError("r_centered deve ser matriz 2D")
        if user_means.ndim != 2 or user_means.shape[1] != 1:
            raise ValueError("user_means deve ter shape (m, 1)")
        if r_centered.shape != mask_observed.shape:
            raise ValueError("mask_observed deve ter mesmo shape de r_centered")
        if user_means.shape[0] != r_centered.shape[0]:
            raise ValueError("user_means incompatível com numero de usuarios")
        if len(user_ids) != r_centered.shape[0] or len(game_ids) != r_centered.shape[1]:
            raise ValueError("IDs de usuario/jogo incompatíveis com shape da matriz")

        u, s, vt = np.linalg.svd(r_centered.astype(np.float64), full_matrices=False)
        self.total_energy_ = float(np.sum(s**2))
        k_eff = min(self.k, s.shape[0])
        self.U_k_ = u[:, :k_eff]
        self.s_k_ = s[:k_eff]
        self.Vt_k_ = vt[:k_eff, :]

        self.user_factors_ = self.U_k_ * self.s_k_[None, :]
        self.embeddings_ = self.s_k_[:, None] * self.Vt_k_

        eps = 1e-12
        norms = np.linalg.norm(self.embeddings_, axis=0, keepdims=True)
        self.embeddings_norm_ = self.embeddings_ / np.clip(norms, eps, None)

        self.user_means_ = user_means.astype(np.float64)
        self.mask_observed_ = mask_observed
        self.user_ids_ = list(user_ids)
        self.game_ids_ = list(game_ids)
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(self.user_ids_)}
        self.game_to_idx = {game_id: idx for idx, game_id in enumerate(self.game_ids_)}
        self._is_fitted = True
        return self

    def predict_rating(self, user_id: int, game_id: int) -> float | None:
        """Prediz rating para par usuario-jogo com clipping.

        Retorna None para cold start (usuario ou jogo desconhecido).
        """
        self._ensure_fitted()
        if user_id not in self.user_to_idx or game_id not in self.game_to_idx:
            return None

        assert self.user_factors_ is not None
        assert self.Vt_k_ is not None
        assert self.user_means_ is not None

        u_idx = self.user_to_idx[user_id]
        g_idx = self.game_to_idx[game_id]

        pred_centered = float(np.dot(self.user_factors_[u_idx, :], self.Vt_k_[:, g_idx]))
        pred = float(self.user_means_[u_idx, 0] + pred_centered)
        return float(np.clip(pred, self.rating_min, self.rating_max))

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 5,
        exclude_played: bool = True,
    ) -> list[UserRecommendation]:
        """Gera recomendacoes com maiores ratings previstos para um usuario."""
        self._ensure_fitted()
        if user_id not in self.user_to_idx:
            return []

        assert self.user_factors_ is not None
        assert self.Vt_k_ is not None
        assert self.user_means_ is not None
        assert self.mask_observed_ is not None

        u_idx = self.user_to_idx[user_id]
        centered_scores = self.user_factors_[u_idx, :] @ self.Vt_k_
        scores = self.user_means_[u_idx, 0] + centered_scores
        scores = np.clip(scores, self.rating_min, self.rating_max)

        if exclude_played:
            scores = scores.copy()
            scores[self.mask_observed_[u_idx, :]] = -np.inf

        top_n_eff = max(1, min(top_n, scores.shape[0]))
        top_idx = np.argpartition(scores, -top_n_eff)[-top_n_eff:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        recs: list[UserRecommendation] = []
        for g_idx in top_idx:
            score = float(scores[g_idx])
            if np.isfinite(score):
                recs.append(
                    UserRecommendation(
                        game_id=self.game_ids_[int(g_idx)],
                        predicted_rating=score,
                    )
                )
        return recs

    def similar_items(self, game_id: int, top_n: int = 5, min_sim: float = 0.0) -> list[SimilarItem]:
        """Retorna itens mais similares por cosseno no espaco latente."""
        self._ensure_fitted()
        if game_id not in self.game_to_idx:
            return []

        assert self.embeddings_norm_ is not None

        idx = self.game_to_idx[game_id]
        target = self.embeddings_norm_[:, idx]
        sims = self.embeddings_norm_.T @ target

        sims[idx] = -np.inf
        valid = np.where(sims >= min_sim)[0]
        if valid.size == 0:
            return []

        top_n_eff = max(1, min(top_n, valid.size))
        valid_scores = sims[valid]
        sel = valid[np.argpartition(valid_scores, -top_n_eff)[-top_n_eff:]]
        sel = sel[np.argsort(sims[sel])[::-1]]

        return [
            SimilarItem(game_id=self.game_ids_[j], cosine_similarity=float(sims[j]))
            for j in sel
        ]

    def save_artifacts(self, path: str) -> None:
        """Persiste artefatos do modelo em arquivo NPZ."""
        self._ensure_fitted()
        assert self.U_k_ is not None
        assert self.s_k_ is not None
        assert self.Vt_k_ is not None
        assert self.user_means_ is not None
        assert self.mask_observed_ is not None

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            k=np.array([self.k], dtype=np.int64),
            rating_min=np.array([self.rating_min], dtype=np.float64),
            rating_max=np.array([self.rating_max], dtype=np.float64),
            U_k=self.U_k_,
            s_k=self.s_k_,
            Vt_k=self.Vt_k_,
            user_means=self.user_means_,
            mask_observed=self.mask_observed_.astype(np.int8),
            user_ids=np.array(self.user_ids_, dtype=np.int64),
            game_ids=np.array(self.game_ids_, dtype=np.int64),
            total_energy=np.array([self.total_energy_], dtype=np.float64),
        )

    @classmethod
    def load_artifacts(cls, path: str) -> "SVDRecommender":
        """Carrega artefatos persistidos de um modelo ajustado."""
        with np.load(path, allow_pickle=False) as data:
            model = cls(
                k=int(data["k"][0]),
                rating_min=float(data["rating_min"][0]),
                rating_max=float(data["rating_max"][0]),
            )
            model.U_k_ = data["U_k"].astype(np.float64)
            model.s_k_ = data["s_k"].astype(np.float64)
            model.Vt_k_ = data["Vt_k"].astype(np.float64)
            model.user_means_ = data["user_means"].astype(np.float64)
            model.mask_observed_ = data["mask_observed"].astype(np.int8).astype(bool)
            model.user_ids_ = data["user_ids"].astype(np.int64).tolist()
            model.game_ids_ = data["game_ids"].astype(np.int64).tolist()
            model.total_energy_ = float(data["total_energy"][0]) if "total_energy" in data else float(np.sum(model.s_k_**2))

        model.user_factors_ = model.U_k_ * model.s_k_[None, :]
        model.embeddings_ = model.s_k_[:, None] * model.Vt_k_
        eps = 1e-12
        norms = np.linalg.norm(model.embeddings_, axis=0, keepdims=True)
        model.embeddings_norm_ = model.embeddings_ / np.clip(norms, eps, None)
        model.user_to_idx = {u: i for i, u in enumerate(model.user_ids_)}
        model.game_to_idx = {g: j for j, g in enumerate(model.game_ids_)}
        model._is_fitted = True
        return model

    @property
    def explained_variance(self) -> float:
        """Retorna variancia explicada pelo k atual."""
        self._ensure_fitted()
        assert self.s_k_ is not None
        s2 = self.s_k_**2
        if self.total_energy_ <= 0.0:
            return 0.0
        return float(np.sum(s2) / self.total_energy_)

    def _ensure_fitted(self) -> None:
        if not self._is_fitted:
            raise ModelNotFittedError("SVDRecommender ainda nao foi ajustado com fit()")