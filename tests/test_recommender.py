"""Suite de testes para pipeline colaborativo baseado em SVD."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pixelvault_recommender.exceptions import ModelNotFittedError, PreprocessingError
from pixelvault_recommender.preprocessing import InteractionPreprocessor
from pixelvault_recommender.recommender import SVDRecommender


def _sample_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
            "game_id": [10, 11, 12, 10, 11, 13, 10, 12, 14, 13, 14],
            "rating": [4.5, 3.5, 4.0, 5.0, 2.5, 4.5, 3.0, 4.5, 4.0, 4.0, 5.0],
            "timestamp": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        }
    )


def _fitted_model() -> tuple[SVDRecommender, InteractionPreprocessor]:
    ratings = _sample_ratings()
    pre = InteractionPreprocessor(min_user_interactions=2)
    transformed = pre.fit_transform(ratings)
    model = SVDRecommender(k=3)
    model.fit(
        r_centered=transformed.matrix_centered,
        user_means=transformed.user_means,
        mask_observed=transformed.mask_observed,
        user_ids=transformed.user_ids,
        game_ids=transformed.game_ids,
    )
    return model, pre


def test_orthogonality_of_singular_vectors() -> None:
    """Valida ortogonalidade de U_k e V_k do SVD truncado."""
    model, _ = _fitted_model()
    assert model.U_k_ is not None
    assert model.Vt_k_ is not None

    uk = model.U_k_
    vk = model.Vt_k_.T

    i_uk = uk.T @ uk
    i_vk = vk.T @ vk

    assert np.allclose(i_uk, np.eye(i_uk.shape[0]), atol=1e-8)
    assert np.allclose(i_vk, np.eye(i_vk.shape[0]), atol=1e-8)


def test_cosine_similarity_symmetry_and_self_similarity() -> None:
    """Valida simetria sim(i,j)=sim(j,i) e diagonal sim(i,i)=1."""
    model, _ = _fitted_model()
    assert model.embeddings_norm_ is not None

    sim_matrix = model.embeddings_norm_.T @ model.embeddings_norm_
    assert np.allclose(sim_matrix, sim_matrix.T, atol=1e-10)
    assert np.allclose(np.diag(sim_matrix), np.ones(sim_matrix.shape[0]), atol=1e-10)


def test_preprocessor_handles_nan_and_inf() -> None:
    """Garante saneamento de NaN/Inf e ausencia de NaN apos centralizacao."""
    df = _sample_ratings()
    df.loc[0, "rating"] = np.inf
    df.loc[1, "rating"] = -np.inf
    df.loc[2, "rating"] = np.nan

    pre = InteractionPreprocessor(min_user_interactions=2)
    transformed = pre.fit_transform(df)

    assert transformed.matrix_centered.dtype == np.float64
    assert not np.isnan(transformed.matrix_centered).any()


def test_cold_start_user_returns_empty_and_no_500() -> None:
    """Em cold start, recomendador deve retornar lista vazia e nao explodir."""
    model, _ = _fitted_model()
    recs = model.recommend_for_user(user_id=999_999, top_n=5, exclude_played=True)
    assert recs == []


def test_model_not_fitted_exception() -> None:
    """Predicao sem fit deve disparar excecao customizada."""
    model = SVDRecommender(k=2)
    with pytest.raises(ModelNotFittedError):
        _ = model.similar_items(game_id=10)


def test_preprocessing_error_for_invalid_domain() -> None:
    """Rating fora do dominio [0.5, 5.0] deve falhar."""
    df = _sample_ratings()
    df.loc[0, "rating"] = 6.0
    pre = InteractionPreprocessor(min_user_interactions=2)
    with pytest.raises(PreprocessingError):
        _ = pre.fit_transform(df)