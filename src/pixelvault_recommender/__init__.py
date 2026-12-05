"""PixelVault SVD Recommender package.

API publica do pacote para ingestao RAWG, pipeline de features, recomendacao
via SVD truncado e metricas de avaliacao.
"""

from .api import create_app
from .exceptions import (
    ModelNotFittedError,
    PixelVaultError,
    PreprocessingError,
    RAWGClientError,
)
from .metrics import (
    cumulative_explained_variance,
    explained_variance_curve,
    frobenius_relative_error,
    precision_at_k,
    recall_at_k,
    rmse,
)
from .preprocessing import FeaturePipeline, InteractionPreprocessor, PreprocessedInteractions
from .rawg_client import RAWGClient
from .recommender import SVDRecommender

__all__ = [
    "PixelVaultError",
    "RAWGClientError",
    "PreprocessingError",
    "ModelNotFittedError",
    "RAWGClient",
    "InteractionPreprocessor",
    "FeaturePipeline",
    "PreprocessedInteractions",
    "SVDRecommender",
    "rmse",
    "precision_at_k",
    "recall_at_k",
    "explained_variance_curve",
    "cumulative_explained_variance",
    "frobenius_relative_error",
    "create_app",
]

__version__ = "0.1.0"