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
    frobenius_relative_error,
    long_tail_diversity,
    overlap_at_k,
)
from .preprocessing import FeaturePipeline
from .rawg_client import RAWGClient
from .recommender import SVDRecommender

__all__ = [
    "PixelVaultError",
    "RAWGClientError",
    "PreprocessingError",
    "ModelNotFittedError",
    "RAWGClient",
    "FeaturePipeline",
    "SVDRecommender",
    "cumulative_explained_variance",
    "frobenius_relative_error",
    "overlap_at_k",
    "long_tail_diversity",
    "create_app",
]

__version__ = "0.1.0"