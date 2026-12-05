"""Pipeline de features para treinamento/inferencia (esqueleto inicial)."""

from __future__ import annotations

import pandas as pd


class FeaturePipeline:
    """Pipeline com padrao fit/transform sem vazamento de dados."""

    def __init__(self) -> None:
        self._is_fitted = False

    def fit(self, _df: pd.DataFrame) -> "FeaturePipeline":
        """Aprende parametros de transformacao."""
        self._is_fitted = True
        return self

    def transform(self, _df: pd.DataFrame) -> pd.DataFrame:
        """Aplica transformacoes aprendidas em fit."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline nao ajustado")
        raise NotImplementedError("Implementacao pendente")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Atalho de fit seguido de transform."""
        return self.fit(df).transform(df)