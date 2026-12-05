"""Pre-processamento de interacoes para filtragem colaborativa.

Este modulo implementa o saneamento de ratings, deduplicacao por
par (user_id, game_id), poda k-core minima e centralizacao por usuario.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .exceptions import PreprocessingError


@dataclass(slots=True)
class PreprocessedInteractions:
    """Estrutura de saida do pre-processamento.

    Attributes:
        matrix_centered: Matriz centrada por usuario com zeros nas posicoes
            nao observadas.
        matrix_raw: Matriz original (com NaN nas ausencias), alinhada aos
            mapeamentos do treino.
        mask_observed: Mascara booleana das posicoes observadas.
        user_means: Vetor coluna com medias por usuario do treino.
        user_ids: IDs de usuario na ordem das linhas.
        game_ids: IDs de jogo na ordem das colunas.
    """

    matrix_centered: np.ndarray
    matrix_raw: np.ndarray
    mask_observed: np.ndarray
    user_means: np.ndarray
    user_ids: list[int]
    game_ids: list[int]


class InteractionPreprocessor:
    """Pipeline de interacoes com padrao fit/transform sem vazamento.

    O fit aprende o espaco de treino (usuarios/jogos validos e medias
    por usuario). O transform aplica o mesmo espaco para novos dados,
    sem recomputar parametros do treino.
    """

    def __init__(self, min_user_interactions: int = 2) -> None:
        """Inicializa o pre-processador.

        Args:
            min_user_interactions: Minimo de avaliacoes por usuario para
                permanecer no conjunto apos poda k-core.
        """
        if min_user_interactions < 1:
            raise PreprocessingError("min_user_interactions deve ser >= 1")
        self.min_user_interactions = min_user_interactions
        self._is_fitted = False
        self.user_to_idx: dict[int, int] = {}
        self.idx_to_user: dict[int, int] = {}
        self.game_to_idx: dict[int, int] = {}
        self.idx_to_game: dict[int, int] = {}
        self._user_means: np.ndarray | None = None

    @staticmethod
    def _validate_columns(df: pd.DataFrame) -> None:
        required = {"user_id", "game_id", "rating"}
        missing = required.difference(df.columns)
        if missing:
            raise PreprocessingError(
                f"Colunas obrigatorias ausentes: {sorted(missing)}"
            )

    @staticmethod
    def _sanitize_ratings(df: pd.DataFrame) -> pd.DataFrame:
        clean = df.copy()
        clean["rating"] = pd.to_numeric(clean["rating"], errors="coerce").astype(np.float64)
        clean["rating"] = clean["rating"].replace([np.inf, -np.inf], np.nan)
        clean = clean.dropna(subset=["user_id", "game_id", "rating"])
        if clean.empty:
            raise PreprocessingError("Nao ha interacoes validas apos saneamento")
        return clean

    @staticmethod
    def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
        # Se houver timestamp, mantem registro mais recente. Caso contrario, media.
        if "timestamp" in df.columns:
            dedup = (
                df.sort_values("timestamp")
                .drop_duplicates(subset=["user_id", "game_id"], keep="last")
                .reset_index(drop=True)
            )
        else:
            dedup = (
                df.groupby(["user_id", "game_id"], as_index=False, sort=False)["rating"]
                .mean()
                .reset_index(drop=True)
            )
        return dedup

    def _apply_k_core(self, df: pd.DataFrame) -> pd.DataFrame:
        user_counts = df.groupby("user_id")["game_id"].transform("count")
        pruned = df[user_counts >= self.min_user_interactions].copy()
        if pruned.empty:
            raise PreprocessingError(
                "A poda k-core removeu todas as interacoes (usuarios < minimo)"
            )
        return pruned

    @staticmethod
    def _validate_domain(df: pd.DataFrame) -> None:
        if ((df["rating"] < 0.5) | (df["rating"] > 5.0)).any():
            raise PreprocessingError("Ratings fora do intervalo permitido [0.5, 5.0]")

    def _build_train_space(self, df: pd.DataFrame) -> None:
        user_ids = sorted(df["user_id"].astype(int).unique().tolist())
        game_ids = sorted(df["game_id"].astype(int).unique().tolist())
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}
        self.game_to_idx = {game_id: idx for idx, game_id in enumerate(game_ids)}
        self.idx_to_game = {idx: game_id for game_id, idx in self.game_to_idx.items()}

    def _to_matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        m = len(self.user_to_idx)
        n = len(self.game_to_idx)
        if m == 0 or n == 0:
            raise PreprocessingError("Espaco de treino vazio (usuarios/jogos)")

        matrix = np.full((m, n), np.nan, dtype=np.float64)
        for row in df.itertuples(index=False):
            user_id = int(row.user_id)
            game_id = int(row.game_id)
            if user_id in self.user_to_idx and game_id in self.game_to_idx:
                matrix[self.user_to_idx[user_id], self.game_to_idx[game_id]] = float(row.rating)
        mask = ~np.isnan(matrix)
        return matrix, mask

    def fit(self, df: pd.DataFrame) -> "InteractionPreprocessor":
        """Aprende parametros do treino (espaco e medias por usuario).

        Args:
            df: DataFrame com colunas user_id, game_id e rating.

        Returns:
            Instancia ajustada.
        """
        self._validate_columns(df)
        clean = self._sanitize_ratings(df)
        dedup = self._deduplicate(clean)
        pruned = self._apply_k_core(dedup)
        self._validate_domain(pruned)
        self._build_train_space(pruned)

        matrix, mask = self._to_matrix(pruned)
        user_means = np.nanmean(matrix, axis=1, keepdims=True)
        user_means = np.where(np.isnan(user_means), 0.0, user_means)
        self._user_means = user_means.astype(np.float64)

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> PreprocessedInteractions:
        """Transforma interacoes para o espaco de treino aprendido.

        Args:
            df: DataFrame com colunas user_id, game_id e rating.

        Returns:
            Estrutura com matriz crua, mascara e matriz centrada.
        """
        if not self._is_fitted:
            raise PreprocessingError("InteractionPreprocessor nao ajustado")
        if self._user_means is None:
            raise PreprocessingError("Medias de usuario ausentes; execute fit primeiro")

        self._validate_columns(df)
        clean = self._sanitize_ratings(df)
        dedup = self._deduplicate(clean)
        self._validate_domain(dedup)

        matrix_raw, mask_observed = self._to_matrix(dedup)
        centered = np.where(
            ~mask_observed,
            0.0,
            matrix_raw - self._user_means,
        )

        if np.isnan(centered).any():
            raise PreprocessingError("Centralizacao produziu NaN inesperado")

        return PreprocessedInteractions(
            matrix_centered=centered.astype(np.float64),
            matrix_raw=matrix_raw.astype(np.float64),
            mask_observed=mask_observed,
            user_means=self._user_means.astype(np.float64),
            user_ids=[self.idx_to_user[i] for i in range(len(self.idx_to_user))],
            game_ids=[self.idx_to_game[i] for i in range(len(self.idx_to_game))],
        )

    def fit_transform(self, df: pd.DataFrame) -> PreprocessedInteractions:
        """Atalho de fit seguido de transform.

        Args:
            df: Interacoes de treino.

        Returns:
            Estrutura pre-processada no espaco de treino.
        """
        return self.fit(df).transform(df)


FeaturePipeline = InteractionPreprocessor