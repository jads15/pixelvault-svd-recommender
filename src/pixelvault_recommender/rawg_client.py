"""Cliente de ingestao RAWG com cache local e geracao de ratings sinteticos."""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from .exceptions import RAWGClientError

RAWG_BASE_URL = "https://api.rawg.io/api"


class RAWGClient:
    """Cliente para ingestao e cache de metadados da RAWG API.

    Attributes:
        user_to_idx: Mapeamento de user_id para indice de matriz.
        idx_to_user: Mapeamento inverso de indice para user_id.
        game_to_idx: Mapeamento de game_id para indice de matriz.
        idx_to_game: Mapeamento inverso de indice para game_id.
    """

    CATALOG_COLUMNS = [
        "id",
        "title",
        "rating",
        "ratings_count",
        "metacritic",
        "background_image",
        "genres",
        "platforms",
    ]

    def __init__(self, data_dir: str = "data", timeout_seconds: int = 20) -> None:
        """Inicializa cliente e sessao HTTP.

        Args:
            data_dir: Diretorio para cache local.
            timeout_seconds: Timeout por requisicao HTTP.
        """
        load_dotenv()
        self.api_key = os.getenv("RAWG_API_KEY", "").strip()
        self.timeout_seconds = timeout_seconds
        self.base_url = RAWG_BASE_URL
        self.session = requests.Session()

        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.games_cache_path = self.data_dir / "games_catalog.csv"
        self.ratings_cache_path = self.data_dir / "user_ratings.csv"

        self.user_to_idx: dict[int, int] = {}
        self.idx_to_user: dict[int, int] = {}
        self.game_to_idx: dict[int, int] = {}
        self.idx_to_game: dict[int, int] = {}

    def _request_json(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise RAWGClientError(
                "RAWG_API_KEY nao definida e cache local indisponivel para esta operacao"
            )

        query = dict(params or {})
        query["key"] = self.api_key
        url = f"{self.base_url}{endpoint}"

        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = self.session.get(url, params=query, timeout=self.timeout_seconds)
                if response.status_code == 429:
                    time.sleep(0.25 * (2**attempt))
                    continue
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(0.25 * (2**attempt))

        raise RAWGClientError(f"Falha ao consultar RAWG endpoint={endpoint}: {last_error}")

    @classmethod
    def _normalize_game_payload(cls, game: dict[str, Any]) -> dict[str, Any]:
        genres = ",".join(g.get("name", "") for g in game.get("genres", []) if g.get("name"))
        platforms = ",".join(
            p.get("platform", {}).get("name", "")
            for p in game.get("platforms", [])
            if p.get("platform", {}).get("name")
        )
        return {
            "id": int(game.get("id", 0)),
            "title": str(game.get("name", "")),
            "rating": float(game.get("rating") or 0.0),
            "ratings_count": int(game.get("ratings_count") or 0),
            "metacritic": int(game.get("metacritic") or 0),
            "background_image": str(game.get("background_image") or ""),
            "genres": genres,
            "platforms": platforms,
        }

    def iter_games(
        self,
        page_size: int = 40,
        max_pages: int = 25,
        force_refresh: bool = False,
    ) -> Generator[dict[str, Any], None, None]:
        """Itera catalogo de jogos normalizados.

        Usa cache local quando disponivel; caso contrario, pagina em /games
        e enriquece via /games/{id}.
        """
        if self.games_cache_path.exists() and not force_refresh:
            df = pd.read_csv(self.games_cache_path)
            for row in df.to_dict(orient="records"):
                yield row
            return

        page = 1
        pages_consumed = 0
        while pages_consumed < max_pages:
            payload = self._request_json("/games", params={"page": page, "page_size": page_size})
            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                game_id = int(item.get("id", 0))
                detail = self._request_json(f"/games/{game_id}")
                normalized = self._normalize_game_payload(detail)
                if normalized["id"] > 0:
                    yield normalized

            page += 1
            pages_consumed += 1

    def get_games_catalog(
        self,
        page_size: int = 40,
        max_pages: int = 25,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Retorna catalogo de jogos via cache local ou API RAWG."""
        games = list(self.iter_games(page_size=page_size, max_pages=max_pages, force_refresh=force_refresh))
        if not games:
            if self.games_cache_path.exists():
                return pd.read_csv(self.games_cache_path)
            raise RAWGClientError(
                "Nao foi possivel obter catalogo de jogos; defina RAWG_API_KEY ou forneca cache"
            )

        df = pd.DataFrame(games)
        for column in self.CATALOG_COLUMNS:
            if column not in df.columns:
                df[column] = "" if column in {"title", "genres", "platforms", "background_image"} else 0
        df = df[self.CATALOG_COLUMNS].drop_duplicates(subset=["id"]).reset_index(drop=True)
        df.to_csv(self.games_cache_path, index=False)
        return df

    def get_user_ratings(
        self,
        seed: int = 42,
        n_users: int = 250,
        min_games_per_user: int = 8,
        max_games_per_user: int = 35,
        force_regenerate: bool = False,
    ) -> pd.DataFrame:
        """Retorna ratings de usuarios, gerando dados sinteticos se necessario."""
        if self.ratings_cache_path.exists() and not force_regenerate:
            return pd.read_csv(self.ratings_cache_path)

        catalog = self.get_games_catalog()
        if catalog.empty:
            raise RAWGClientError("Catalogo vazio; nao e possivel gerar ratings sinteticos")

        rng = np.random.default_rng(seed)
        game_ids = catalog["id"].astype(int).to_numpy()
        popularity = catalog["ratings_count"].astype(np.float64).to_numpy() + 1.0
        pop_by_game = {int(game_id): float(popularity[idx]) for idx, game_id in enumerate(game_ids)}
        probs = popularity / popularity.sum()

        records: list[dict[str, float | int]] = []
        timestamp = int(time.time())
        for user_id in range(1, n_users + 1):
            n_games = int(rng.integers(min_games_per_user, max_games_per_user + 1))
            chosen = rng.choice(game_ids, size=min(n_games, game_ids.size), replace=False, p=probs)
            user_bias = float(rng.normal(loc=0.0, scale=0.45))

            for game_id in chosen:
                pop_factor = float(np.log1p(pop_by_game[int(game_id)]) / np.log1p(popularity.max()))
                noise = float(rng.normal(loc=0.0, scale=0.7))
                rating = 2.8 + user_bias + 1.3 * pop_factor + noise
                rating = float(np.clip(np.round(rating * 2.0) / 2.0, 0.5, 5.0))
                timestamp += int(rng.integers(10, 300))
                records.append(
                    {
                        "user_id": int(user_id),
                        "game_id": int(game_id),
                        "rating": rating,
                        "timestamp": int(timestamp),
                    }
                )

        ratings = pd.DataFrame.from_records(records)
        ratings.to_csv(self.ratings_cache_path, index=False)
        return ratings

    def build_index_mappings(self, ratings_df: pd.DataFrame) -> None:
        """Constroi mapeamentos bidirecionais de usuarios e jogos."""
        if not {"user_id", "game_id"}.issubset(ratings_df.columns):
            raise RAWGClientError("ratings_df deve conter user_id e game_id")

        users = sorted(ratings_df["user_id"].astype(int).unique().tolist())
        games = sorted(ratings_df["game_id"].astype(int).unique().tolist())

        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(users)}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}
        self.game_to_idx = {game_id: idx for idx, game_id in enumerate(games)}
        self.idx_to_game = {idx: game_id for game_id, idx in self.game_to_idx.items()}

    def export_csv(self, output_path: str) -> None:
        """Exporta catalogo de jogos para caminho CSV informado."""
        df = self.get_games_catalog()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)