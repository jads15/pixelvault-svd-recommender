from pathlib import Path
from fastapi.responses import FileResponse
"""API REST FastAPI para recomendacoes colaborativas via SVD."""


from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .exceptions import (
    ModelNotFittedError,
    PixelVaultError,
    PreprocessingError,
    RAWGClientError,
)
from .rawg_client import RAWGClient
from .recommender import SVDRecommender
from .preprocessing import InteractionPreprocessor


@dataclass(slots=True)
class AppState:
    """Estado em memoria carregado no lifespan da API."""

    model: SVDRecommender
    games_df: pd.DataFrame
    ratings_df: pd.DataFrame


class GameOut(BaseModel):
    """Representa jogo retornado no endpoint de catalogo."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    rating: float
    metacritic: int
    background_image: str


class SimilarOut(BaseModel):
    """Representa jogo similar com score de cosseno."""

    game_id: int
    cosine_similarity: float


class RecommendationOut(BaseModel):
    """Representa recomendacao para usuario com metadados."""

    game_id: int
    predicted_rating: float
    title: str
    rating: float
    metacritic: int
    background_image: str


class HealthOut(BaseModel):
    """Representa payload do healthcheck."""

    status: str
    dimensions: str
    sparsity_rate: float
    active_k: int
    explained_variance: float


def _build_model_and_data(data_dir: str = "data") -> AppState:
    """Monta estado de dados/modelo para a API."""
    client = RAWGClient(data_dir=data_dir)
    games_df = client.get_games_catalog()
    ratings_df = client.get_user_ratings()

    preprocessor = InteractionPreprocessor(min_user_interactions=2)
    transformed = preprocessor.fit_transform(ratings_df)

    artifacts_path = Path(data_dir) / "svd_artifacts.npz"
    if artifacts_path.exists():
        model = SVDRecommender.load_artifacts(str(artifacts_path))
    else:
        model = SVDRecommender(k=20)
        model.fit(
            r_centered=transformed.matrix_centered,
            user_means=transformed.user_means,
            mask_observed=transformed.mask_observed,
            user_ids=transformed.user_ids,
            game_ids=transformed.game_ids,
        )
        model.save_artifacts(str(artifacts_path))
    return AppState(model=model, games_df=games_df, ratings_df=ratings_df)


def _get_state(app: FastAPI) -> AppState:
    state = getattr(app.state, "pixelvault_state", None)
    if state is None:
        raise HTTPException(status_code=503, detail="Estado da aplicacao nao carregado")
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega estado global uma unica vez no startup."""
    app.state.pixelvault_state = _build_model_and_data()
    yield
    app.state.pixelvault_state = None



def _enrich_items(items, catalog_df):
    if catalog_df is None or not items:
        return items
    lookup = catalog_df.set_index("id").to_dict(orient="index")
    enriched = []
    for item in items:
        data = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        gid = data.get("game_id") or data.get("id")
        if gid in lookup:
            meta = lookup[gid]
            data.update({
                "id": gid,
                "title": meta.get("title"),
                "rating": meta.get("rating"),
                "metacritic": meta.get("metacritic"),
                "background_image": meta.get("background_image"),
                "genres": meta.get("genres"),
                "platforms": meta.get("platforms"),
            })
        enriched.append(data)
    return enriched


import json
import pandas as _pd
from starlette.responses import Response as _StarletteResponse

_CATALOG_CACHE = None

def _get_catalog_lookup():
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        p = Path(__file__).resolve().parents[2] / "data" / "games_catalog.csv"
        if p.exists():
            df_cat = _pd.read_csv(p).where(_pd.notnull(_pd.read_csv(p)), None)
            _CATALOG_CACHE = df_cat.set_index("id").to_dict(orient="index")
        else:
            _CATALOG_CACHE = {}
    return _CATALOG_CACHE

def create_app() -> FastAPI:
    """Fabrica de aplicacao FastAPI com contratos REST do projeto."""
    app = FastAPI(title="PixelVault SVD Recommender", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RAWGClientError)
    async def _rawg_handler(_request, exc: RAWGClientError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(PreprocessingError)
    async def _preproc_handler(_request, exc: PreprocessingError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ModelNotFittedError)
    async def _model_handler(_request, exc: ModelNotFittedError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(PixelVaultError)
    async def _domain_handler(_request, exc: PixelVaultError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    def get_state_dep() -> AppState:
        return _get_state(app)

    StateDep = Annotated[AppState, Depends(get_state_dep)]

    @app.get("/games", response_model=list[GameOut])
    async def list_games(
        state: StateDep,
        platform: str | None = Query(default=None),
        genre: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=200),
    ) -> list[GameOut]:
        df = state.games_df.copy()
        if platform:
            platform_l = platform.lower()
            df = df[df["platforms"].fillna("").str.lower().str.contains(platform_l, regex=False)]
        if genre:
            genre_l = genre.lower()
            df = df[df["genres"].fillna("").str.lower().str.contains(genre_l, regex=False)]
        df = df.head(limit)
        return [
            GameOut(
                id=int(row["id"]),
                title=str(row["title"]),
                rating=float(row["rating"]),
                metacritic=int(row["metacritic"]),
                background_image=str(row["background_image"]),
            )
            for _, row in df.iterrows()
        ]

    @app.get("/recommend/similar/{game_id}", response_model=list[SimilarOut])
    async def recommend_similar(
        game_id: int,
        state: StateDep,
        top_n: int = Query(default=5, ge=1, le=50),
        min_sim: float = Query(default=0.0, ge=-1.0, le=1.0),
    ) -> list[SimilarOut]:
        if game_id not in state.model.game_to_idx:
            raise HTTPException(status_code=404, detail=f"game_id={game_id} nao encontrado")
        sims = state.model.similar_items(game_id=game_id, top_n=top_n, min_sim=min_sim)
        return [SimilarOut(game_id=item.game_id, cosine_similarity=item.cosine_similarity) for item in sims]

    @app.get("/recommend/user/{user_id}", response_model=list[RecommendationOut])
    async def recommend_user(
        user_id: int,
        state: StateDep,
        top_n: int = Query(default=5, ge=1, le=50),
        exclude_played: bool = Query(default=True),
    ) -> list[RecommendationOut]:
        if user_id not in state.model.user_to_idx:
            raise HTTPException(
                status_code=404,
                detail=f"user_id={user_id} nao encontrado (cold start sem fallback configurado)",
            )

        recs = state.model.recommend_for_user(
            user_id=user_id,
            top_n=top_n,
            exclude_played=exclude_played,
        )
        games_idx = state.games_df.set_index("id")

        output: list[RecommendationOut] = []
        for rec in recs:
            if rec.game_id in games_idx.index:
                row = games_idx.loc[rec.game_id]
                output.append(
                    RecommendationOut(
                        game_id=rec.game_id,
                        predicted_rating=float(rec.predicted_rating),
                        title=str(row["title"]),
                        rating=float(row["rating"]),
                        metacritic=int(row["metacritic"]),
                        background_image=str(row["background_image"]),
                    )
                )
        return output

    @app.get("/health", response_model=HealthOut)
    async def health(state: StateDep) -> HealthOut:
        mask = state.model.mask_observed_
        if mask is None:
            raise HTTPException(status_code=503, detail="Mascara de observacao indisponivel")
        m, n = mask.shape
        sparsity = float(1.0 - (np.count_nonzero(mask) / (m * n)))
        return HealthOut(
            status="ok",
            dimensions=f"{m}x{n}",
            sparsity_rate=sparsity,
            active_k=int(state.model.s_k_.shape[0] if state.model.s_k_ is not None else state.model.k),
            explained_variance=float(state.model.explained_variance),
        )

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(Path(__file__).resolve().parents[2] / "index.html")

    @app.middleware("http")
    async def enrich_recommendations_middleware(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/recommend/") and response.status_code == 200:
            body = b""
            async for chunk in response.body_iterator:
                body += chunk
            try:
                payload = json.loads(body.decode("utf-8"))
                if isinstance(payload, list):
                    lookup = _get_catalog_lookup()
                    for item in payload:
                        if isinstance(item, dict):
                            gid = item.get("game_id") or item.get("id")
                            if gid in lookup:
                                meta = lookup[gid]
                                item.setdefault("id", gid)
                                item["title"] = meta.get("title")
                                item["rating"] = meta.get("rating")
                                item["metacritic"] = meta.get("metacritic")
                                item["background_image"] = meta.get("background_image")
                                item["genres"] = meta.get("genres")
                                item["platforms"] = meta.get("platforms")
                    headers = dict(response.headers)
                    headers.pop("content-length", None)
                    return _StarletteResponse(
                        content=json.dumps(payload, ensure_ascii=False),
                        status_code=response.status_code,
                        headers=headers,
                        media_type="application/json",
                    )
            except Exception:
                pass
            headers = dict(response.headers)
            headers.pop("content-length", None)
            return _StarletteResponse(content=body, status_code=response.status_code, headers=headers, media_type=response.media_type)
        return response

    return app