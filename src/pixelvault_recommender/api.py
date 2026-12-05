"""API REST FastAPI para o ecossistema PixelVault (esqueleto inicial)."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Hook de ciclo de vida para carregar/liberar recursos globais."""
    yield


def create_app() -> FastAPI:
    """Fabrica de aplicacao FastAPI."""
    app = FastAPI(title="PixelVault SVD Recommender", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app