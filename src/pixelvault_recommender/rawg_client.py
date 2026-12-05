"""Cliente RAWG API (esqueleto inicial)."""

from __future__ import annotations

from collections.abc import Generator


class RAWGClient:
    """Cliente para ingestao de metadados de jogos da RAWG API."""

    def __init__(self) -> None:
        self._is_configured = False

    def iter_games(self) -> Generator[dict, None, None]:
        """Itera paginas e retorna jogos normalizados."""
        if not self._is_configured:
            return
        yield from ()

    def export_csv(self, _output_path: str) -> None:
        """Exporta dados brutos para CSV."""
        raise NotImplementedError("Implementacao pendente")