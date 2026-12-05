"""Hierarquia de excecoes do projeto PixelVault."""


class PixelVaultError(Exception):
    """Excecao base para erros de dominio do projeto."""


class RAWGClientError(PixelVaultError):
    """Erro de cliente RAWG (rede, rate limit ou credencial)."""


class PreprocessingError(PixelVaultError):
    """Erro de schema, colunas ausentes ou matriz invalida."""


class ModelNotFittedError(PixelVaultError):
    """Erro ao usar o modelo antes do fit."""