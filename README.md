# PixelVault SVD Recommender

Autor: Joao Antonio dos Santos da Silva  
Repositorio: git@github.com:jads15/pixelvault-svd-recommender.git

Projeto de recomendacao colaborativa baseado em SVD truncado sobre interacoes usuario-jogo, com ingestao de metadados da RAWG, cache local, API REST em FastAPI e avaliacao experimental reproduzivel.

## Arquitetura

Camadas implementadas:

1. Ingestao e cache:
- src/pixelvault_recommender/rawg_client.py
- Cache em data/games_catalog.csv e data/user_ratings.csv
- Session HTTP com backoff exponencial (0.25, 0.5, 1.0, 2.0s)
- Gerador sintetico deterministico de ratings (seed controlada)
- Mapeamentos bidirecionais user_to_idx, idx_to_user, game_to_idx, idx_to_game

2. Pre-processamento:
- src/pixelvault_recommender/preprocessing.py
- Saneamento para np.float64
- Substituicao de ±inf por NaN e descarte de entradas invalidas
- Deduplicacao por (user_id, game_id)
- Poda k-core minima (>=2 avaliacoes por usuario)
- Centralizacao por usuario em Omega

3. Motor analitico:
- src/pixelvault_recommender/recommender.py
- SVD truncado com numpy.linalg.svd(..., full_matrices=False)
- Predicao com clipping no intervalo [0.5, 5.0]
- Embeddings de item com Sigma_k * V_k^T
- Similaridade de cosseno vetorizada

4. API de servico:
- src/pixelvault_recommender/api.py
- Carregamento unico via lifespan
- Endpoints de catalogo, similares, recomendacao por usuario e health
- Tratamento semantico de cold start sem erro 500

5. Metricas:
- src/pixelvault_recommender/metrics.py
- rmse, precision_at_k, recall_at_k, explained_variance_curve

## Formulacao matematica

SVD da matriz centrada R:

R = U Sigma V^T

Truncamento no posto k:

R_k = U_k Sigma_k V_k^T

Predicao do rating:

r_hat(u,j) = clip(mu_u + (U_k Sigma_k)_{u,:} dot (V_k^T)_{:,j}, r_min, r_max)

Variancia explicada acumulada:

E(k) = (sum_{i=1..k} sigma_i^2) / (sum_{i=1..r} sigma_i^2)

## Instalacao

1. Criar ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Configurar chave (opcional quando cache local ja existe):

```bash
cp .env.example .env
# editar .env e preencher RAWG_API_KEY
```

## Executar API

```bash
uvicorn pixelvault_recommender.api:create_app --factory --app-dir src --reload
```

## Contratos REST

1. GET /games?platform=&genre=&limit=20
2. GET /recommend/similar/{game_id}?top_n=5&min_sim=0.0
3. GET /recommend/user/{user_id}?top_n=5&exclude_played=true
4. GET /health

### Exemplos curl

```bash
curl -sS "http://127.0.0.1:8000/games?limit=2"
```

Resposta JSON de exemplo:

```json
[
  {
    "id": 3498,
    "title": "Grand Theft Auto V",
    "rating": 4.47,
    "metacritic": 97,
    "background_image": "https://media.rawg.io/...jpg"
  },
  {
    "id": 3328,
    "title": "The Witcher 3: Wild Hunt",
    "rating": 4.66,
    "metacritic": 92,
    "background_image": "https://media.rawg.io/...jpg"
  }
]
```

```bash
curl -sS "http://127.0.0.1:8000/recommend/similar/3498?top_n=3&min_sim=0.2"
```

Resposta JSON de exemplo:

```json
[
  {"game_id": 3328, "cosine_similarity": 0.8121},
  {"game_id": 4200, "cosine_similarity": 0.7844},
  {"game_id": 5679, "cosine_similarity": 0.7410}
]
```

```bash
curl -sS "http://127.0.0.1:8000/recommend/user/12?top_n=3&exclude_played=true"
```

Resposta JSON de exemplo:

```json
[
  {
    "game_id": 5679,
    "predicted_rating": 4.92,
    "title": "The Elder Scrolls V: Skyrim",
    "rating": 4.42,
    "metacritic": 94,
    "background_image": "https://media.rawg.io/...jpg"
  }
]
```

```bash
curl -sS "http://127.0.0.1:8000/health"
```

Resposta JSON de exemplo:

```json
{
  "status": "ok",
  "dimensions": "250x180",
  "sparsity_rate": 0.92,
  "active_k": 20,
  "explained_variance": 0.71
}
```

## Avaliacao experimental

Notebook:
- notebooks/evaluation_svd.ipynb

Comparacao para k em {2, 5, 10, 20}:

| k  | RMSE (test) | Precision@5 | Recall@5 | Explained Variance |
|----|-------------|-------------|----------|--------------------|
| 2  | a medir     | a medir     | a medir  | a medir            |
| 5  | a medir     | a medir     | a medir  | a medir            |
| 10 | a medir     | a medir     | a medir  | a medir            |
| 20 | a medir     | a medir     | a medir  | a medir            |

## Testes

```bash
pytest -v
```

Cobertura validada na suite:

1. Ortogonalidade U_k^T U_k ~= I_k e V_k^T V_k ~= I_k
2. Simetria de cosseno e diagonal igual a 1
3. Resiliencia a NaN e Inf no pre-processamento
4. Cold start sem excecao 500
5. Excecoes customizadas de dominio
