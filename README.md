# PixelVault SVD Recommender

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat-square&logo=fastapi&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Truncated%20SVD-013243?style=flat-square&logo=numpy&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

* **Autor:** João Antonio dos Santos da Silva  
* **Repositório:** `git@github.com:jads15/pixelvault-svd-recommender.git`

Projeto de recomendação colaborativa baseado em **SVD truncado** sobre interações usuário–jogo, com ingestão de metadados da RAWG, cache local, API REST em FastAPI e avaliação experimental reproduzível.

---

## Arquitetura

Camadas implementadas:

### 1. Ingestão e Cache
* `src/pixelvault_recommender/rawg_client.py`
* Cache em `data/games_catalog.csv` e `data/user_ratings.csv`
* Session HTTP com *backoff* exponencial (`0.25s`, `0.5s`, `1.0s`, `2.0s`)
* Gerador sintético determinístico de ratings (`seed` controlada)
* Mapeamentos bidirecionais `user_to_idx`, `idx_to_user`, `game_to_idx`, `idx_to_game`

### 2. Pré-processamento
* `src/pixelvault_recommender/preprocessing.py`
* Saneamento para `np.float64`
* Substituição de $\pm\infty$ por `NaN` e descarte de entradas inválidas
* Deduplicação por `(user_id, game_id)`
* Poda *k-core* mínima ($\ge 2$ avaliações por usuário)
* Centralização por usuário em $\Omega$

### 3. Motor Analítico
* `src/pixelvault_recommender/recommender.py`
* SVD truncado com `numpy.linalg.svd(..., full_matrices=False)`
* Predição com *clipping* no intervalo $[0.5, 5.0]$
* Embeddings de item com $\Sigma_k V_k^T$
* Similaridade de cosseno vetorizada

### 4. API de Serviço
* `src/pixelvault_recommender/api.py`
* Carregamento único via `lifespan`
* Endpoints de catálogo, similares, recomendação por usuário e *health check*
* Tratamento semântico de *cold start* sem erro `500`

### 5. Métricas
* `src/pixelvault_recommender/metrics.py`
* `rmse`, `precision_at_k`, `recall_at_k`, `explained_variance_curve`

---

## Formulação Matemática

**SVD da matriz centrada $R$:**

$$R = U \Sigma V^T$$

**Truncamento no posto $k$:**

$$R_k = U_k \Sigma_k V_k^T$$

**Predição do rating:**

$$\hat{r}_{u,j} = \mathrm{clip}\Big(\mu_u + (U_k \Sigma_k)_{u,:} \cdot (V_k^T)_{:,j},\; r_{\min},\; r_{\max}\Big)$$

**Variância explicada acumulada:**

$$E(k) = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2}$$

## Instalação

1. **Criar e ativar o ambiente virtual:**

```bash
python -m venv .venv
source .venv/bin/activate
```

*(No Windows, ative com `.venv\Scripts\activate`)*

2. **Instalar dependências:**

```bash
pip install -r requirements.txt
```

3. **Configurar chave da API (opcional quando o cache local já existe):**

```bash
cp .env.example .env
# Edite o arquivo .env e preencha RAWG_API_KEY
```