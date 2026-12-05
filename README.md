# PixelVault SVD Recommender

Autor: Joao Antonio dos Santos da Silva  
Repositorio: git@github.com:jads15/pixelvault-svd-recommender.git

Motor de recomendacao de jogos baseado em Decomposicao em Valores Singulares (SVD) truncada, aplicado sobre metadados da RAWG API, com foco em validacao espectral e consistencia semantica.

## 1. Objetivo Tecnico

O projeto implementa um pipeline completo para:

1. Coletar e higienizar dados de jogos da RAWG API.
2. Construir matriz de features numericas e multirrrotulo (generos/tags).
3. Projetar itens em um espaco latente com SVD truncado.
4. Gerar recomendacoes por similaridade e por perfil de usuario.
5. Medir qualidade com metricas espectrais e de diversidade.
6. Expor funcionalidades via API REST em FastAPI.

## 2. Arquitetura

Estrutura principal:

- src/pixelvault_recommender/__init__.py
- src/pixelvault_recommender/exceptions.py
- src/pixelvault_recommender/rawg_client.py
- src/pixelvault_recommender/preprocessing.py
- src/pixelvault_recommender/recommender.py
- src/pixelvault_recommender/metrics.py
- src/pixelvault_recommender/api.py

Componentes:

1. RAWGClient: ingestao paginada com retries e exportacao CSV.
2. FeaturePipeline: fit/transform sem vazamento e padronizacao Z-Score.
3. SVDRecommender: fatoracao, embeddings L2-normalizados e recomendacao.
4. Metrics: variancia explicada, erro de Frobenius, overlap semantico e long-tail.
5. API FastAPI: ciclo de vida por lifespan, dependencia e handlers de excecao.

## 3. Modelo Matematico

Seja X a matriz item-feature. A fatoracao SVD:

X = U Sigma V^T

Na versao truncada para k componentes:

X_k = U_k Sigma_k V_k^T

Variancia explicada acumulada:

E(k) = (sum_{i=1..k} sigma_i^2) / (sum_{i=1..r} sigma_i^2)

Erro relativo de Frobenius:

||X - X_k||_F / ||X||_F = sqrt(1 - E(k))

Medidas semanticas adicionais:

1. Overlap@K: sobreposicao de generos/tags entre referencia e recomendados.
2. Long-Tail Diversity: proporcao de recomendacoes fora do Top-20 por popularidade.

## 4. Hierarquia de Excecoes

As excecoes customizadas do dominio estao em src/pixelvault_recommender/exceptions.py:

- PixelVaultError: classe base.
- RAWGClientError: erros de rede, limite de taxa e credencial.
- PreprocessingError: schema invalido, colunas ausentes e matriz vazia.
- ModelNotFittedError: inferencia/persistencia sem fit previo.

## 5. Requisitos

- Python 3.11+
- Chave RAWG em variavel de ambiente RAWG_API_KEY

## 6. Instalacao

1. Criar e ativar ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Configurar ambiente:

```bash
cp .env.example .env
# editar .env e preencher RAWG_API_KEY
```

## 7. Execucao da API

Subir servidor de desenvolvimento:

```bash
uvicorn pixelvault_recommender.api:create_app --factory --reload --app-dir src
```

Base URL local: http://127.0.0.1:8000

## 8. Exemplos de Requisicoes curl

Healthcheck:

```bash
curl -sS http://127.0.0.1:8000/health
```

Exemplo de endpoint de recomendacao por item (contrato proposto):

```bash
curl -sS "http://127.0.0.1:8000/v1/recommendations/similar?item_id=3498&top_k=10"
```

Exemplo de recomendacao por perfil (contrato proposto):

```bash
curl -sS -X POST "http://127.0.0.1:8000/v1/recommendations/profile" \
  -H "Content-Type: application/json" \
  -d '{"liked_item_ids":[3498,4200,5679],"top_k":10}'
```

Exemplo de ingestao RAWG (contrato proposto):

```bash
curl -sS -X POST "http://127.0.0.1:8000/v1/ingestion/rawg" \
  -H "Content-Type: application/json" \
  -d '{"page_size":40,"max_pages":25}'
```

## 9. Qualidade e Testes

Executar testes:

```bash
pytest -q
```

Coberturas minimas recomendadas:

1. Ortogonalidade de vetores singulares.
2. Simetria de similaridade de cosseno.
3. Tratamento de NaN no pipeline.
4. Cenarios de cold start.
5. Disparo das excecoes customizadas.

## 10. Proximos Passos

1. Implementar integracao completa com RAWGClient (retry exponencial + paginacao).
2. Finalizar FeaturePipeline com codificacao multirrrotulo generos/tags.
3. Implementar persistencia de artefatos npz e carga robusta no SVDRecommender.
4. Adicionar handlers de excecao e schemas Pydantic v2 na API.
5. Criar notebook de avaliacao para k em {2, 5, 10, 20, 40}.
