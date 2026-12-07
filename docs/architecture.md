# Arquitetura para Produção

## Visão Geral

O diagrama abaixo representa a arquitetura proposta para operar o modelo de previsão de demanda em produção:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FONTES DE DADOS                              │
│  Vending Machine API / CSV export → Cloud Storage (S3 / GCS)       │
└────────────────────────────┬────────────────────────────────────────┘
                             │ Ingestão diária (batch)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     CAMADA DE PROCESSAMENTO                         │
│  Apache Airflow (orquestração de pipelines)                         │
│  ┌─────────────┐   ┌──────────────────┐   ┌────────────────────┐  │
│  │  Ingestão   │──▶│  Transformação   │──▶│ Feature Engineering │  │
│  │  (extract)  │   │  (preprocessing) │   │  (lags D-1,7,14 +   │  │
│  └─────────────┘   │  validação schema)  │   │   calendário)        │  │
│                       └──────────────────┘   └─────────┬──────────┘  │
└──────────────────────────────────────────────────────────│─────────────┘
                                                       │
                             ┌─────────────────────────▼──────────────┐
                             │         CAMADA DE MODELAGEM             │
                             │  MLflow (tracking + model registry)     │
                             │  ┌───────────┐    ┌─────────────────┐  │
                             │  │  Prophet  │    │    XGBoost      │  │
                             │  │ (1 modelo │    │ (1 modelo global│  │
                             │  │  por SKU)  │    │  com dummies)   │  │
                             │  └───────────┘    └─────────────────┘  │
                             │  Produção: Prophet (principal)          │
                             │  XGBoost: sanity check + feature import.│
                             └─────────────────┬──────────────────────┘
                                               │
                        ┌──────────────────────▼─────────────────────┐
                        │            CAMADA DE SERVIÇO                │
                        │  FastAPI (REST endpoint de previsão)        │
                        │  /predict?product=Latte&horizon=30d         │
                        └──────────────────────┬─────────────────────┘
                                               │
              ┌────────────────────────────────▼──────────────────┐
              │               CONSUMIDORES                        │
              │  Dashboard BI (Metabase / Power BI)               │
              │  Alertas Slack/e-mail (demanda acima do limiar)   │
              │  ERP / Sistema de Estoque (via webhook)           │
              └───────────────────────────────────────────────────┘
```

## Componentes

### 1. Ingestão
- **Trigger**: Job diário às 01h00 (ou near-realtime via webhook da máquina)
- **Destino**: Data Lake no S3/GCS em formato Parquet particionado por data
- **Ferramenta**: Airflow DAG com operador `S3Hook` ou `BigQueryInsertJobOperator`

### 2. Transformação
- Validação de schema com **Pydantic** ou **Great Expectations**
- Limpeza: tratamento de nulos, deduplicação, normalização de nomes
- Agregação diária por produto (quantidade e receita)

### 3. Feature Engineering
- Lags: D-1, D-7, D-14 (baseados na sazonalidade semanal confirmada pela EDA)
- Rolling statistics: média e desvio padrão móveis nos últimos 7 e 14 dias
- Features de calendário: dia da semana, semana do ano, mês, flag fim de semana

### 4. Treinamento e Registro
- **MLflow** rastreia experimentos, hiperparâmetros e métricas
- Modelos versionados no **Model Registry**
- Prophet (principal) e XGBoost (sanity check + feature importance) registrados separadamente
- Retreino automático via trigger de performance (ver seção abaixo)

### 5. Serving
- **FastAPI** expõe endpoint REST
- Deployment containerizado no **Cloud Run** ou **ECS** (auto-scaling)
- SLA: p95 latência < 200ms

### 6. Observabilidade
- **Prometheus + Grafana**: métricas de latência e throughput da API
- **Evidently AI**: monitoramento de data drift nas features de entrada
- Alertas no Slack quando RW-WAPE supera o limiar configurado por classe

## Decisões de Arquitetura

| Decisão | Escolha | Justificativa |
|---|---|---|
| Orquestração | Airflow | Padrão de mercado, fácil retryability e visibilidade de DAGs |
| Experiment tracking | MLflow | Open-source, integra com qualquer framework |
| Serving | FastAPI | Leve, assíncrono, geração automática de documentação OpenAPI |
| Containerização | Docker + Cloud Run | Portabilidade e auto-scaling sem servidor fixo |
| Feature store | Feast (futuro) | Reutilização de features entre modelos |

## Estratégia de Retreino

### Trigger por calendário
Retreino semanal com janela deslizante (adiciona a semana mais recente, descarta a mais antiga).

### Trigger por performance — métrica: RW-WAPE

A métrica de disparo é o **WAPE ponderado por receita (RW-WAPE)**, não o MAPE.

**Por quê não MAPE:**
MAPE → ∞ quando o valor real é zero. Espresso e Cortado têm múltiplos dias
com 0 vendas — um único desses dias gera alarme falso mesmo com modelo perfeito.

**Fórmula RW-WAPE:**
```
RW-WAPE = Σ(receita_i × |real_i - pred_i|) / Σ(receita_i × real_i)
```

O peso de cada produto é sua receita. Com Latte + Americano with Milk
representando ~45% da receita, um alarme falso em Espresso (0,24% da receita)
tem impacto desprezível no indicador global.

**Limiares sugeridos por classe ABC:**

| Classe | Produtos | Limiar RW-WAPE | Ação |
|--------|----------|---------------|-------|
| A | Latte, Americano w/ Milk, Cappuccino, Americano | > 20% | Retreino automático |
| B/C | Hot Chocolate, Cocoa, Cortado, Espresso | MAE absoluto > 2 un./dia | Alerta para revisão manual |

### Shadow mode
Novo modelo treinado roda em paralelo por 7 dias antes de substituir o atual em produção.
Promoção automática somente se RW-WAPE do candidato < RW-WAPE do modelo em produção.
