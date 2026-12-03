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
│  │  (extract)  │   │  (preprocessing) │   │   (lags, calendar)  │  │
│  └─────────────┘   └──────────────────┘   └─────────┬──────────┘  │
└──────────────────────────────────────────────────────│─────────────┘
                                                       │
                             ┌─────────────────────────▼──────────────┐
                             │         CAMADA DE MODELAGEM             │
                             │  MLflow (tracking + model registry)     │
                             │  ┌───────────┐    ┌─────────────────┐  │
                             │  │  Prophet  │    │    XGBoost      │  │
                             │  │ (por SKU) │    │ (lag features)  │  │
                             │  └─────┬─────┘    └───────┬─────────┘  │
                             │        └────────┬──────────┘            │
                             │             Ensemble                    │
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
- Lags: D-1, D-7, D-14, D-30
- Rolling statistics: média e desvio padrão nos últimos 7, 14, 30 dias
- Features de calendário: dia da semana, semana do mês, feriados

### 4. Treinamento e Registro
- **MLflow** rastreia experimentos, hiperparâmetros e métricas
- Modelos versionados no **Model Registry**
- Retreino automático: semanal (ou quando MAPE deriva > 10% da baseline)

### 5. Serving
- **FastAPI** expõe endpoint REST
- Deployment containerizado no **Cloud Run** ou **ECS** (auto-scaling)
- SLA: p95 latência < 200ms

### 6. Observabilidade
- **Prometheus + Grafana**: métricas de latência e throughput
- **Evidently AI**: monitoramento de data drift e degradação do modelo
- Alertas no Slack para MAPE acima do limiar configurado

## Decisões de Arquitetura

| Decisão | Escolha | Justificativa |
|---|---|---|
| Orquestração | Airflow | Padrão de mercado, fácil retryability e visibilidade de DAGs |
| Experiment tracking | MLflow | Open-source, integra com qualquer framework |
| Serving | FastAPI | Leve, assíncrono, geração automática de documentação OpenAPI |
| Containerização | Docker + Kubernetes | Portabilidade e auto-scaling |
| Feature store | Feast (futuro) | Reutilização de features entre modelos |

## Estratégia de Retreino

- **Trigger por calendário**: toda semana, re-treina com janela deslizante
- **Trigger por performance**: MAPE no conjunto de validação > threshold dispara alerta e retreino manual
- **Shadow mode**: novo modelo roda em paralelo antes de substituir o atual em produção
