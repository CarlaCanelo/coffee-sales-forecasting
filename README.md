# ☕ Coffee Sales Forecasting

> **Desafio Técnico — Cientista de Dados Sênior**  
> Previsão de demanda mensal por produto para suporte a planejamento de produção e estratégia de marketing.

---

## 📌 Problema de Negócio

Uma máquina de venda automatizada de café registra cada transação com data, produto e valor. O time de operações precisa saber **quais produtos terão maior demanda no próximo mês** para:

- Ajustar o estoque e reabastecimento (produção/supply)
- Priorizar campanhas de marketing nos produtos com maior potencial
- Reduzir desperdício de insumos de baixa rotatividade

---

## 🗂️ Estrutura do Repositório

```
coffee-sales-forecasting/
├── data/                        # Dados brutos e processados
│   └── README.md                # Instruções de download
├── notebooks/
│   └── coffee_sales_analysis.ipynb  # Notebook principal (solução end-to-end)
├── src/
│   ├── data/
│   │   └── preprocessing.py    # Limpeza e transformação de dados
│   ├── features/
│   │   └── build_features.py   # Engenharia de features
│   ├── models/
│   │   ├── forecaster.py       # Treinamento e predição
│   │   └── evaluator.py        # Métricas e avaliação
│   └── visualization/
│       └── plots.py            # Visualizações reutilizáveis
├── tests/                       # Testes unitários
├── .github/workflows/ci.yml    # Pipeline CI
├── requirements.txt
├── Makefile
└── Dockerfile
```

---

## 🚀 Como Executar

### Pré-requisitos
- Python 3.10+
- `make` (opcional, mas recomendado)

### 1. Clonar o repositório
```bash
git clone https://github.com/CarlaCanelo/coffee-sales-forecasting.git
cd coffee-sales-forecasting
```

### 2. Criar ambiente virtual e instalar dependências
```bash
make setup
# ou manualmente:
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Baixar o dataset
Siga as instruções em [`data/README.md`](data/README.md).

### 4. Executar o notebook
```bash
make notebook
# ou:
jupyter lab notebooks/coffee_sales_analysis.ipynb
```

### 5. Rodar os testes
```bash
make test
```

---

## 🐳 Docker (opcional)

```bash
docker build -t coffee-forecasting .
docker run -p 8888:8888 coffee-forecasting
```

Acesse: `http://localhost:8888`

---

## 🧠 Abordagem de Modelagem

| Etapa | Técnica | Objetivo |
|---|---|---|
| Exploração | EDA + Curva ABC | Priorizar produtos por receita |
| Baseline | Média móvel sazonal | Referência de comparação |
| Modelo principal | **Prophet** (Meta) | Forecast por produto com sazonalidade semanal |
| Modelo alternativo | **XGBoost** + features de calendário | Capturar padrões não-lineares |
| Avaliação | MAE, RMSE, MAPE, WAPE | Métricas de erro de previsão |

---

## 📊 Dataset

- **Fonte**: [Kaggle — Coffee Sales](https://www.kaggle.com/datasets/ihelon/coffee-sales)
- **Período**: Março 2024 – presente
- **Shape**: 3.636 transações × 6 colunas
- **Produtos**: Latte, Americano with Milk, Cappuccino, Americano, Hot Chocolate, Cocoa, Cortado, Espresso

---

## 📐 Arquitetura de Produção

Veja o diagrama e detalhes em [`docs/architecture.md`](docs/architecture.md).

---

## ✍️ Autor

Desenvolvido como parte de processo seletivo para Cientista de Dados Sênior — área de Vendas, com apoio do Claude Sonnet 4.6.

