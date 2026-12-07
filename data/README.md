# Dados

## Download do Dataset

O dataset não está incluído neste repositório. Faça o download diretamente do Kaggle:

1. Acesse: https://www.kaggle.com/datasets/ihelon/coffee-sales
2. Clique em **Download**
3. Extraia e salve o arquivo `index_1.csv`, com mais dados, na pasta `data/`. Pode manter este nome.

### Alternativa via CLI do Kaggle

```bash
# Instale a CLI do Kaggle (se necessário)
pip install kaggle

# Configure sua chave de API em ~/.kaggle/kaggle.json
# Veja: https://www.kaggle.com/docs/api

# Download
kaggle datasets download -d ihelon/coffee-sales -p data/ --unzip
```

## Estrutura esperada

Após o download, a pasta `data/` deve conter:

```
data/
├── README.md          (este arquivo)
└── index_1.csv        (dataset bruto)
```

## Schema

| Coluna | Tipo | Descrição |
|---|---|---|
| `date` | object (YYYY-MM-DD) | Data da transação |
| `datetime` | object | Data e hora da transação |
| `cash_type` | object | Tipo de pagamento: `card` ou `cash` |
| `card` | object | Identificador anonimizado do cartão (89 nulos = pagamentos em dinheiro) |
| `money` | float64 | Valor da transação em moeda local |
| `coffee_name` | object | Nome do produto vendido |

## Produtos disponíveis

- Latte
- Americano with Milk
- Cappuccino
- Americano
- Hot Chocolate
- Cocoa
- Cortado
- Espresso
