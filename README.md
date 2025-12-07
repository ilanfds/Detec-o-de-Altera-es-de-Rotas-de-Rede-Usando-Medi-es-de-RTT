# Data Challenge 2025 CT-Mon/RNP - Detecção de Mudança de Rota

Sistema de Machine Learning para detectar mudanças de rota em medições de traceroute.

---

## 🚀 Instalação

### 1. Instalar Dependências

```bash
pip install -r requirements.txt
```

Ou instalar manualmente:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib
pip install imbalanced-learn  # Para técnicas de sampling (SMOTE, ADASYN, etc)
```

### 2. Verificar Estrutura

Certifique-se de ter a seguinte estrutura:

```
TrabSadoc/
├── data-challenge-2025-rnp/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
├── scripts/
└── models/
```

---

## 📊 Como Usar

### Comando Básico (Rápido)

Treinar com 50k amostras para teste rápido:

```bash
python scripts/train.py --sample 50000
```

### Comando Padrão

Treinar com dataset completo:

```bash
python scripts/train.py
```

---

## ⚙️ Opções Disponíveis

### Opções de Dados

| Opção | Descrição | Padrão | Exemplo |
|-------|-----------|--------|---------|
| `--data-path` | Caminho para diretório de dados | `data-challenge-2025-rnp` | `--data-path /path/to/data` |
| `--sample` | Usar N amostras para teste rápido | Nenhum | `--sample 100000` |
| `--val-size` | Tamanho do conjunto de validação | `0.2` | `--val-size 0.3` |

### Pré-processamento

| Opção | Descrição | Padrão |
|-------|-----------|--------|
| `--remove-outliers` | Remover outliers | `False` |
| `--outlier-threshold` | Threshold Z-score para outliers | `3.0` |
| `--reduce-memory` | Reduzir uso de memória | `False` |

### Técnicas de Sampling (Recomendado!)

| Opção | Descrição | Padrão | Exemplo |
|-------|-----------|--------|---------|
| `--sampling-method` | Método de balanceamento | `none` | `--sampling-method smote` |
| `--sampling-ratio` | Proporção de balanceamento | `0.5` | `--sampling-ratio 0.3` |

**Métodos disponíveis:**
- `none` - Sem balanceamento (padrão)
- `smote` - SMOTE (recomendado)
- `adasyn` - ADASYN (mais sofisticado)
- `undersample` - Random Undersampling
- `smote_tomek` - SMOTE + Tomek Links (melhor qualidade)

### Otimização de Hiperparâmetros

| Opção | Descrição | Padrão | Exemplo |
|-------|-----------|--------|---------|
| `--tune-hyperparameters` | Otimizar hiperparâmetros | `False` | `--tune-hyperparameters` |
| `--tune-iterations` | Iterações de otimização | `20` | `--tune-iterations 50` |
| `--tune-cv-folds` | Folds de cross-validation | `3` | `--tune-cv-folds 5` |

### Seleção de Modelo

| Opção | Descrição | Padrão | Exemplo |
|-------|-----------|--------|---------|
| `--metric` | Métrica para selecionar melhor modelo | `f1` | `--metric pr_auc` |
| `--advanced-models` | Incluir XGBoost e LightGBM | `True` | `--advanced-models` |
| `--save-all` | Salvar todos os modelos | `False` | `--save-all` |

**Métricas disponíveis:**
- `f1` - F1-Score (padrão)
- `pr_auc` - PR-AUC (RECOMENDADO para dados desbalanceados)
- `mcc` - Matthews Correlation Coefficient (bom para desbalanceamento)
- `roc_auc` - ROC-AUC
- `accuracy` - Acurácia
- `precision` - Precisão
- `recall` - Recall

---

## 🎯 Exemplos Práticos

### 1. Teste Rápido (2-3 minutos)

```bash
python scripts/train.py --sample 50000
```

### 2. Treinamento com Sampling (RECOMENDADO)

```bash
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.3 \
    --metric pr_auc
```

**O que faz:**
- Usa SMOTE para balancear dataset (classe minoritária = 30% da majoritária)
- Seleciona melhor modelo por PR-AUC (melhor métrica para dados desbalanceados)

### 3. Máxima Performance (Lento, ~30-60 min)

```bash
python scripts/train.py \
    --sampling-method smote_tomek \
    --sampling-ratio 0.4 \
    --metric pr_auc \
    --tune-hyperparameters \
    --tune-iterations 50 \
    --tune-cv-folds 5 \
    --save-all
```

**O que faz:**
1. Aplica SMOTE+Tomek (melhor técnica de balanceamento)
2. Treina todos os modelos
3. Seleciona melhor por PR-AUC
4. Otimiza hiperparâmetros com 50 iterações e 5-fold CV
5. Salva todos os modelos

### 4. Produção - Dataset Completo

```bash
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.25 \
    --metric pr_auc \
    --tune-hyperparameters \
    --tune-iterations 30 \
    --reduce-memory
```

---

## 🔮 Fazer Previsões

Após treinar, use o modelo para fazer previsões:

```bash
python scripts/predict.py \
    --model models/best_model.pkl \
    --output predictions.csv
```

---

## 📈 Resultados Esperados

### Sem Sampling (Básico)
- **F1**: 12-22%
- **PR-AUC**: 15-30%
- **Precision**: 8-15%
- **Recall**: 25-50%

### Com SMOTE (sampling-ratio=0.3)
- **F1**: 18-35% ⬆️
- **PR-AUC**: 25-45% ⬆️
- **Precision**: 12-25% ⬆️
- **Recall**: 40-65% ⬆️

### Com Tuning + SMOTE
- **F1**: 25-45% ⬆️⬆️
- **PR-AUC**: 30-55% ⬆️⬆️
- **Precision**: 15-30% ⬆️⬆️
- **Recall**: 45-70% ⬆️⬆️

---

## 🏆 Recomendações

### Para Máxima Performance

```bash
python scripts/train.py \
    --sampling-method smote_tomek \
    --sampling-ratio 0.3 \
    --metric pr_auc \
    --tune-hyperparameters \
    --tune-iterations 40
```

### Para Experimentação Rápida

```bash
python scripts/train.py \
    --sample 100000 \
    --sampling-method smote \
    --metric f1
```

### Para Dataset Completo em Produção

```bash
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.2 \
    --metric pr_auc \
    --reduce-memory
```

---

## 📂 Arquivos Gerados

Após o treinamento, serão criados:

```
models/
├── best_model.pkl              # Melhor modelo treinado
├── best_thresholds.pkl         # Thresholds otimizados por modelo
├── feature_columns.pkl         # Lista de features usadas
├── feature_engineer.pkl        # Feature engineer para transform
├── preprocessor.pkl            # Preprocessador para transform
└── [modelo_name].pkl           # Todos os modelos (se --save-all)
```

---

## 🔍 Análise Exploratória

Visualizar análise dos dados:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## ⚠️ Importante

### Dados Desbalanceados

Este dataset tem **98% classe 0 vs 2% classe 1**. Por isso:

✅ **Use**: `--metric pr_auc` ou `--metric mcc`
✅ **Use**: `--sampling-method smote` ou `smote_tomek`
❌ **Evite**: `--metric accuracy` (enganoso com desbalanceamento)
❌ **Evite**: Treinar sem sampling (resultados ruins)

### Recursos Computacionais

- **Sample 50k**: ~2-3 minutos, ~2GB RAM
- **Dataset completo**: ~20-40 minutos, ~8-16GB RAM
- **Com tuning**: +50-100% tempo adicional

---

## 🐛 Troubleshooting

### Erro: `ModuleNotFoundError: No module named 'imblearn'`

```bash
pip install imbalanced-learn
```

### Erro: Memória insuficiente

```bash
# Use sample menor
python scripts/train.py --sample 100000 --reduce-memory

# Ou use undersampling (reduz dataset)
python scripts/train.py --sampling-method undersample
```

### Resultados ruins (F1 < 10%)

```bash
# Use sampling!
python scripts/train.py --sampling-method smote --sampling-ratio 0.3
```

---

## 📞 Estrutura do Código

```
src/
├── __init__.py              # Inicialização do pacote
├── utils.py                 # Funções auxiliares (load_data, etc)
├── preprocessing.py         # Preprocessamento de dados
├── feature_engineering.py   # Engenharia de features
├── models.py               # Treinamento e avaliação de modelos
├── sampling.py             # Técnicas de balanceamento (SMOTE, etc)
└── threshold_tuning.py     # Otimização de thresholds

scripts/
├── train.py                # Script principal de treinamento
├── predict.py              # Script de predição
└── analyze_data.py         # Análise de dados
```

---

## 🎓 Mais Informações

**Dataset**: Data Challenge 2025 CT-Mon/RNP
**Objetivo**: Detectar mudanças de rota em medições de traceroute
**Desafio**: Dados severamente desbalanceados (98% vs 2%)

**Modelos Treinados**:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

---

**Versão**: 2.0
**Data**: 2025-12-07
**Status**: Produção
