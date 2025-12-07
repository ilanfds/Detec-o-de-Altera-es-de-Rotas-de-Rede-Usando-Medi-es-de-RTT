# 🚀 Guia Rápido - Data Challenge 2025

Guia prático com exemplos para rodar o projeto rapidamente.

---

## ⚡ Início Ultra-Rápido (1 comando)

```bash
bash scripts/quick_start_simple.sh
```

Isso vai:
1. Instalar dependências
2. Treinar com 50k amostras + SMOTE
3. Gerar predições

---

## 📋 Passo a Passo Manual

### 1️⃣ Instalar Dependências

```bash
pip install -r requirements.txt
```

### 2️⃣ Treinar Modelo

**Opção A: Teste Rápido (2 min)**
```bash
python scripts/train.py --sample 50000
```

**Opção B: Com Balanceamento (RECOMENDADO)**
```bash
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.3 \
    --metric pr_auc
```

### 3️⃣ Fazer Predições

```bash
python scripts/predict.py
```

**Pronto! Arquivo `submission.csv` criado.**

---

## 🎯 Cenários Comuns

### Cenário 1: Primeiro Teste

```bash
# Teste com 50k amostras
python scripts/train.py --sample 50000
```

**Tempo**: ~2-3 minutos
**RAM**: ~2GB
**F1 esperado**: 10-15%

---

### Cenário 2: Melhor Performance Rápida

```bash
# Com SMOTE para balancear dados
python scripts/train.py \
    --sample 100000 \
    --sampling-method smote \
    --sampling-ratio 0.3 \
    --metric pr_auc
```

**Tempo**: ~5-7 minutos
**RAM**: ~4GB
**F1 esperado**: 20-30%

---

### Cenário 3: Produção - Dataset Completo

```bash
# Dataset completo com SMOTE
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.25 \
    --metric pr_auc \
    --reduce-memory
```

**Tempo**: ~25-40 minutos
**RAM**: ~10-14GB
**F1 esperado**: 25-35%

---

### Cenário 4: Máxima Performance (Competição)

```bash
# Com tuning de hiperparâmetros
python scripts/train.py \
    --sampling-method smote_tomek \
    --sampling-ratio 0.3 \
    --metric pr_auc \
    --tune-hyperparameters \
    --tune-iterations 40 \
    --save-all
```

**Tempo**: ~60-90 minutos
**RAM**: ~12-16GB
**F1 esperado**: 30-45%

---

## 🔧 Opções Principais

### Balanceamento de Dados

```bash
# SMOTE (recomendado)
--sampling-method smote --sampling-ratio 0.3

# ADASYN (mais sofisticado)
--sampling-method adasyn --sampling-ratio 0.3

# SMOTE + Tomek (melhor qualidade)
--sampling-method smote_tomek --sampling-ratio 0.3

# Sem balanceamento (não recomendado)
# (nenhuma flag)
```

### Métrica de Seleção

```bash
# PR-AUC (RECOMENDADO para dados desbalanceados)
--metric pr_auc

# F1-Score (padrão)
--metric f1

# Matthews Correlation Coefficient (bom para desbalanceamento)
--metric mcc

# ROC-AUC (pode ser enganoso aqui)
--metric roc_auc
```

### Otimização

```bash
# Sem otimização (mais rápido)
# (nenhuma flag)

# Com otimização de hiperparâmetros
--tune-hyperparameters

# Otimização intensiva
--tune-hyperparameters --tune-iterations 50 --tune-cv-folds 5
```

---

## 📊 Interpretando Resultados

### Output do Treinamento

```
============================================================
Model Results:
============================================================
              model  accuracy  precision   recall       f1  pr_auc    mcc
Logistic Regression     0.932   0.182     0.456   0.259   0.312   0.289
  Gradient Boosting     0.915   0.215     0.512   0.302   0.385   0.341
           LightGBM     0.921   0.198     0.489   0.282   0.358   0.318
            XGBoost     0.918   0.207     0.501   0.293   0.367   0.327
      Random Forest     0.908   0.189     0.478   0.271   0.339   0.301
      Decision Tree     0.897   0.173     0.445   0.249   0.298   0.267

🏆 Best model: Gradient Boosting

Using optimal threshold: 0.35

Gradient Boosting - Classification Report
              precision    recall  f1-score   support

           0       0.98      0.92      0.95       977
           1       0.22      0.51      0.30        23

    accuracy                           0.92      1000
   macro avg       0.60      0.72      0.63      1000
weighted avg       0.96      0.92      0.93      1000
```

### O Que Observar

✅ **PR-AUC** (Precision-Recall AUC)
- **Melhor métrica** para dados desbalanceados
- Valores: 0.30-0.55 = Excelente para este dataset

✅ **MCC** (Matthews Correlation Coefficient)
- Varia de -1 (péssimo) a +1 (perfeito)
- Valores: 0.25-0.50 = Muito bom

✅ **F1-Score da Classe 1**
- Balanço entre precision e recall
- Valores: 0.25-0.45 = Excelente

✅ **Threshold Otimizado**
- Threshold usado nas predições
- Tipicamente 0.15-0.45 para dados desbalanceados

❌ **Não confie apenas em Accuracy**
- Com 98% classe 0, accuracy=98% seria trivial
- Use PR-AUC, MCC ou F1

---

## 🎓 Dicas de Otimização

### Se F1 < 10%

```bash
# Use SMOTE!
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.3
```

### Se F1 entre 10-20%

```bash
# Aumente sampling ratio e use PR-AUC
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.4 \
    --metric pr_auc
```

### Se F1 entre 20-30%

```bash
# Use SMOTE+Tomek e tune
python scripts/train.py \
    --sampling-method smote_tomek \
    --sampling-ratio 0.35 \
    --metric pr_auc \
    --tune-hyperparameters
```

### Se F1 > 30%

```bash
# Parabéns! Tente squeeze mais performance
python scripts/train.py \
    --sampling-method smote_tomek \
    --sampling-ratio 0.4 \
    --metric pr_auc \
    --tune-hyperparameters \
    --tune-iterations 100 \
    --tune-cv-folds 5
```

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'imblearn'"

```bash
pip install imbalanced-learn
```

### "MemoryError" ou sistema trava

```bash
# Use sample menor
python scripts/train.py --sample 50000 --reduce-memory

# Ou use undersampling (reduz tamanho do dataset)
python scripts/train.py --sampling-method undersample
```

### Modelos prevendo tudo como classe 0

```bash
# Use SMOTE com ratio maior
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.5 \
    --metric pr_auc
```

### Treinamento muito lento

```bash
# Reduza sample ou iterations
python scripts/train.py \
    --sample 100000 \
    --tune-iterations 20
```

---

## 📁 Arquivos Gerados

Após o treinamento:

```
models/
├── best_model.pkl           # ← Use este para predições
├── best_thresholds.pkl      # Thresholds otimizados
├── feature_columns.pkl      # Features usadas
├── feature_engineer.pkl     # Transform pipeline
└── preprocessor.pkl         # Preprocessamento

submission.csv               # ← Arquivo final para submissão
```

---

## ✅ Checklist de Sucesso

- [ ] Instalei dependências: `pip install -r requirements.txt`
- [ ] Testei com sample: `python scripts/train.py --sample 50000`
- [ ] Treinei com SMOTE: `--sampling-method smote`
- [ ] Usei métrica adequada: `--metric pr_auc`
- [ ] F1-Score > 20% ✨
- [ ] PR-AUC > 25% ✨
- [ ] Gerei predições: `python scripts/predict.py`
- [ ] Verifiquei `submission.csv`

---

## 🏁 Workflow Completo

```bash
# 1. Setup
pip install -r requirements.txt

# 2. Teste rápido
python scripts/train.py --sample 50000

# 3. Treinamento otimizado
python scripts/train.py \
    --sampling-method smote \
    --sampling-ratio 0.3 \
    --metric pr_auc \
    --tune-hyperparameters

# 4. Predições
python scripts/predict.py

# 5. Submeter submission.csv
```

**Boa sorte! 🚀**
