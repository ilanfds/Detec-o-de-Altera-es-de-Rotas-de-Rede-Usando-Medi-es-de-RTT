#!/bin/bash
# Simple quick start script - works with standard Python/pip

echo "=========================================="
echo "Data Challenge 2025 CT-Mon/RNP"
echo "Quick Start Script"
echo "=========================================="

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 not found. Please install Python 3.8+"
    exit 1
fi

echo ""
echo "[1/3] Installing dependencies..."
pip install -q pandas numpy scikit-learn xgboost lightgbm imbalanced-learn joblib

# Quick test with sample and SMOTE
echo ""
echo "[2/3] Training with sample data + SMOTE..."
python scripts/train.py \
    --sample 50000 \
    --sampling-method smote \
    --sampling-ratio 0.3 \
    --metric pr_auc

# Generate predictions
echo ""
echo "[3/3] Generating predictions..."
python scripts/predict.py

echo ""
echo "=========================================="
echo "✓ Quick start completed!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - Model: models/best_model.pkl"
echo "  - Predictions: submission.csv"
echo ""
echo "Next steps:"
echo "  • Full training: python scripts/train.py --sampling-method smote --metric pr_auc"
echo "  • With tuning:   python scripts/train.py --sampling-method smote --tune-hyperparameters"
echo "  • Explore data:  jupyter notebook notebooks/01_eda.ipynb"
echo ""
