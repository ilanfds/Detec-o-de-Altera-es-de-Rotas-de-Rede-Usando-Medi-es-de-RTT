#!/bin/bash
# Quick start script for Data Challenge 2025

echo "=========================================="
echo "Data Challenge 2025 CT-Mon/RNP"
echo "Quick Start Script"
echo "=========================================="

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "ERROR: 'uv' not found. Please install it first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "  or: pip install uv"
    exit 1
fi

# Sync dependencies
echo ""
echo "[1/4] Installing dependencies with uv..."
uv sync

# Activate virtual environment
echo ""
echo "[2/4] Activating virtual environment..."
source .venv/bin/activate

# Quick test with sample
echo ""
echo "[3/4] Running quick test with sample data..."
python scripts/train.py --sample 5000

# Generate predictions
echo ""
echo "[4/4] Generating sample predictions..."
python scripts/predict.py --output-file submission_quickstart.csv

echo ""
echo "=========================================="
echo "Quick start completed!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Check training results above"
echo "  2. Review submission: submissions/submission_quickstart.csv"
echo "  3. For full training: python scripts/train.py --reduce-memory"
echo "  4. For EDA: jupyter notebook notebooks/01_eda.ipynb"
echo ""
