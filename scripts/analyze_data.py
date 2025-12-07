#!/usr/bin/env python3
"""Quick analysis to check class distribution"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data

print("Loading data...")
train_df, _, _ = load_data('data-challenge-2025-rnp')

print("\n" + "="*60)
print("Class Distribution Analysis")
print("="*60)

# Overall distribution
print("\nFull training set:")
print(train_df['route_changed'].value_counts())
print("\nPercentages:")
print(train_df['route_changed'].value_counts(normalize=True))

# Sample distribution
sample = train_df.sample(n=5000, random_state=42)
print("\nSample of 5000 rows:")
print(sample['route_changed'].value_counts())
print("\nPercentages:")
print(sample['route_changed'].value_counts(normalize=True))

print("\n" + "="*60)
print("Recommendation:")
print("="*60)
if train_df['route_changed'].mean() < 0.05:
    print("⚠️ SEVERE CLASS IMBALANCE DETECTED!")
    print("The dataset has very few route changes (< 5%)")
    print("\nSolutions:")
    print("1. Use stratified sampling")
    print("2. Adjust class weights more aggressively")
    print("3. Try SMOTE or other resampling techniques")
    print("4. Use metrics like ROC-AUC instead of accuracy")
