#!/usr/bin/env python3
"""
Prediction script for Data Challenge 2025 CT-Mon/RNP

This script generates predictions for the test set using a trained model
and creates a submission file in the required format.
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data, reduce_mem_usage
from src.feature_engineering import select_features


def main(args):
    """Main prediction pipeline"""

    print("="*60)
    print("Data Challenge 2025 CT-Mon/RNP - Prediction Pipeline")
    print("="*60)

    # Load test data
    print("\n[1/5] Loading test data...")
    _, test_df, sample_submission = load_data(args.data_path)

    # Use sample if requested
    if args.sample:
        print(f"Using sample of {args.sample:,} rows for faster testing...")
        test_df = test_df.head(args.sample)
        sample_submission = sample_submission.head(args.sample)

    # Load trained components
    print("\n[2/5] Loading trained model and preprocessors...")
    models_dir = Path(args.model_dir)

    model = joblib.load(models_dir / args.model_file)
    preprocessor = joblib.load(models_dir / "preprocessor.pkl")
    feature_engineer = joblib.load(models_dir / "feature_engineer.pkl")
    feature_cols = joblib.load(models_dir / "feature_columns.pkl")

    print(f"Model loaded: {args.model_file}")
    print(f"Number of features: {len(feature_cols)}")

    # Preprocess test data
    print("\n[3/5] Preprocessing test data...")
    test_processed = preprocessor.preprocess(test_df, remove_outliers=False)

    # Feature engineering
    print("\n[4/5] Engineering features...")
    # Note: We need to pass the training data for src-dst pair statistics
    # Since we don't have it here, the feature engineer should have stored them
    test_features = feature_engineer.engineer_features(test_processed, train_df=None)

    # Reduce memory if needed
    if args.reduce_memory:
        test_features = reduce_mem_usage(test_features)

    # Select same features as training
    X_test = test_features[feature_cols]

    # Final check for NaN/Inf values
    print("Checking for NaN/Inf values...")
    X_test = X_test.replace([np.inf, -np.inf], 0)
    X_test = X_test.fillna(0)

    if X_test.isnull().sum().sum() > 0:
        print("Warning: NaN values found and replaced with 0")

    # Make predictions
    print("\n[5/5] Generating predictions...")
    predictions = model.predict(X_test)

    if args.predict_proba and hasattr(model, 'predict_proba'):
        predictions_proba = model.predict_proba(X_test)[:, 1]
        print(f"Prediction probabilities - Mean: {predictions_proba.mean():.4f}, "
              f"Std: {predictions_proba.std():.4f}")

        # If threshold is provided, use it
        if args.threshold != 0.5:
            predictions = (predictions_proba >= args.threshold).astype(int)
            print(f"Using custom threshold: {args.threshold}")

    # Create submission
    submission = sample_submission.copy()
    submission['target'] = predictions

    # Validate submission
    print("\nSubmission validation:")
    print(f"Shape: {submission.shape}")
    print(f"Columns: {submission.columns.tolist()}")
    print(f"Target distribution:")
    print(submission['target'].value_counts())
    print(f"Target rate: {submission['target'].mean():.4f}")

    # Save submission
    submissions_dir = Path("submissions")
    submissions_dir.mkdir(exist_ok=True)

    output_path = submissions_dir / args.output_file
    submission.to_csv(output_path, index=False)

    print(f"\nSubmission saved to: {output_path}")

    print("\n" + "="*60)
    print("Prediction completed successfully!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate predictions for test set"
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="data-challenge-2025-rnp",
        help="Path to data directory"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Process only N rows from test set (for faster testing)"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory containing trained model and preprocessors"
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default="best_model.pkl",
        help="Model file name (default: best_model.pkl)"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="submission.csv",
        help="Output submission file name"
    )
    parser.add_argument(
        "--reduce-memory",
        action="store_true",
        help="Reduce memory usage by downcasting dtypes"
    )
    parser.add_argument(
        "--predict-proba",
        action="store_true",
        default=True,
        help="Use predict_proba instead of predict (default: True)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for probabilities (default: 0.5)"
    )

    args = parser.parse_args()
    main(args)
