#!/usr/bin/env python3
"""
Training script for Data Challenge 2025 CT-Mon/RNP

This script trains multiple models for route change detection
and saves the best performing model.
"""

import sys
import argparse
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data, reduce_mem_usage, get_data_info
from src.preprocessing import DataPreprocessor, split_data
from src.feature_engineering import FeatureEngineer, select_features
from src.models import ModelTrainer, print_classification_report
from src.sampling import get_sampling_method


def main(args):
    """Main training pipeline"""

    print("="*60)
    print("Data Challenge 2025 CT-Mon/RNP - Training Pipeline")
    print("="*60)

    # Load data
    print("\n[1/6] Loading data...")
    train_df, test_df, _ = load_data(args.data_path)

    if args.sample:
        print(f"Using sample of {args.sample} rows for quick testing...")
        train_df = train_df.sample(n=min(args.sample, len(train_df)), random_state=42)

    # Preprocess
    print("\n[2/6] Preprocessing data...")
    preprocessor = DataPreprocessor()
    train_processed = preprocessor.preprocess(
        train_df,
        remove_outliers=args.remove_outliers,
        outlier_threshold=args.outlier_threshold
    )

    # Feature engineering
    print("\n[3/6] Engineering features...")
    feature_engineer = FeatureEngineer()
    train_features = feature_engineer.engineer_features(train_processed)

    # Reduce memory
    if args.reduce_memory:
        train_features = reduce_mem_usage(train_features)

    # Split data
    print("\n[4/6] Splitting data...")
    X_train, X_val, y_train, y_val = split_data(
        train_features,
        target_col='route_changed',
        test_size=args.val_size,
        random_state=42
    )

    # Select features
    feature_cols = select_features(X_train).columns.tolist()
    X_train = X_train[feature_cols]
    X_val = X_val[feature_cols]

    print(f"Number of features: {len(feature_cols)}")

    # Final check for NaN/Inf values
    print("Checking for remaining NaN/Inf values...")
    X_train = X_train.replace([np.inf, -np.inf], 0)
    X_val = X_val.replace([np.inf, -np.inf], 0)
    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)

    if X_train.isnull().sum().sum() > 0 or X_val.isnull().sum().sum() > 0:
        print("Warning: NaN values found and replaced with 0")

    # Apply sampling technique if specified
    if args.sampling_method != 'none':
        print(f"\n[4.5/6] Applying {args.sampling_method} sampling...")
        sampling_func = get_sampling_method(args.sampling_method)
        if sampling_func:
            X_train, y_train = sampling_func(
                X_train,
                y_train,
                sampling_strategy=args.sampling_ratio,
                random_state=42
            )
        else:
            print(f"Unknown sampling method: {args.sampling_method}. Skipping.")

    # Train models
    print("\n[5/6] Training models...")
    trainer = ModelTrainer()
    results = trainer.train_all_models(
        X_train, y_train, X_val, y_val,
        include_advanced=args.advanced_models
    )

    print("\n" + "="*60)
    print("Model Results:")
    print("="*60)
    print(results.to_string(index=False))

    # Get best model
    print(f"\nSelecting best model based on: {args.metric}")
    best_name, best_model = trainer.get_best_model(metric=args.metric)
    print(f"\n{'='*60}")
    print(f"🏆 Best model: {best_name}")
    print(f"{'='*60}")

    # Optionally tune hyperparameters of best model
    if args.tune_hyperparameters:
        print("\n[5.5/6] Tuning hyperparameters of best model...")
        best_model = trainer.tune_model_hyperparameters(
            model_name=best_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            n_iter=args.tune_iterations,
            cv=args.tune_cv_folds,
            scoring=args.metric
        )
        print(f"Hyperparameter tuning completed for {best_name}")

    # Detailed evaluation using optimal threshold
    y_pred = trainer.predict_with_threshold(best_name, X_val)
    best_threshold = trainer.best_thresholds.get(best_name, 0.5)
    print(f"\nUsing optimal threshold: {best_threshold:.2f}")
    print_classification_report(y_val, y_pred, best_name)

    # Save best model
    print("\n[6/6] Saving models...")
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    trainer.save_model(best_name, models_dir / f"best_model.pkl")

    # Save all models if requested
    if args.save_all:
        for name in trainer.models.keys():
            safe_name = name.replace(" ", "_").lower()
            trainer.save_model(name, models_dir / f"{safe_name}.pkl")

    # Save feature list
    import joblib
    joblib.dump(feature_cols, models_dir / "feature_columns.pkl")
    print(f"Feature list saved to {models_dir / 'feature_columns.pkl'}")

    # Save preprocessor and feature engineer
    joblib.dump(preprocessor, models_dir / "preprocessor.pkl")
    joblib.dump(feature_engineer, models_dir / "feature_engineer.pkl")
    print("Preprocessor and feature engineer saved")

    # Save best thresholds
    joblib.dump(trainer.best_thresholds, models_dir / "best_thresholds.pkl")
    print(f"Optimal thresholds saved to {models_dir / 'best_thresholds.pkl'}")

    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train models for route change detection"
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="data-challenge-2025-rnp",
        help="Path to data directory"
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Validation set size (default: 0.2)"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Use sample of N rows for quick testing"
    )
    parser.add_argument(
        "--remove-outliers",
        action="store_true",
        help="Remove outliers during preprocessing"
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=3.0,
        help="Z-score threshold for outlier removal (default: 3.0)"
    )
    parser.add_argument(
        "--reduce-memory",
        action="store_true",
        help="Reduce memory usage by downcasting dtypes"
    )
    parser.add_argument(
        "--advanced-models",
        action="store_true",
        default=True,
        help="Include XGBoost and LightGBM (default: True)"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="f1",
        choices=["f1", "pr_auc", "mcc", "roc_auc", "accuracy", "precision", "recall"],
        help="Metric to select best model (default: f1, pr_auc recommended for imbalanced)"
    )
    parser.add_argument(
        "--save-all",
        action="store_true",
        help="Save all trained models, not just the best one"
    )
    parser.add_argument(
        "--tune-hyperparameters",
        action="store_true",
        help="Tune hyperparameters of best model using RandomizedSearchCV"
    )
    parser.add_argument(
        "--tune-iterations",
        type=int,
        default=20,
        help="Number of parameter settings to sample for tuning (default: 20)"
    )
    parser.add_argument(
        "--tune-cv-folds",
        type=int,
        default=3,
        help="Number of cross-validation folds for tuning (default: 3)"
    )
    parser.add_argument(
        "--sampling-method",
        type=str,
        default="none",
        choices=["none", "smote", "adasyn", "undersample", "smote_tomek"],
        help="Sampling method to handle class imbalance (default: none)"
    )
    parser.add_argument(
        "--sampling-ratio",
        type=float,
        default=0.5,
        help="Sampling ratio for resampling methods (default: 0.5 = 50%% of majority class)"
    )

    args = parser.parse_args()
    main(args)
