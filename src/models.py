"""Machine learning models for route change detection"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,  # PR-AUC - better for imbalanced data
    matthews_corrcoef,  # MCC - good for imbalanced data
    classification_report,
    confusion_matrix
)
from typing import Dict, Any, Tuple
import joblib


class ModelTrainer:
    """Train and evaluate different models"""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_thresholds = {}  # Store optimal threshold for each model

    def get_baseline_models(self, y_train: pd.Series = None) -> Dict[str, Any]:
        """
        Get dictionary of baseline models

        Note: Configured for severe class imbalance (98% vs 2%)

        Args:
            y_train: Training labels to calculate custom class weights

        Returns:
            Dictionary of model name -> model instance
        """
        # Use balanced class weights
        # Let sklearn calculate the proper balance
        custom_weights = 'balanced'

        return {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced',
                C=1.0
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                min_samples_leaf=5,
                min_samples_split=10
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                min_samples_leaf=5,
                min_samples_split=10,
                max_features='sqrt',
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                learning_rate=0.1,
                subsample=0.8,
                min_samples_leaf=5,
                min_samples_split=10
            )
        }

    def get_advanced_models(self, y_train: pd.Series = None) -> Dict[str, Any]:
        """
        Get dictionary of advanced models (XGBoost, LightGBM)

        Args:
            y_train: Training labels to calculate scale_pos_weight

        Returns:
            Dictionary of model name -> model instance
        """
        try:
            import xgboost as xgb
            import lightgbm as lgb

            # Calculate scale_pos_weight for class imbalance
            if y_train is not None:
                actual_ratio = (y_train == 0).sum() / (y_train == 1).sum()
                scale_pos_weight = actual_ratio
            else:
                scale_pos_weight = 50  # Default for ~2% minority class

            print(f"Using scale_pos_weight={scale_pos_weight:.2f} for XGBoost")

            return {
                'XGBoost': xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    scale_pos_weight=scale_pos_weight,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=-1,
                    eval_metric='logloss'
                ),
                'LightGBM': lgb.LGBMClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    class_weight='balanced',
                    min_child_samples=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=-1,
                    verbose=-1
                )
            }
        except ImportError:
            print("XGBoost or LightGBM not installed. Skipping advanced models.")
            return {}

    def evaluate_model(
        self,
        model: Any,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        tune_threshold: bool = True
    ) -> Dict[str, float]:
        """
        Train and evaluate a single model

        Args:
            model: Model instance to train
            model_name: Name of the model (for storing threshold)
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            tune_threshold: Whether to tune classification threshold

        Returns:
            Dictionary of metrics
        """
        # Check if model has class_weight parameter
        has_class_weight = hasattr(model, 'class_weight') and model.class_weight is not None
        has_scale_pos_weight = hasattr(model, 'scale_pos_weight')

        # Only use sample_weights for GradientBoostingClassifier (doesn't support class_weight)
        use_sample_weights = (
            model.__class__.__name__ == 'GradientBoostingClassifier' and
            not has_class_weight and not has_scale_pos_weight
        )

        if use_sample_weights and y_train is not None:
            n_samples = len(y_train)
            n_class_0 = (y_train == 0).sum()
            n_class_1 = (y_train == 1).sum()

            # Balanced weights: n_samples / (n_classes * n_samples_class)
            weight_0 = n_samples / (2 * n_class_0)
            weight_1 = n_samples / (2 * n_class_1)

            sample_weights = np.ones(len(y_train))
            sample_weights[y_train == 0] = weight_0
            sample_weights[y_train == 1] = weight_1

            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            # Train normally (model already has class_weight or scale_pos_weight)
            model.fit(X_train, y_train)

        # Get predictions and probabilities
        y_pred_default = model.predict(X_val)

        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_val)[:, 1]

            # Try with optimized threshold for imbalanced data
            if tune_threshold:
                # Try multiple thresholds and pick the best F1
                from sklearn.metrics import f1_score as f1_calc
                best_f1 = 0
                best_threshold = 0.5

                # Test MANY thresholds including very low ones for imbalanced data
                # Combine fine-grained low thresholds with coarser high thresholds
                test_thresholds = np.concatenate([
                    np.arange(0.01, 0.1, 0.01),   # 0.01 to 0.09 in steps of 0.01
                    np.arange(0.1, 0.5, 0.05),    # 0.10 to 0.45 in steps of 0.05
                    np.arange(0.5, 0.91, 0.1)     # 0.50 to 0.90 in steps of 0.10
                ])

                for threshold in test_thresholds:
                    y_pred_temp = (y_pred_proba >= threshold).astype(int)
                    f1_temp = f1_calc(y_val, y_pred_temp, zero_division=0)
                    if f1_temp > best_f1:
                        best_f1 = f1_temp
                        best_threshold = threshold

                # Store optimal threshold
                self.best_thresholds[model_name] = best_threshold
                y_pred = (y_pred_proba >= best_threshold).astype(int)
                print(f"  Best threshold: {best_threshold:.3f} (F1: {best_f1:.4f})")
            else:
                # Use default threshold
                self.best_thresholds[model_name] = 0.5
                y_pred = y_pred_default
        else:
            y_pred_proba = y_pred_default
            y_pred = y_pred_default
            self.best_thresholds[model_name] = 0.5

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'recall': recall_score(y_val, y_pred, zero_division=0),
            'f1': f1_score(y_val, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_val, y_pred_proba),
            'pr_auc': average_precision_score(y_val, y_pred_proba),  # Better for imbalanced
            'mcc': matthews_corrcoef(y_val, y_pred)  # Good for imbalanced
        }

        return metrics

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        include_advanced: bool = True
    ) -> pd.DataFrame:
        """
        Train and evaluate all models

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            include_advanced: Whether to include XGBoost and LightGBM

        Returns:
            DataFrame with results for all models
        """
        # Print class distribution
        print(f"\nClass distribution in training set:")
        print(f"  Class 0: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.2f}%)")
        print(f"  Class 1: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.2f}%)")
        print(f"  Imbalance ratio: {(y_train == 0).sum() / (y_train == 1).sum():.1f}:1")

        print("\nTraining baseline models...")
        models = self.get_baseline_models(y_train)

        if include_advanced:
            print("Training advanced models...")
            models.update(self.get_advanced_models(y_train))

        results = []

        for name, model in models.items():
            print(f"\nTraining {name}...")
            metrics = self.evaluate_model(model, name, X_train, y_train, X_val, y_val)

            # Store model and results
            self.models[name] = model
            self.results[name] = metrics

            # Diagnostic: check predictions
            y_pred = model.predict(X_val)
            pred_dist = pd.Series(y_pred).value_counts()
            print(f"  Predictions - Class 0: {pred_dist.get(0, 0)}, Class 1: {pred_dist.get(1, 0)}")

            # Add to results list
            result_row = {'model': name}
            result_row.update(metrics)
            results.append(result_row)

            print(f"  Metrics - F1: {metrics['f1']:.4f}, PR-AUC: {metrics['pr_auc']:.4f}, MCC: {metrics['mcc']:.4f}")

        return pd.DataFrame(results).sort_values('f1', ascending=False)

    def predict_with_threshold(
        self,
        model_name: str,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Make predictions using the optimal threshold for a model

        Args:
            model_name: Name of the model to use
            X: Features to predict

        Returns:
            Binary predictions
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found!")

        model = self.models[model_name]
        threshold = self.best_thresholds.get(model_name, 0.5)

        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X)[:, 1]
            return (y_pred_proba >= threshold).astype(int)
        else:
            return model.predict(X)

    def get_best_model(self, metric: str = 'f1') -> Tuple[str, Any]:
        """
        Get the best performing model

        Args:
            metric: Metric to use for selection (f1, pr_auc, mcc recommended for imbalanced)

        Returns:
            Tuple of (model_name, model_instance)
        """
        best_name = max(self.results, key=lambda x: self.results[x][metric])
        return best_name, self.models[best_name]

    def tune_model_hyperparameters(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_iter: int = 20,
        cv: int = 3,
        scoring: str = 'f1'
    ) -> Any:
        """
        Tune hyperparameters for a specific model using RandomizedSearchCV

        Args:
            model_name: Name of model to tune (must be already trained)
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            n_iter: Number of parameter settings sampled
            cv: Cross-validation folds
            scoring: Scoring metric for optimization

        Returns:
            Best tuned model
        """
        from sklearn.model_selection import RandomizedSearchCV
        from scipy.stats import randint, uniform

        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Train it first.")

        print(f"\nTuning hyperparameters for {model_name}...")

        # Define parameter grids for each model type
        param_distributions = {
            'Random Forest': {
                'n_estimators': randint(50, 300),
                'max_depth': randint(5, 20),
                'min_samples_split': randint(5, 20),
                'min_samples_leaf': randint(2, 10),
                'max_features': ['sqrt', 'log2', None]
            },
            'Gradient Boosting': {
                'n_estimators': randint(50, 200),
                'max_depth': randint(3, 10),
                'learning_rate': uniform(0.01, 0.2),
                'min_samples_split': randint(5, 20),
                'min_samples_leaf': randint(1, 10),
                'subsample': uniform(0.6, 0.4)
            },
            'XGBoost': {
                'n_estimators': randint(50, 200),
                'max_depth': randint(3, 10),
                'learning_rate': uniform(0.01, 0.2),
                'min_child_weight': randint(1, 10),
                'subsample': uniform(0.6, 0.4),
                'colsample_bytree': uniform(0.6, 0.4)
            },
            'LightGBM': {
                'n_estimators': randint(50, 200),
                'max_depth': randint(3, 10),
                'learning_rate': uniform(0.01, 0.2),
                'min_child_samples': randint(5, 30),
                'subsample': uniform(0.6, 0.4),
                'colsample_bytree': uniform(0.6, 0.4)
            },
            'Logistic Regression': {
                'C': uniform(0.01, 10),
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'Decision Tree': {
                'max_depth': randint(5, 20),
                'min_samples_split': randint(5, 20),
                'min_samples_leaf': randint(2, 10)
            }
        }

        if model_name not in param_distributions:
            print(f"No parameter grid defined for {model_name}. Skipping tuning.")
            return self.models[model_name]

        # Get base model
        base_model = self.models[model_name]

        # Perform randomized search
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions[model_name],
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            random_state=42,
            verbose=1
        )

        random_search.fit(X_train, y_train)

        print(f"Best parameters: {random_search.best_params_}")
        print(f"Best CV {scoring}: {random_search.best_score_:.4f}")

        # Update model and re-evaluate
        best_model = random_search.best_estimator_
        self.models[model_name] = best_model

        # Re-evaluate on validation set
        metrics = self.evaluate_model(best_model, model_name, X_train, y_train, X_val, y_val)
        self.results[model_name] = metrics

        print(f"Validation F1: {metrics['f1']:.4f}, PR-AUC: {metrics['pr_auc']:.4f}")

        return best_model

    def save_model(self, model_name: str, filepath: str) -> None:
        """
        Save a trained model

        Args:
            model_name: Name of the model to save
            filepath: Path to save the model
        """
        if model_name in self.models:
            joblib.dump(self.models[model_name], filepath)
            print(f"Model '{model_name}' saved to {filepath}")
        else:
            print(f"Model '{model_name}' not found!")

    def load_model(self, filepath: str) -> Any:
        """
        Load a saved model

        Args:
            filepath: Path to the saved model

        Returns:
            Loaded model instance
        """
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model


def print_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> None:
    """
    Print detailed classification report

    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model for display
    """
    print(f"\n{'='*60}")
    print(f"{model_name} - Classification Report")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


def tune_hyperparameters(
    model: Any,
    param_grid: Dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
    scoring: str = 'f1'
) -> Any:
    """
    Tune model hyperparameters using GridSearchCV

    Args:
        model: Model instance
        param_grid: Parameter grid for search
        X_train: Training features
        y_train: Training target
        cv: Number of cross-validation folds
        scoring: Scoring metric

    Returns:
        Best model with tuned parameters
    """
    from sklearn.model_selection import GridSearchCV

    print("Tuning hyperparameters...")
    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best {scoring} score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_
