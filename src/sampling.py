"""Sampling techniques for handling imbalanced datasets"""

import numpy as np
import pandas as pd
from typing import Tuple


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    k_neighbors: int = 5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique)

    Args:
        X_train: Training features
        y_train: Training target
        sampling_strategy: Ratio of minority class after resampling (0.5 = 50% of majority)
        k_neighbors: Number of nearest neighbors for SMOTE
        random_state: Random seed

    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    try:
        from imblearn.over_sampling import SMOTE

        print(f"Applying SMOTE with sampling_strategy={sampling_strategy}...")
        print(f"Before SMOTE - Class 0: {(y_train == 0).sum()}, Class 1: {(y_train == 1).sum()}")

        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
            n_jobs=-1
        )

        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        # Convert back to DataFrame/Series
        X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled, name=y_train.name)

        print(f"After SMOTE - Class 0: {(y_resampled == 0).sum()}, Class 1: {(y_resampled == 1).sum()}")
        print(f"Dataset size increased from {len(y_train)} to {len(y_resampled)} samples")

        return X_resampled, y_resampled

    except ImportError:
        print("imbalanced-learn not installed. Install with: pip install imbalanced-learn")
        print("Returning original data without SMOTE")
        return X_train, y_train


def apply_adasyn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    n_neighbors: int = 5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply ADASYN (Adaptive Synthetic Sampling)

    More sophisticated than SMOTE - focuses on harder to learn examples

    Args:
        X_train: Training features
        y_train: Training target
        sampling_strategy: Ratio of minority class after resampling
        n_neighbors: Number of nearest neighbors
        random_state: Random seed

    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    try:
        from imblearn.over_sampling import ADASYN

        print(f"Applying ADASYN with sampling_strategy={sampling_strategy}...")
        print(f"Before ADASYN - Class 0: {(y_train == 0).sum()}, Class 1: {(y_train == 1).sum()}")

        adasyn = ADASYN(
            sampling_strategy=sampling_strategy,
            n_neighbors=n_neighbors,
            random_state=random_state,
            n_jobs=-1
        )

        X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)

        # Convert back to DataFrame/Series
        X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled, name=y_train.name)

        print(f"After ADASYN - Class 0: {(y_resampled == 0).sum()}, Class 1: {(y_resampled == 1).sum()}")

        return X_resampled, y_resampled

    except ImportError:
        print("imbalanced-learn not installed. Install with: pip install imbalanced-learn")
        print("Returning original data without ADASYN")
        return X_train, y_train


def apply_random_undersampling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply random undersampling to majority class

    Args:
        X_train: Training features
        y_train: Training target
        sampling_strategy: Ratio of majority to minority (0.5 = 2:1 ratio)
        random_state: Random seed

    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    try:
        from imblearn.under_sampling import RandomUnderSampler

        print(f"Applying Random Undersampling with sampling_strategy={sampling_strategy}...")
        print(f"Before undersampling - Class 0: {(y_train == 0).sum()}, Class 1: {(y_train == 1).sum()}")

        rus = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )

        X_resampled, y_resampled = rus.fit_resample(X_train, y_train)

        # Convert back to DataFrame/Series
        X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled, name=y_train.name)

        print(f"After undersampling - Class 0: {(y_resampled == 0).sum()}, Class 1: {(y_resampled == 1).sum()}")
        print(f"Dataset size reduced from {len(y_train)} to {len(y_resampled)} samples")

        return X_resampled, y_resampled

    except ImportError:
        print("imbalanced-learn not installed. Install with: pip install imbalanced-learn")
        print("Returning original data without undersampling")
        return X_train, y_train


def apply_smote_tomek(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    k_neighbors: int = 5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE + Tomek Links (combination of over and under sampling)

    SMOTE oversamples minority, then Tomek removes noisy boundary samples

    Args:
        X_train: Training features
        y_train: Training target
        sampling_strategy: Ratio for SMOTE oversampling
        k_neighbors: Number of neighbors for SMOTE
        random_state: Random seed

    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    try:
        from imblearn.combine import SMOTETomek

        print(f"Applying SMOTE + Tomek Links with sampling_strategy={sampling_strategy}...")
        print(f"Before - Class 0: {(y_train == 0).sum()}, Class 1: {(y_train == 1).sum()}")

        smote_tomek = SMOTETomek(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            n_jobs=-1
        )

        X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)

        # Convert back to DataFrame/Series
        X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled, name=y_train.name)

        print(f"After - Class 0: {(y_resampled == 0).sum()}, Class 1: {(y_resampled == 1).sum()}")

        return X_resampled, y_resampled

    except ImportError:
        print("imbalanced-learn not installed. Install with: pip install imbalanced-learn")
        print("Returning original data")
        return X_train, y_train


def get_sampling_method(method: str):
    """
    Get sampling function by name

    Args:
        method: One of ['smote', 'adasyn', 'undersample', 'smote_tomek', 'none']

    Returns:
        Sampling function or None
    """
    methods = {
        'smote': apply_smote,
        'adasyn': apply_adasyn,
        'undersample': apply_random_undersampling,
        'smote_tomek': apply_smote_tomek,
        'none': lambda X, y, **kwargs: (X, y)
    }

    return methods.get(method.lower())
