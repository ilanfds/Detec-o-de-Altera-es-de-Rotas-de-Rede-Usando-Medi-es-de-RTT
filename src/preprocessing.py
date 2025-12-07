"""Data preprocessing module"""

import pandas as pd
import numpy as np
from typing import Tuple
from .utils import parse_rtt_list


class DataPreprocessor:
    """Preprocess raw data for modeling"""

    def __init__(self):
        self.fitted = False

    def parse_rtt_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse all_rtts column from string to list

        Args:
            df: DataFrame with all_rtts column

        Returns:
            DataFrame with parsed all_rtts
        """
        print(f"Parsing RTT lists for {len(df):,} rows...")
        from tqdm import tqdm
        tqdm.pandas(desc="Parsing RTT")

        df = df.copy()
        df['all_rtts_parsed'] = df['all_rtts'].progress_apply(parse_rtt_list)
        return df

    def extract_basic_rtt_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract basic statistical features from RTT lists (OPTIMIZED)

        Args:
            df: DataFrame with all_rtts_parsed column

        Returns:
            DataFrame with RTT features
        """
        print(f"Extracting basic RTT features for {len(df):,} rows...")
        df = df.copy()

        # Vectorized operations where possible
        print("  Computing counts...")
        df['rtt_count'] = df['all_rtts_parsed'].str.len()

        # For stats, we need to apply but can batch it
        print("  Computing statistics (this may take a minute)...")

        def compute_rtt_stats(rtt_list):
            """Compute all stats in one pass"""
            if len(rtt_list) == 0:
                return [np.nan] * 10

            arr = np.array(rtt_list)
            return [
                np.mean(arr),      # mean
                np.median(arr),    # median
                np.std(arr),       # std
                np.min(arr),       # min
                np.max(arr),       # max
                np.percentile(arr, 25),  # p25
                np.percentile(arr, 75),  # p75
            ]

        # Compute all stats in one apply (faster than multiple applies)
        from tqdm import tqdm
        tqdm.pandas(desc="Computing RTT stats")

        stats = df['all_rtts_parsed'].progress_apply(compute_rtt_stats)

        # Unpack stats
        df['rtt_mean'] = stats.str[0]
        df['rtt_median'] = stats.str[1]
        df['rtt_std'] = stats.str[2]
        df['rtt_min'] = stats.str[3]
        df['rtt_max'] = stats.str[4]
        df['rtt_p25'] = stats.str[5]
        df['rtt_p75'] = stats.str[6]

        # Derived features (vectorized)
        df['rtt_range'] = df['rtt_max'] - df['rtt_min']
        df['rtt_iqr'] = df['rtt_p75'] - df['rtt_p25']
        df['rtt_cv'] = df['rtt_std'] / df['rtt_mean']

        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset

        Args:
            df: DataFrame to process

        Returns:
            DataFrame with handled missing values
        """
        print("Handling missing values...")
        df = df.copy()

        # Fill numeric columns with median, or 0 if all NaN
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                # If median is NaN (all values are NaN), use 0
                if pd.isna(median_val):
                    df[col].fillna(0, inplace=True)
                else:
                    df[col].fillna(median_val, inplace=True)

        # Replace any remaining inf values
        df.replace([np.inf, -np.inf], 0, inplace=True)

        return df

    def remove_outliers(
        self, df: pd.DataFrame, columns: list = None, threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Remove outliers using z-score method

        Args:
            df: DataFrame to process
            columns: List of columns to check for outliers (default: all numeric)
            threshold: Z-score threshold for outlier detection

        Returns:
            DataFrame with outliers removed
        """
        print("Removing outliers...")
        df = df.copy()

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns

        for col in columns:
            if col in df.columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]

        return df

    def preprocess(
        self,
        df: pd.DataFrame,
        remove_outliers: bool = False,
        outlier_threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline

        Args:
            df: Raw DataFrame
            remove_outliers: Whether to remove outliers
            outlier_threshold: Z-score threshold for outlier removal

        Returns:
            Preprocessed DataFrame
        """
        df = self.parse_rtt_column(df)
        df = self.extract_basic_rtt_features(df)
        df = self.handle_missing_values(df)

        if remove_outliers:
            df = self.remove_outliers(df, threshold=outlier_threshold)

        self.fitted = True
        return df


def split_data(
    df: pd.DataFrame,
    target_col: str = 'route_changed',
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and validation sets

    Args:
        df: DataFrame with features and target
        target_col: Name of target column
        test_size: Proportion of data for validation
        random_state: Random seed

    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    from sklearn.model_selection import train_test_split

    # Separate features and target
    X = df.drop(columns=[target_col, 'all_rtts', 'all_rtts_parsed'], errors='ignore')
    y = df[target_col]

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")

    return X_train, X_val, y_train, y_val
