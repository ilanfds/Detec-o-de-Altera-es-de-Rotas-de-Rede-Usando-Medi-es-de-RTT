"""Utility functions for data loading and general operations"""

import ast
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple


def load_data(data_path: str = "data-challenge-2025-rnp") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, test and sample submission data

    Args:
        data_path: Path to the data directory

    Returns:
        Tuple of (train_df, test_df, sample_submission_df)
    """
    data_dir = Path(data_path)

    print("Loading data...")
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Sample submission shape: {sample_submission.shape}")

    return train_df, test_df, sample_submission


def parse_rtt_list(rtt_string: str) -> List[float]:
    """
    Parse RTT string list into actual Python list

    Args:
        rtt_string: String representation of RTT list, e.g., "[210.087, 215.3]"

    Returns:
        List of float RTT values
    """
    try:
        return ast.literal_eval(rtt_string)
    except (ValueError, SyntaxError):
        return []


def get_data_info(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """
    Print comprehensive information about the dataframe

    Args:
        df: DataFrame to analyze
        name: Name of the dataframe for display
    """
    print(f"\n{'='*60}")
    print(f"{name} Information")
    print(f"{'='*60}")
    print(f"Shape: {df.shape}")
    print(f"\nColumn Types:")
    print(df.dtypes)
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    print(f"\nBasic Statistics:")
    print(df.describe())

    if 'route_changed' in df.columns:
        print(f"\nTarget Distribution:")
        print(df['route_changed'].value_counts())
        print(f"Class Balance: {df['route_changed'].value_counts(normalize=True)}")


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Reduce memory usage of dataframe by downcasting numeric types

    Args:
        df: DataFrame to optimize
        verbose: Whether to print memory reduction info

    Returns:
        Optimized DataFrame
    """
    start_mem = df.memory_usage().sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage().sum() / 1024**2

    if verbose:
        print(f'Memory usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB '
              f'({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')

    return df
