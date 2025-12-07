"""Advanced feature engineering module"""

import pandas as pd
import numpy as np
from typing import List


class FeatureEngineer:
    """Create advanced features for route change detection"""

    def __init__(self):
        self.fitted = False
        self.src_dst_stats = {}

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from date_index and seconds_since_start

        Args:
            df: DataFrame with temporal columns

        Returns:
            DataFrame with temporal features
        """
        print("Creating temporal features...")
        df = df.copy()

        # Time-based features
        if 'seconds_since_start' in df.columns:
            df['hours_since_start'] = df['seconds_since_start'] / 3600
            df['days_since_start'] = df['seconds_since_start'] / (3600 * 24)

        # Cyclical time features (if we have enough temporal granularity)
        if 'date_index' in df.columns:
            df['date_index_sin'] = np.sin(2 * np.pi * df['date_index'] / df['date_index'].max())
            df['date_index_cos'] = np.cos(2 * np.pi * df['date_index'] / df['date_index'].max())

        return df

    def create_src_dst_features(
        self, df: pd.DataFrame, train_df: pd.DataFrame = None
    ) -> pd.DataFrame:
        """
        Create aggregated features by source-destination pairs

        Args:
            df: DataFrame to add features to
            train_df: Training DataFrame to compute statistics (if processing test set)

        Returns:
            DataFrame with src-dst features
        """
        print("Creating source-destination pair features...")
        df = df.copy()

        # Use train_df for stats if provided (for test set), otherwise use df itself
        stats_df = train_df if train_df is not None else df

        # Group by source and destination
        src_dst_groups = stats_df.groupby(['tr_src', 'tr_dst'])

        # Compute aggregated statistics
        if not self.fitted or train_df is not None:
            self.src_dst_stats = {
                'rtt_mean_by_pair': src_dst_groups['rtt_mean'].mean().to_dict(),
                'rtt_std_by_pair': src_dst_groups['rtt_std'].mean().to_dict(),
                'route_change_rate': src_dst_groups['route_changed'].mean().to_dict()
                if 'route_changed' in stats_df.columns else {}
            }
            self.fitted = True

        # Apply statistics to current dataframe
        df['rtt_mean_by_pair'] = df.apply(
            lambda row: self.src_dst_stats['rtt_mean_by_pair'].get(
                (row['tr_src'], row['tr_dst']), df['rtt_mean'].median()
            ),
            axis=1
        )

        df['rtt_std_by_pair'] = df.apply(
            lambda row: self.src_dst_stats['rtt_std_by_pair'].get(
                (row['tr_src'], row['tr_dst']), df['rtt_std'].median()
            ),
            axis=1
        )

        # Deviation from pair's typical RTT
        df['rtt_deviation_from_pair'] = df['rtt_mean'] - df['rtt_mean_by_pair']
        df['rtt_deviation_ratio'] = df['rtt_mean'] / (df['rtt_mean_by_pair'] + 1e-6)

        return df

    def create_rtt_variability_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features related to RTT variability and stability (OPTIMIZED)

        Args:
            df: DataFrame with RTT features

        Returns:
            DataFrame with variability features
        """
        print("Creating RTT variability features...")
        df = df.copy()

        # Stability metrics (vectorized)
        df['rtt_stability'] = 1 / (df['rtt_cv'] + 1e-6)  # Inverse of CV
        df['rtt_consistency'] = df['rtt_std'] / (df['rtt_range'] + 1e-6)

        # Skewness and kurtosis (optimized with progress bar)
        print("  Computing skewness and kurtosis...")
        from tqdm import tqdm
        from scipy import stats

        def compute_moments(rtt_list):
            if len(rtt_list) <= 2:
                return [0.0, 0.0]
            try:
                return [stats.skew(rtt_list), stats.kurtosis(rtt_list)]
            except:
                return [0.0, 0.0]

        moments = df['all_rtts_parsed'].apply(compute_moments)
        df['rtt_skewness'] = moments.str[0]
        df['rtt_kurtosis'] = moments.str[1]

        return df

    def create_probe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from probe-related columns

        Args:
            df: DataFrame with probe columns

        Returns:
            DataFrame with probe features
        """
        print("Creating probe features...")
        df = df.copy()

        # Success rate
        if 'total_probes_sent' in df.columns and 'total_replies_last_hop' in df.columns:
            df['probe_success_rate'] = df['total_replies_last_hop'] / (
                df['total_probes_sent'] + 1e-6
            )

        # Probe efficiency
        if 'tr_attempts' in df.columns and 'rtt_count' in df.columns:
            df['probe_efficiency'] = df['rtt_count'] / (df['tr_attempts'] + 1e-6)

        return df

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between different feature groups

        Args:
            df: DataFrame with base features

        Returns:
            DataFrame with interaction features
        """
        print("Creating interaction features...")
        df = df.copy()

        # RTT and temporal interactions
        if 'rtt_mean' in df.columns and 'seconds_since_start' in df.columns:
            df['rtt_time_interaction'] = df['rtt_mean'] * np.log1p(df['seconds_since_start'])

        # RTT and probe interactions
        if 'rtt_std' in df.columns and 'probe_success_rate' in df.columns:
            df['rtt_probe_interaction'] = df['rtt_std'] * (1 - df['probe_success_rate'])

        return df

    def engineer_features(
        self, df: pd.DataFrame, train_df: pd.DataFrame = None, create_all: bool = True
    ) -> pd.DataFrame:
        """
        Complete feature engineering pipeline

        Args:
            df: DataFrame to engineer features for
            train_df: Training DataFrame for computing statistics (use when processing test)
            create_all: Whether to create all feature types

        Returns:
            DataFrame with engineered features
        """
        df = self.create_temporal_features(df)
        df = self.create_rtt_variability_features(df)
        df = self.create_probe_features(df)

        if create_all:
            df = self.create_src_dst_features(df, train_df)
            df = self.create_interaction_features(df)

        return df


def select_features(df: pd.DataFrame, feature_list: List[str] = None) -> pd.DataFrame:
    """
    Select specific features for modeling

    Args:
        df: DataFrame with all features
        feature_list: List of features to select (None = select all numeric)

    Returns:
        DataFrame with selected features
    """
    if feature_list is None:
        # Select all numeric columns except IDs and target
        exclude_cols = ['tr_id', 'route_changed', 'all_rtts', 'all_rtts_parsed']
        feature_list = [
            col for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]

    return df[feature_list]
