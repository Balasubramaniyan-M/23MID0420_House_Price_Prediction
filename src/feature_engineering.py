"""
feature_engineering.py
-----------------------
Domain-specific feature transformation and engineering routines for house price dataset.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies domain-specific feature engineering transformations to the raw real estate dataset.
    
    Transformations applied:
    1. Log transformation of distance to nearest MRT station to reduce skewness.
    2. Convenience store density relative to MRT distance.
    3. Binary indicator for newly constructed buildings (age <= 5 years).
    4. Transaction year and approximate transaction month extraction from fractional transaction date.

    Args:
        df (pd.DataFrame): Raw DataFrame containing Taiwan real estate data.

    Returns:
        pd.DataFrame: Transformed DataFrame with newly appended engineered features.
    """
    df_engineered = df.copy()

    # Column identification
    mrt_col = [c for c in df_engineered.columns if 'distance' in c.lower() or 'x3' in c.lower()][0]
    stores_col = [c for c in df_engineered.columns if 'convenience' in c.lower() or 'x4' in c.lower()][0]
    age_col = [c for c in df_engineered.columns if 'age' in c.lower() or 'x2' in c.lower()][0]
    date_col = [c for c in df_engineered.columns if 'date' in c.lower() or 'x1' in c.lower()][0]

    # 1. Log transform of distance to MRT
    df_engineered['log_distance_mrt'] = np.log1p(df_engineered[mrt_col])

    # 2. Store density interaction
    df_engineered['store_mrt_ratio'] = df_engineered[stores_col] / (df_engineered['log_distance_mrt'] + 1.0)

    # 3. Categorical age grouping
    df_engineered['is_new_property'] = (df_engineered[age_col] <= 5.0).astype(int)

    # 4. Temporal features
    df_engineered['transaction_year'] = df_engineered[date_col].astype(int)
    
    return df_engineered


def select_feature_subsets(
    df: pd.DataFrame, target_col: str = 'Y house price of unit area'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates independent feature matrix X from dependent target vector y, excluding ID index columns.

    Args:
        df (pd.DataFrame): Input DataFrame.
        target_col (str): Column name of target variable.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (X feature DataFrame, y target Series)
    """
    # Exclude identifier column if present
    drop_cols = [col for col in df.columns if col.lower() in ['no', 'id', target_col.lower()]]
    if target_col in df.columns:
        drop_cols.append(target_col)
    
    X = df.drop(columns=list(set(drop_cols)))
    y = df[target_col]
    return X, y
