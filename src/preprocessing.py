"""
preprocessing.py
----------------
Data preprocessing module featuring leakage-safe transformation pipelines.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def create_leakage_safe_preprocessor(
    numeric_features: List[str],
    categorical_features: Optional[List[str]] = None
) -> ColumnTransformer:
    """
    Creates a scikit-learn ColumnTransformer that encapsulates median imputation,
    standard scaling for numerical features, and one-hot encoding for categorical features.

    To strictly prevent data leakage, this transformer MUST only be fit on training data 
    (X_train) and subsequently applied via transform on validation/testing data (X_test).

    Args:
        numeric_features (List[str]): Names of numerical feature columns.
        categorical_features (Optional[List[str]]): Names of categorical feature columns.

    Returns:
        ColumnTransformer: Configured scikit-learn ColumnTransformer instance.
    """
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    transformers = [('num', numeric_pipeline, numeric_features)]

    if categorical_features and len(categorical_features) > 0:
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('cat', categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    return preprocessor


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits feature matrix X and target vector y into training and test sets.

    Args:
        X (pd.DataFrame): Independent features matrix.
        y (pd.Series): Target variable vector.
        test_size (float): Proportion of dataset to include in test split (default 0.20).
        random_state (int): Controls shuffling for reproducible splits (default 42).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test
