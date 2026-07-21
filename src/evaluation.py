"""
evaluation.py
-------------
Evaluation metrics calculation and benchmark comparison utilities for regression models.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, p: int) -> Dict[str, float]:
    """
    Calculates key regression metrics: MAE, MSE, RMSE, R2, and Adjusted R2.

    Mathematical formulation for Adjusted R2:
    $$R^2_{adj} = 1 - \\left[ \\frac{(1 - R^2)(n - 1)}{n - p - 1} \\right]$$
    where n = sample count, p = number of predictor variables.

    Args:
        y_true (np.ndarray): Actual ground truth target values.
        y_pred (np.ndarray): Model predicted target values.
        p (int): Number of independent predictors/features in model.

    Returns:
        Dict[str, float]: Dictionary containing computed evaluation metrics.
    """
    n = len(y_true)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # Calculate Adjusted R2
    if n > p + 1:
        adj_r2 = 1.0 - ((1.0 - r2) * (n - 1.0) / (n - p - 1.0))
    else:
        adj_r2 = r2

    return {
        'MAE': float(np.round(mae, 4)),
        'MSE': float(np.round(mse, 4)),
        'RMSE': float(np.round(rmse, 4)),
        'R2_Score': float(np.round(r2, 4)),
        'Adjusted_R2': float(np.round(adj_r2, 4))
    }


def evaluate_model(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    num_features: int
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates fitted pipeline on both training and test datasets to measure generalizability and variance.

    Args:
        pipeline (Any): Fitted scikit-learn Pipeline object.
        X_train (pd.DataFrame): Training feature dataset.
        y_train (pd.Series): Training target Series.
        X_test (pd.DataFrame): Test feature dataset.
        y_test (pd.Series): Test target Series.
        num_features (int): Number of input feature variables used.

    Returns:
        Dict[str, Dict[str, float]]: Nested metrics dictionary for 'Train' and 'Test'.
    """
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_metrics = calculate_metrics(y_train.values, y_train_pred, p=num_features)
    test_metrics = calculate_metrics(y_test.values, y_test_pred, p=num_features)

    return {
        'Train': train_metrics,
        'Test': test_metrics
    }


def create_comparison_table(results_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Converts nested evaluation metrics dictionary into a formatted comparison DataFrame.

    Args:
        results_dict (Dict[str, Dict[str, float]]): Mapping model names to their Test metrics.

    Returns:
        pd.DataFrame: Formatted benchmark comparison DataFrame sorted by Test R2_Score.
    """
    df_results = pd.DataFrame.from_dict(results_dict, orient='index')
    if 'R2_Score' in df_results.columns:
        df_results = df_results.sort_values(by='R2_Score', ascending=False)
    return df_results
