"""
visualization.py
----------------
Publication-quality plotting and chart generation utilities for real estate EDA and regression analysis.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

import os
from pathlib import Path
from typing import List, Optional, Union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set global publication visual style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11


def plot_correlation_heatmap(
    df: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    save_path: Optional[Union[str, Path]] = None
) -> None:
    """
    Plots and optionally saves a high-contrast correlation heatmap.

    Args:
        df (pd.DataFrame): Input dataset containing numeric columns.
        title (str): Plot title.
        save_path (Optional[Union[str, Path]]): Filepath destination to save graphic.
    """
    plt.figure(figsize=(10, 8), dpi=300)
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title(title, fontweight='bold', pad=15)
    plt.tight_layout()

    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_target_distribution(
    df: pd.DataFrame,
    target_col: str,
    save_path: Optional[Union[str, Path]] = None
) -> None:
    """
    Plots target variable histogram distribution with kernel density estimation (KDE).

    Args:
        df (pd.DataFrame): Dataset DataFrame.
        target_col (str): Column name of target variable.
        save_path (Optional[Union[str, Path]]): Filepath to save plot.
    """
    plt.figure(figsize=(8, 5), dpi=300)
    sns.histplot(df[target_col], kde=True, color='#2b5c8f', bins=30, edgecolor='white')
    
    mean_val = df[target_col].mean()
    median_val = df[target_col].median()
    
    plt.axvline(mean_val, color='#d9534f', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.2f}')
    plt.axvline(median_val, color='#5cb85c', linestyle='-', linewidth=1.5, label=f'Median: {median_val:.2f}')
    
    plt.title(f"Target Variable Distribution: {target_col}", fontweight='bold', pad=12)
    plt.xlabel("House Price per Unit Area (10,000 NTD/Ping)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Optional[Union[str, Path]] = None
) -> None:
    """
    Plots Actual vs. Predicted scatter plot with ideal 45-degree identity reference line.

    Args:
        y_true (np.ndarray): True ground values.
        y_pred (np.ndarray): Predicted target values.
        model_name (str): Name of model for title identification.
        save_path (Optional[Union[str, Path]]): Destination path.
    """
    plt.figure(figsize=(7, 6), dpi=300)
    plt.scatter(y_true, y_pred, alpha=0.6, color='#2b5c8f', edgecolors='none', s=40)
    
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction (y = x)')
    
    plt.title(f"Actual vs. Predicted - {model_name}", fontweight='bold', pad=12)
    plt.xlabel("Actual Price (10,000 NTD/Ping)")
    plt.ylabel("Predicted Price (10,000 NTD/Ping)")
    plt.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Optional[Union[str, Path]] = None
) -> None:
    """
    Generates Residual vs. Fitted plot to check for homoscedasticity and zero-mean residual assumption.

    Args:
        y_true (np.ndarray): True target values.
        y_pred (np.ndarray): Predicted values.
        model_name (str): Model name for plot header.
        save_path (Optional[Union[str, Path]]): Path to save graphic.
    """
    residuals = y_true - y_pred

    plt.figure(figsize=(7, 5), dpi=300)
    plt.scatter(y_pred, residuals, alpha=0.6, color='#d9534f', edgecolors='none', s=40)
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5)
    
    plt.title(f"Residual Plot - {model_name}", fontweight='bold', pad=12)
    plt.xlabel("Fitted Values (Predicted Price)")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.tight_layout()

    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    model_name: str = "Random Forest Regressor",
    save_path: Optional[Union[str, Path]] = None
) -> None:
    """
    Plots horizontal bar chart ranking feature importances.

    Args:
        feature_names (List[str]): Feature column titles.
        importances (np.ndarray): Gini/MDI feature importance scores.
        model_name (str): Title label.
        save_path (Optional[Union[str, Path]]): Target output path.
    """
    plt.figure(figsize=(8, 5), dpi=300)
    indices = np.argsort(importances)
    
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    plt.barh(range(len(indices)), sorted_importances, color='#2b5c8f', align='center')
    plt.yticks(range(len(indices)), sorted_features)
    plt.title(f"Feature Importance - {model_name}", fontweight='bold', pad=12)
    plt.xlabel("Relative Importance Score")
    plt.tight_layout()

    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
