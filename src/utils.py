"""
utils.py
--------
Utility functions for file management, dataset loading, and model persistence.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

import os
from pathlib import Path
from typing import List, Union, Any
import pandas as pd
import joblib


def get_project_root() -> Path:
    """
    Returns the root directory path of the project.
    
    Returns:
        Path: Absolute Path object pointing to project root directory.
    """
    return Path(__file__).resolve().parent.parent


def ensure_directories(dir_paths: List[Union[str, Path]]) -> None:
    """
    Ensures that specified directories exist, creating them if necessary.
    
    Args:
        dir_paths (List[Union[str, Path]]): List of directory paths to verify or create.
    """
    for dir_path in dir_paths:
        os.makedirs(dir_path, exist_ok=True)


def load_dataset(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Loads dataset from an Excel spreadsheet (.xlsx).
    
    Args:
        file_path (Union[str, Path]): Absolute or relative path to the Excel dataset file.
        
    Returns:
        pd.DataFrame: Loaded dataset as a pandas DataFrame.
        
    Raises:
        FileNotFoundError: If the specified Excel file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found at path: {path}")
    
    df = pd.read_excel(path)
    return df


def save_model(model: Any, file_path: Union[str, Path]) -> None:
    """
    Serializes and saves a trained machine learning estimator/pipeline to disk using joblib.
    
    Args:
        model (Any): Trained model estimator or scikit-learn Pipeline object.
        file_path (Union[str, Path]): Target output filepath for saving.
    """
    path = Path(file_path)
    ensure_directories([path.parent])
    joblib.dump(model, path)


def load_model(file_path: Union[str, Path]) -> Any:
    """
    Loads a serialized machine learning model or pipeline from disk.
    
    Args:
        file_path (Union[str, Path]): Path to the joblib serialized model.
        
    Returns:
        Any: Deserialized scikit-learn estimator or Pipeline.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at path: {path}")
    return joblib.load(path)
