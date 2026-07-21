"""
models.py
---------
Model instantiation, pipeline construction, and hyperparameter tuning functions.

Author: Balasubramaniyan M (Register No: 23MID0420)
Project: House Price Prediction using Machine Learning Regression Models
"""

from typing import Dict, Any, Tuple
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold


def build_model_pipeline(
    preprocessor: ColumnTransformer,
    model_type: str = 'multiple_linear',
    **kwargs: Any
) -> Pipeline:
    """
    Constructs an end-to-end scikit-learn Pipeline encapsulating preprocessing and model estimation.

    Args:
        preprocessor (ColumnTransformer): Preprocessing pipeline for scaling/imputation.
        model_type (str): Type of regression algorithm to encapsulate.
            Supported values: 'simple_linear', 'multiple_linear', 'polynomial', 'random_forest'.
        **kwargs: Hyperparameter overrides for estimators or polynomial degrees.

    Returns:
        Pipeline: Assembled end-to-end Machine Learning Pipeline.

    Raises:
        ValueError: If unsupported model_type string is supplied.
    """
    if model_type in ['simple_linear', 'multiple_linear']:
        estimator = LinearRegression()
        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', estimator)
        ])

    elif model_type == 'polynomial':
        degree = kwargs.get('degree', 2)
        interaction_only = kwargs.get('interaction_only', False)
        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('poly_features', PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)),
            ('regressor', LinearRegression())
        ])

    elif model_type == 'random_forest':
        n_estimators = kwargs.get('n_estimators', 100)
        max_depth = kwargs.get('max_depth', None)
        min_samples_split = kwargs.get('min_samples_split', 2)
        min_samples_leaf = kwargs.get('min_samples_leaf', 1)
        random_state = kwargs.get('random_state', 42)

        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1
        )

        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', estimator)
        ])

    else:
        raise ValueError(
            f"Invalid model_type '{model_type}'. Choose from 'simple_linear', "
            f"'multiple_linear', 'polynomial', or 'random_forest'."
        )


def tune_random_forest_grid_search(
    base_pipeline: Pipeline,
    param_grid: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    cv: int = 5,
    random_state: int = 42
) -> Tuple[Pipeline, Dict[str, Any], float]:
    """
    Executes GridSearchCV using K-Fold Cross Validation to discover optimal hyperparameters.

    Args:
        base_pipeline (Pipeline): Unfitted baseline Random Forest Pipeline.
        param_grid (Dict[str, Any]): Dictionary specifying hyperparameter search grid.
        X_train (Any): Training feature matrix.
        y_train (Any): Training target values.
        cv (int): Number of K-Fold validation splits (default 5).
        random_state (int): KFold shuffle seed.

    Returns:
        Tuple[Pipeline, Dict[str, Any], float]: Best estimator pipeline, best hyperparameter dict, best score.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    grid_search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=kfold,
        scoring='neg_root_mean_squared_error',
        n_jobs=1,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = -grid_search.best_score_  # Convert negative RMSE back to positive RMSE

    return best_pipeline, best_params, best_score
