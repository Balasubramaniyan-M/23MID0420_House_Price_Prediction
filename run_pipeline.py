import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from src.utils import load_dataset, save_model, ensure_directories
from src.feature_engineering import add_engineered_features, select_feature_subsets
from src.preprocessing import create_leakage_safe_preprocessor, split_data
from src.models import build_model_pipeline, tune_random_forest_grid_search
from src.evaluation import evaluate_model, create_comparison_table
from src.visualization import (
    plot_correlation_heatmap, plot_target_distribution,
    plot_actual_vs_predicted, plot_residuals, plot_feature_importance
)

def main():
    print("=== Pipeline Execution Started ===")
    images_dir = PROJECT_ROOT / 'images'
    results_dir = PROJECT_ROOT / 'results'
    ensure_directories([images_dir, results_dir])

    # 1. Load Dataset
    data_path = PROJECT_ROOT / 'datasets' / 'Real_estate_valuation_data.xlsx'
    raw_df = load_dataset(data_path)
    print(f"Dataset Loaded. Shape: {raw_df.shape}")

    target_col = [c for c in raw_df.columns if 'house price' in c.lower() or 'y' in c.lower()][0]
    
    # Generate EDA Plots
    plot_target_distribution(raw_df, target_col, images_dir / 'target_distribution.png')
    plot_correlation_heatmap(raw_df, "Taiwan Real Estate Feature Correlation", images_dir / 'correlation_heatmap.png')

    # Feature Engineering
    df_engineered = add_engineered_features(raw_df)
    X, y = select_feature_subsets(df_engineered, target_col=target_col)

    # Train Test Split
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=42)
    print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")

    num_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    preprocessor = create_leakage_safe_preprocessor(numeric_features=num_features)

    # Benchmark Dictionary
    results_dict = {}

    # --- 1. Simple Linear Regression (Using distance to MRT) ---
    mrt_col = [c for c in num_features if 'distance' in c.lower() or 'mrt' in c.lower()][0]
    prep_simple = create_leakage_safe_preprocessor(numeric_features=[mrt_col])
    slr_pipeline = build_model_pipeline(prep_simple, model_type='simple_linear')
    slr_pipeline.fit(X_train[[mrt_col]], y_train)
    slr_eval = evaluate_model(slr_pipeline, X_train[[mrt_col]], y_train, X_test[[mrt_col]], y_test, num_features=1)
    results_dict['Simple Linear Regression'] = slr_eval['Test']
    
    slr_pred = slr_pipeline.predict(X_test[[mrt_col]])
    plot_actual_vs_predicted(y_test.values, slr_pred, "Simple Linear Regression", images_dir / 'slr_actual_vs_pred.png')
    plot_residuals(y_test.values, slr_pred, "Simple Linear Regression", images_dir / 'slr_residuals.png')

    # --- 2. Multiple Linear Regression ---
    mlr_pipeline = build_model_pipeline(preprocessor, model_type='multiple_linear')
    mlr_pipeline.fit(X_train, y_train)
    mlr_eval = evaluate_model(mlr_pipeline, X_train, y_train, X_test, y_test, num_features=len(num_features))
    results_dict['Multiple Linear Regression'] = mlr_eval['Test']
    
    mlr_pred = mlr_pipeline.predict(X_test)
    plot_actual_vs_predicted(y_test.values, mlr_pred, "Multiple Linear Regression", images_dir / 'mlr_actual_vs_pred.png')
    plot_residuals(y_test.values, mlr_pred, "Multiple Linear Regression", images_dir / 'mlr_residuals.png')

    # --- 3. Polynomial Regression (Degree 2) ---
    poly_pipeline = build_model_pipeline(preprocessor, model_type='polynomial', degree=2)
    poly_pipeline.fit(X_train, y_train)
    poly_eval = evaluate_model(poly_pipeline, X_train, y_train, X_test, y_test, num_features=len(num_features))
    results_dict['Polynomial Regression (Degree 2)'] = poly_eval['Test']
    
    poly_pred = poly_pipeline.predict(X_test)
    plot_actual_vs_predicted(y_test.values, poly_pred, "Polynomial Regression", images_dir / 'poly_actual_vs_pred.png')
    plot_residuals(y_test.values, poly_pred, "Polynomial Regression", images_dir / 'poly_residuals.png')

    # --- 4. Baseline Random Forest Regression ---
    rf_pipeline = build_model_pipeline(preprocessor, model_type='random_forest', n_estimators=100, random_state=42)
    rf_pipeline.fit(X_train, y_train)
    rf_eval = evaluate_model(rf_pipeline, X_train, y_train, X_test, y_test, num_features=len(num_features))
    results_dict['Random Forest Regressor (Default)'] = rf_eval['Test']

    # --- 5. Hyperparameter Tuning (GridSearchCV RF) ---
    param_grid = {
        'regressor__n_estimators': [50, 100],
        'regressor__max_depth': [10, 20],
        'regressor__min_samples_split': [2]
    }
    best_rf_pipeline, best_params, best_score = tune_random_forest_grid_search(
        rf_pipeline, param_grid, X_train, y_train, cv=5
    )
    tuned_rf_eval = evaluate_model(best_rf_pipeline, X_train, y_train, X_test, y_test, num_features=len(num_features))
    results_dict['Tuned Random Forest Regressor'] = tuned_rf_eval['Test']

    tuned_rf_pred = best_rf_pipeline.predict(X_test)
    plot_actual_vs_predicted(y_test.values, tuned_rf_pred, "Tuned Random Forest", images_dir / 'rf_actual_vs_pred.png')
    plot_residuals(y_test.values, tuned_rf_pred, "Tuned Random Forest", images_dir / 'rf_residuals.png')

    # Save Feature Importance plot for Random Forest
    rf_estimator = best_rf_pipeline.named_steps['regressor']
    importances = rf_estimator.feature_importances_
    plot_feature_importance(num_features, importances, "Tuned Random Forest", images_dir / 'feature_importance.png')

    # Save Best Model
    save_model(best_rf_pipeline, results_dir / 'best_house_price_model.joblib')
    print("Best Model Serialized to results/best_house_price_model.joblib")

    # Benchmarks summary
    comp_df = create_comparison_table(results_dict)
    comp_df.to_csv(results_dir / 'model_comparison_metrics.csv')
    print("\n=== BENCHMARK COMPARISON TABLE ===")
    print(comp_df.to_string())

    print("\n=== Pipeline Execution Completed Successfully ===")

if __name__ == '__main__':
    main()
