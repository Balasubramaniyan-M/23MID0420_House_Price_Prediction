# House Price Prediction using Machine Learning Regression Models

![Project Banner](https://img.shields.io/badge/Machine%20Learning-House%20Price%20Prediction-2b5c8f?style=for-the-badge&logo=scikitlearn&logoColor=white)

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Code Style: PEP8](https://img.shields.io/badge/code%20style-PEP8-000000.svg?style=flat-square)](https://www.python.org/dev/peps/pep-0008/)

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Problem Statement & Objectives](#-problem-statement--objectives)
- [Workflow Architecture](#-workflow-architecture)
- [Repository Structure](#-repository-structure)
- [Dataset Summary](#-dataset-summary)
- [Installation & Setup](#-installation--setup)
- [Notebook Descriptions](#-notebook-descriptions)
- [Machine Learning Models & Formulations](#-machine-learning-models--formulations)
- [Benchmark Results & Model Evaluation](#-benchmark-results--model-evaluation)
- [Hyperparameter Tuning & Feature Importance](#-hyperparameter-tuning--feature-importance)
- [Visualizations](#-visualizations)
- [Key Engineering Insights](#-key-engineering-insights)
- [Future Scope](#-future-scope)
- [Author & Metadata](#-author--metadata)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 📖 Project Overview
This repository contains an production-grade, end-to-end Machine Learning pipeline for predicting unit real estate valuation prices ($\text{10,000 NTD / Ping}$) using historical housing transaction data from Xindian District, New Taipei City, Taiwan. 

The project strictly adheres to open-source maintainer guidelines, featuring PEP-8 compliant modular code, leakage-safe `ColumnTransformer` preprocessing pipelines, rigorous 5-fold cross-validated hyperparameter optimization, and comprehensive model benchmarking.

---

## 🎯 Problem Statement & Objectives

### Problem Statement
Real estate valuation is influenced by multi-dimensional spatial, structural, and temporal attributes. Manual property appraisal is often prone to subjective bias, latency, and estimation error. Developing accurate, transparent, and reproducible automated valuation models (AVMs) enables buyers, financial lending institutions, and real estate developers to estimate property prices with statistical confidence.

### Objectives
1. **Exploratory Data Analysis (EDA):** Diagnose feature distributions, skewness, collinearity, and spatial dependencies.
2. **Leakage-Safe Preprocessing:** Build scikit-learn preprocessing pipelines (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) fitted exclusively on training sets to eliminate data leakage.
3. **Regression Modeling:** Implement and compare Simple Linear, Multiple Linear, Polynomial (Degree 2), and Random Forest regression architectures.
4. **Hyperparameter Tuning:** Optimize ensemble models using 5-Fold Cross-Validation (`GridSearchCV`).
5. **Model Serialization & Deployment:** Persist champion model pipelines for instant inference.

---

## 🔄 Workflow Architecture

```mermaid
flowchart TD
    A[Raw Real Estate Dataset .xlsx] --> B[Data Inspection & EDA]
    B --> C[Feature Engineering & Selection]
    C --> D[Strict 80/20 Train-Test Split]
    D --> E[Leakage-Safe Preprocessing Pipeline]
    E --> F1[Simple Linear Regression]
    E --> F2[Multiple Linear Regression]
    E --> F3[Polynomial Regression]
    E --> F4[Random Forest Regressor]
    F4 --> G[5-Fold Cross Validation GridSearchCV]
    F1 & F2 & F3 & G --> H[Benchmark Evaluation Metrics]
    G --> I[Model Serialization .joblib]
```

---

## 📂 Repository Structure

```
23MID0420_House_Price_Prediction
│
├── README.md                              # Open-source project documentation
├── LICENSE                                # MIT Open Source License
├── requirements.txt                       # Project dependencies
├── .gitignore                             # Git ignore configuration
│
├── datasets/                              # Raw and documented datasets
│   ├── README.md                          # Detailed dataset schema documentation
│   └── Real_estate_valuation_data.xlsx    # Primary dataset file (414 rows, 8 cols)
│
├── notebooks/                             # Executed end-to-end Jupyter Notebooks
│   ├── 01_Required_Libraries.ipynb       # Environment setup & inspection
│   ├── 02_EDA.ipynb                       # Comprehensive EDA & distributions
│   ├── 03_Leakage_Safe_Preprocessing.ipynb# Preprocessing & leakage prevention
│   ├── 04_Regression_Models.ipynb        # Model implementations & evaluation
│   └── 05_Hyperparameter_Tuning.ipynb     # Grid Search tuning & serialization
│
├── src/                                   # Production-level Python source package
│   ├── preprocessing.py                   # Leakage-safe ColumnTransformers & splitters
│   ├── models.py                          # Pipeline factories & GridSearch tuners
│   ├── evaluation.py                      # MAE, MSE, RMSE, R2, Adj R2 calculators
│   ├── visualization.py                   # Seaborn/Matplotlib chart routines
│   ├── feature_engineering.py             # Feature creation & log transforms
│   └── utils.py                           # Dataset loading & joblib persistence
│
├── images/                                # Generated high-resolution diagnostic plots
├── reports/                               # Project evaluation reports
├── results/                               # Benchmark tables & serialized model binaries
└── assets/                                # Visual assets & project banners
```

---

## 📊 Dataset Summary

- **Source:** UCI Machine Learning Repository / Taiwan Real Estate Valuation Dataset.
- **Records:** 414 historical housing transactions.
- **Attributes:** 7 input features, 1 continuous target variable.

| Column Name | Short Code | Data Type | Unit / Description |
| :--- | :--- | :--- | :--- |
| `No` | `No` | Integer | Transaction index identifier |
| `X1 transaction date` | `X1` | Float | Transaction date (e.g. 2013.250 = March 2013) |
| `X2 house age` | `X2` | Float | Property age in years |
| `X3 distance to the nearest MRT station` | `X3` | Float | Proximity to Mass Rapid Transit station (meters) |
| `X4 number of convenience stores` | `X4` | Integer | Number of convenience stores within walking circle |
| `X5 latitude` | `X5` | Float | Geographic latitude coordinate (degrees) |
| `X6 longitude` | `X6` | Float | Geographic longitude coordinate (degrees) |
| `Y house price of unit area` | `Y` | Float | Target: House price per unit area ($\text{10,000 NTD / Ping}$) |

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10+ installed on your operating system.
- Git version control system.

### Installation Steps
```bash
# 1. Clone repository
git clone https://github.com/BalasubramaniyanM/23MID0420_House_Price_Prediction.git
cd 23MID0420_House_Price_Prediction

# 2. Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install required packages
pip install -r requirements.txt
```

---

## 📓 Notebook Descriptions

1. **`01_Required_Libraries.ipynb`**: Setup verification, environment package printouts, raw dataset loading, and structural metadata inspection.
2. **`02_EDA.ipynb`**: Complete exploratory data analysis including missing value checks, summary stats, KDE distribution plots, feature scatter plots, correlation heatmaps, boxplots, and skewness calculations.
3. **`03_Leakage_Safe_Preprocessing.ipynb`**: Mathematical explanation of data leakage, strict train-test splitting before transformation, and fitting scikit-learn `ColumnTransformer` pipelines strictly on `X_train`.
4. **`04_Regression_Models.ipynb`**: Implementation of Simple Linear, Multiple Linear, Polynomial (Degree 2), and Random Forest Regressors complete with LaTeX formulas, training, evaluation, residual plots, and benchmark tables.
5. **`05_Hyperparameter_Tuning.ipynb`**: 5-Fold Cross Validation using `GridSearchCV`, feature importance analysis, champion model serialization (`best_house_price_model.joblib`), and inference verification.

---

## 🧮 Machine Learning Models & Formulations

### 1. Simple Linear Regression
$$y = \beta_0 + \beta_1 x + \epsilon$$
Single predictor model using proximity to MRT station (`X3`).

### 2. Multiple Linear Regression (Ordinary Least Squares)
$$y = \beta_0 + \sum_{j=1}^{p} \beta_j x_j + \epsilon \quad \implies \quad \boldsymbol{\hat{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
Multi-variable linear estimator combining all spatial, structural, and temporal predictors.

### 3. Polynomial Regression (Degree 2)
$$y = \beta_0 + \sum_{j=1}^{p} \beta_j x_j + \sum_{j=1}^{p} \sum_{k=j}^{p} \beta_{jk} x_j x_k + \epsilon$$
Constructs second-degree interaction terms to model non-linear spatial gradients.

### 4. Random Forest Regressor
$$\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})$$
Ensemble meta-estimator averaging predictions across 100 de-correlated decision trees fitted on bootstrap samples.

---

## 📈 Benchmark Results & Model Evaluation

The models were evaluated on an isolated 20% test dataset ($N_{test} = 83$). Metrics include Mean Absolute Error ($\text{MAE}$), Mean Squared Error ($\text{MSE}$), Root Mean Squared Error ($\text{RMSE}$), Coefficient of Determination ($R^2$), and Adjusted $R^2$.

| Model Architecture | MAE ($\downarrow$) | MSE ($\downarrow$) | RMSE ($\downarrow$) | $R^2$ Score ($\uparrow$) | Adjusted $R^2$ ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multiple Linear Regression** | **4.5353** | **33.6540** | **5.8012** | **0.8410** | **0.8189** |
| **Random Forest Regressor (Default)** | 4.8586 | 37.8144 | 6.1493 | 0.8214 | 0.7966 |
| **Tuned Random Forest Regressor** | 4.8830 | 38.1977 | 6.1804 | 0.8196 | 0.7945 |
| **Polynomial Regression (Degree 2)** | 5.2049 | 43.8242 | 6.6200 | 0.7930 | 0.7642 |
| **Simple Linear Regression** | 5.8319 | 57.1220 | 7.5579 | 0.7302 | 0.7268 |

> **Key Finding:** Multiple Linear Regression achieved the top performance ($R^2 = 0.8410$, $\text{RMSE} = 5.8012$), outperforming non-linear polynomial expansion which suffered from slight variance inflation on unseen data.

---

## 🖼️ Visualizations

### Target Variable Distribution
![Target Distribution](images/target_distribution.png)

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### Actual vs. Predicted (Multiple Linear Regression)
![Actual vs Predicted MLR](images/mlr_actual_vs_pred.png)

### Feature Importance (Tuned Random Forest)
![Feature Importance](images/feature_importance.png)

---

## 💡 Key Engineering Insights

1. **Distance to MRT Proximity:** Distance to nearest MRT station (`X3`) and its log-transformed variant exhibit strong inverse correlation with unit house prices ($\text{Corr} = -0.67$). Proximity to mass transit serves as the single strongest valuation driver.
2. **Convenience Store Density:** Number of convenience stores (`X4`) exhibits a positive linear correlation ($\text{Corr} = +0.57$), indicating high commercial accessibility increases residential demand.
3. **Data Leakage Isolation:** Encapsulating feature scaling inside `ColumnTransformer` pipelines strictly fitted on `X_train` ensured zero data leakage during evaluation.

---

## 🚀 Future Scope
- Incorporate spatial clustering algorithms (DBSCAN / K-Means) on latitude-longitude coordinates to capture localized neighborhood effects.
- Implement gradient boosted trees (XGBoost, LightGBM, CatBoost) to test further non-linear ensemble gains.
- Build a FastAPI / Flask web application with Docker containerization for real-time model deployment.

---

## 👨‍💻 Author & Metadata

- **Student Name:** Balasubramaniyan M
- **Register Number:** 23MID0420
- **Degree:** M.Tech Integrated Data Science
- **Repository:** [`23MID0420_House_Price_Prediction`](https://github.com/BalasubramaniyanM/23MID0420_House_Price_Prediction)

---

## 📄 License
This project is open-source software licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements
- **UCI Machine Learning Repository:** For hosting the Taiwan Real Estate Valuation Dataset.
- **Scikit-Learn Community:** For providing robust data science tools and pipeline abstractions.
