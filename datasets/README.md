# Dataset Documentation

## Overview
The dataset used in this project is the **Real Estate Valuation Data Set**, originally collected from Xindian District, New Taipei City, Taiwan. It provides historical housing transactions suitable for machine learning regression analysis.

## File Information
- **Filename:** `Real_estate_valuation_data.xlsx`
- **Format:** Microsoft Excel Spreadsheet (`.xlsx`)
- **Total Records:** 414 instances
- **Total Attributes:** 8 features (7 input features, 1 target variable)

## Feature Dictionary

| Column Name | Short Code | Data Type | Unit / Description |
| :--- | :--- | :--- | :--- |
| `No` | `No` | Integer | Transaction index number |
| `X1 transaction date` | `X1` | Float | Transaction date (e.g., 2013.250 = March 2013) |
| `X2 house age` | `X2` | Float | House age in years |
| `X3 distance to the nearest MRT station` | `X3` | Float | Distance to the nearest Mass Rapid Transit station (meters) |
| `X4 number of convenience stores` | `X4` | Integer | Number of convenience stores in the living circle on foot |
| `X5 latitude` | `X5` | Float | Geographic coordinate: latitude (degrees) |
| `X6 longitude` | `X6` | Float | Geographic coordinate: longitude (degrees) |
| `Y house price of unit area` | `Y` | Float | House price per unit area (10,000 NTD / Ping, where 1 Ping = 3.3 $m^2$) |

## Data Source & Citation
- **Source:** UCI Machine Learning Repository / Yeh, I-Cheng (2018).
- **Citation:** Yeh, I. C., & Hsu, T. K. (2018). Building real estate valuation models with comparative approach using machine learning techniques. *Journal of Real Estate Literature*, 26(1), 113-134.
