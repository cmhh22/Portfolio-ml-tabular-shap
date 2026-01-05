# 📚 ML Methodology

## Overview

This document describes the machine learning methodology used in this project for predicting house prices using the Ames Housing dataset.

## 1. Problem Definition

### Objective
Predict the sale price of residential homes based on 79 explanatory variables describing various aspects of the property.

### Type of Problem
- **Task**: Regression
- **Target**: `SalePrice` (continuous, in USD)
- **Metric**: Root Mean Squared Error (RMSE) on log-transformed prices

### Success Criteria
- RMSE < 0.12 on log-transformed prices
- R² > 0.90
- Model must be interpretable (SHAP explanations)

---

## 2. Data Understanding

### Dataset Overview
| Property | Value |
|----------|-------|
| Training Samples | 1,460 |
| Test Samples | 1,459 |
| Features | 79 |
| Numerical Features | 36 |
| Categorical Features | 43 |

### Missing Value Strategy

| Category | Strategy | Rationale |
|----------|----------|-----------|
| Missing = "None" | Fill with "None" | Alley, Basement, Garage features where missing means absence |
| Numerical | Median imputation | Robust to outliers |
| Categorical | Mode imputation | Most common value |
| LotFrontage | KNN imputation | Based on neighborhood similarity |

### Outlier Treatment
- Removed: `GrLivArea > 4000` with low prices (per competition guidelines)
- Capped: Extreme values in continuous features at 1st/99th percentile

---

## 3. Feature Engineering

### 3.1 Aggregate Features
```python
# Total square footage
TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF

# Total bathrooms
TotalBath = FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath

# Total porch area
TotalPorchSF = WoodDeckSF + OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch
```

### 3.2 Age Features
```python
# House age
Age = CurrentYear - YearBuilt

# Remodel age
RemodAge = CurrentYear - YearRemodAdd

# Was remodeled indicator
WasRemodeled = 1 if YearRemodAdd > YearBuilt else 0
```

### 3.3 Quality Interactions
```python
# Quality-Area interaction
QualityArea = OverallQual * GrLivArea

# Overall score
OverallScore = OverallQual * OverallCond
```

### 3.4 Log Transformations
Applied to right-skewed features:
- `LotArea_Log`
- `GrLivArea_Log`
- `1stFlrSF_Log`
- `TotalBsmtSF_Log`
- `SalePrice_Log` (target)

### 3.5 Ordinal Encoding
Quality features encoded as ordered integers:
- `Ex=5, Gd=4, TA=3, Fa=2, Po=1, None=0`

---

## 4. Modeling Approach

### 4.1 Model Selection

| Model | RMSE (CV) | R² | Training Time |
|-------|-----------|-----|---------------|
| Ridge | 0.145 | 0.86 | <1s |
| Random Forest | 0.135 | 0.89 | ~10s |
| Gradient Boosting | 0.128 | 0.90 | ~15s |
| XGBoost | 0.124 | 0.91 | ~20s |
| **LightGBM** | **0.118** | **0.93** | ~15s |

### 4.2 Cross-Validation Strategy

```python
cv = KFold(n_splits=5, shuffle=True, random_state=42)
```

- 5-fold cross-validation
- Shuffled to ensure random splits
- Fixed random state for reproducibility

### 4.3 Hyperparameter Tuning

Used **Optuna** with 100 trials for Bayesian optimization.

**LightGBM Search Space:**
```python
{
    'n_estimators': [100, 1000],
    'max_depth': [3, 12],
    'learning_rate': [0.01, 0.3],
    'subsample': [0.6, 1.0],
    'colsample_bytree': [0.6, 1.0],
    'reg_alpha': [1e-8, 10.0],
    'reg_lambda': [1e-8, 10.0]
}
```

**Best Parameters Found:**
```python
{
    'n_estimators': 547,
    'max_depth': 6,
    'learning_rate': 0.048,
    'subsample': 0.82,
    'colsample_bytree': 0.76,
    'reg_alpha': 0.0024,
    'reg_lambda': 1.42
}
```

---

## 5. Model Interpretability (SHAP)

### 5.1 Why SHAP?
- **Consistency**: Same feature contribution regardless of model
- **Local + Global**: Explains individual predictions and overall patterns
- **Interactions**: Reveals feature dependencies

### 5.2 Key Findings

**Top 10 Features by SHAP Importance:**
1. OverallQual (0.32)
2. GrLivArea (0.28)
3. TotalBsmtSF (0.15)
4. GarageCars (0.12)
5. YearBuilt (0.11)
6. Neighborhood (0.09)
7. TotalBath (0.08)
8. ExterQual (0.07)
9. KitchenQual (0.06)
10. Fireplaces (0.05)

**Key Insights:**
1. **Quality matters most**: OverallQual has highest impact
2. **Size is linear**: GrLivArea has consistent positive effect
3. **Location premium**: Certain neighborhoods add $30-50k
4. **Age effects**: Newer homes have non-linear premium
5. **Garage saturation**: Effect diminishes after 2 cars

---

## 6. Evaluation Metrics

### Primary Metrics
- **RMSE** (Root Mean Squared Error): Primary metric
- **MAE** (Mean Absolute Error): Interpretable error
- **R²** (Coefficient of Determination): Explained variance

### Final Results
| Metric | Value |
|--------|-------|
| CV RMSE | 0.118 |
| CV MAE | 0.082 |
| CV R² | 0.93 |

---

## 7. Reproducibility

### Fixed Seeds
```python
random.seed(42)
numpy.random.seed(42)
```

### Version Control
- All preprocessing steps in versioned Pipeline
- Feature engineering documented and reproducible
- Model artifacts saved with metadata

### Dependencies
See `requirements.txt` for exact versions.

---

## 8. Future Improvements

1. **Stacking Ensemble**: Combine LightGBM + XGBoost + Ridge
2. **Target Encoding**: For high-cardinality categoricals
3. **Feature Selection**: Recursive Feature Elimination
4. **External Data**: Add geographic features (proximity to amenities)
5. **Time Features**: Model temporal price trends

---

## References

1. De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston Housing Data"
2. Lundberg, S. M. & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions"
3. Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System"
4. Ke, G. et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree"
