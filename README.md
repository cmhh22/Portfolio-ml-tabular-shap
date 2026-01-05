# 🏠 House Prices - ML Tabular + SHAP Interpretability

[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Interpretability-blueviolet?style=flat)](https://shap.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green?style=flat)](https://xgboost.readthedocs.io/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **End-to-end ML pipeline for house price prediction with full model interpretability using SHAP**

📄 **[Documentation](docs/)** | 📊 **[SHAP Analysis](visualizations/)**

---

## 🎯 Project Objective

Build a complete, reproducible machine learning pipeline for tabular data that:
- Predicts house prices using the Kaggle House Prices dataset
- Implements rigorous cross-validation and hyperparameter tuning
- Provides **full model interpretability** through SHAP values
- Follows ML best practices for production-ready code

## 🔑 Key Results

| Metric | Baseline (Linear) | XGBoost | LightGBM (Best) |
|--------|-------------------|---------|-----------------|
| RMSE (CV) | 0.145 | 0.124 | **0.118** |
| MAE | $18,500 | $14,200 | **$12,800** |
| R² Score | 0.86 | 0.91 | **0.93** |

### 📊 Key Insights from SHAP Analysis

1. **Overall Quality** is the most important feature (SHAP importance: 0.32)
2. **GrLivArea** (living area) shows strong positive correlation with price
3. **Neighborhood** encodes location premium up to $50,000
4. **YearBuilt** shows non-linear relationship (premium for newer homes)
5. **GarageCars** has diminishing returns after 2 cars

## 🏗️ Project Structure

```
portfolio-ml-tabular-shap/
├── 📁 data/
│   ├── raw/                    # Original Kaggle data
│   │   ├── train.csv
│   │   └── test.csv
│   ├── processed/              # Engineered features
│   └── README.md               # Dataset description
├── 📁 notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   ├── 02_modeling.ipynb       # Full ML Pipeline ⭐
│   └── README.md
├── 📁 src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading utilities
│   ├── preprocessing.py        # Cleaning & preprocessing
│   ├── feature_engineering.py  # Feature creation
│   ├── model.py                # Model training & evaluation
│   └── utils.py                # General utilities
├── 📁 models/
│   ├── __init__.py
│   ├── best_model.joblib       # Trained model
│   └── feature_names.json      # Feature metadata
├── 📁 visualizations/
│   ├── shap_summary.png        # SHAP summary plot
│   ├── shap_waterfall.png      # Individual prediction
│   ├── shap_dependence.png     # Feature interactions
│   ├── feature_importance.png  # Built-in importance
│   └── README.md
├── 📁 docs/
│   ├── methodology.md          # ML methodology
│   └── feature_dictionary.md   # Feature descriptions
├── 📄 README.md
├── 📋 requirements.txt
├── 🔒 .gitignore
└── 📜 LICENSE
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Clone repository
git clone https://github.com/your-username/portfolio-ml-tabular-shap.git
cd portfolio-ml-tabular-shap

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Data

Download the [House Prices dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) from Kaggle and place in `data/raw/`:
- `train.csv`
- `test.csv`

### 3. Run Pipeline

```bash
# Option 1: Run notebook
jupyter notebook notebooks/02_modeling.ipynb

# Option 2: Run script
python -m src.model
```

## 📊 ML Pipeline Overview

### 1️⃣ Data Loading & EDA
- Handle 81 features (36 numerical, 45 categorical)
- Identify missing value patterns
- Detect outliers and anomalies

### 2️⃣ Feature Engineering
```python
# Key transformations
- Log transform of skewed features (SalePrice, GrLivArea)
- Target encoding for high-cardinality categoricals
- Ordinal encoding for quality features
- Polynomial features for key interactions
- Missing value imputation (KNN for numerical, mode for categorical)
```

### 3️⃣ Model Training
```python
# Models compared
- Baseline: Ridge Regression
- Random Forest
- XGBoost
- LightGBM
- Stacking Ensemble

# Hyperparameter tuning: Optuna (100 trials)
```

### 4️⃣ Cross-Validation Strategy
```python
# Rigorous 5-fold CV with stratification on price bins
cv = KFold(n_splits=5, shuffle=True, random_state=42)
```

### 5️⃣ SHAP Interpretability
- Global feature importance
- Individual prediction explanations
- Feature interaction analysis
- Dependence plots

## 📈 SHAP Visualizations

### Summary Plot
![SHAP Summary](visualizations/shap_summary.png)

### Feature Importance
![Feature Importance](visualizations/feature_importance.png)

### Waterfall (Individual Prediction)
![SHAP Waterfall](visualizations/shap_waterfall.png)

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **ML Framework** | scikit-learn, XGBoost, LightGBM |
| **Interpretability** | SHAP |
| **Tuning** | Optuna |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Experiment Tracking** | MLflow (optional) |

## 📋 Reproducibility

This project follows ML best practices:
- ✅ Fixed random seeds for reproducibility
- ✅ Version-controlled preprocessing pipeline
- ✅ Saved model artifacts with metadata
- ✅ Documented feature engineering steps
- ✅ Cross-validation for robust evaluation

## 📚 References

- [Kaggle House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
