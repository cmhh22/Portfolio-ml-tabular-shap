# 📓 Notebooks

This directory contains the Jupyter notebooks for the ML pipeline.

## Notebooks

| Notebook | Description | Status |
|----------|-------------|--------|
| `01_eda.ipynb` | Exploratory Data Analysis | ✅ |
| `02_modeling.ipynb` | Full ML Pipeline with SHAP | ✅ |

## Running Notebooks

```bash
# From project root
jupyter notebook notebooks/02_modeling.ipynb

# Or use JupyterLab
jupyter lab

# Or use VS Code with Jupyter extension
code notebooks/02_modeling.ipynb
```

## Notebook Contents

### 01_eda.ipynb - Exploratory Data Analysis
- 📊 Data loading and overview
- ❓ Missing value analysis and patterns
- 📈 Target variable distribution
- 🔗 Correlation analysis with SalePrice
- 📉 Outlier detection
- 🏠 Neighborhood price analysis
- ⭐ Quality features impact

### 02_modeling.ipynb ⭐ - Full ML Pipeline
1. **Setup & Data Loading**
2. **Data Preprocessing** (missing values, encoding)
3. **Feature Engineering** (aggregates, age features, log transforms)
4. **Model Comparison** (Ridge, Random Forest, XGBoost, LightGBM)
5. **Hyperparameter Tuning** with Optuna (50+ trials)
6. **Final Model Training** 
7. **SHAP Interpretability Analysis**
   - Summary plots
   - Waterfall plots
   - Dependence plots
   - Feature interactions
8. **Model Evaluation & Saving**

## Output Visualizations

After running the notebooks, visualizations are saved to `visualizations/`:
- `shap_summary.png`
- `shap_waterfall.png`
- `feature_importance.png`
- `correlation_matrix.png`
- `target_distribution.png`

## Requirements

Make sure to install dependencies first:
```bash
pip install -r requirements.txt
```
