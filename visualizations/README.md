# 📊 Visualizations

This directory contains all generated visualizations from the ML pipeline.

## SHAP Visualizations

| File | Description |
|------|-------------|
| `shap_summary.png` | Global feature importance with SHAP values distribution |
| `shap_waterfall.png` | Individual prediction explanation |
| `shap_dependence.png` | Feature dependence and interactions |
| `shap_force.html` | Interactive force plot |

## Model Visualizations

| File | Description |
|------|-------------|
| `feature_importance.png` | Built-in model feature importance (LightGBM) |
| `model_comparison.png` | Cross-validation results across models |
| `residual_plot.png` | Residual analysis |
| `prediction_vs_actual.png` | Model predictions vs actual values |

## EDA Visualizations

| File | Description |
|------|-------------|
| `correlation_matrix.png` | Feature correlations heatmap |
| `target_distribution.png` | SalePrice distribution (original and log) |
| `missing_values.png` | Missing data patterns |

## How to Generate

All visualizations are generated automatically by running the notebooks:

```bash
# Run EDA notebook
jupyter nbconvert --execute notebooks/01_eda.ipynb

# Run modeling notebook
jupyter nbconvert --execute notebooks/02_modeling.ipynb
```

Or use the main script:
```bash
python main.py --mode train
python main.py --mode shap
```

## Sample Outputs

### SHAP Summary Plot
Shows the impact of each feature on model predictions:
- X-axis: SHAP value (impact on prediction)
- Color: Feature value (red=high, blue=low)
- Features sorted by importance

### SHAP Waterfall Plot
Explains a single prediction:
- Shows how each feature pushes the prediction
- From base value to final prediction

### Feature Importance
Built-in LightGBM importance metrics:
- Based on split gain
- Higher = more important for predictions
