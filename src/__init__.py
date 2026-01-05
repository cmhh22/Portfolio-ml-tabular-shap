"""
ML Tabular + SHAP Interpretability Pipeline

A complete machine learning pipeline for tabular data with
full model interpretability using SHAP values.

Example usage:
    from src import DataLoader, Preprocessor, FeatureEngineer, ModelTrainer
    
    # Load data
    loader = DataLoader('data/raw')
    train_df, test_df = loader.load_data()
    
    # Preprocess
    preprocessor = Preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    # Feature engineering
    feature_engineer = FeatureEngineer()
    X_final = feature_engineer.fit_transform(X_processed)
    
    # Train model
    trainer = ModelTrainer(model_type='lightgbm')
    trainer.train(X_final, y)
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_loader import DataLoader, load_house_prices
from .preprocessing import Preprocessor, detect_outliers_iqr, get_missing_summary
from .feature_engineering import FeatureEngineer, get_feature_groups, select_features
from .model import ModelTrainer, compare_models, tune_with_optuna
from .utils import (
    set_seed, 
    setup_logging, 
    set_plot_style,
    save_figure,
    create_shap_summary_plot,
    create_shap_waterfall_plot,
    create_shap_dependence_plot,
    compute_shap_values,
    plot_residuals,
    plot_prediction_vs_actual,
    plot_learning_curves
)

__all__ = [
    # Version
    "__version__",
    # Data loading
    "DataLoader",
    "load_house_prices",
    # Preprocessing
    "Preprocessor", 
    "detect_outliers_iqr",
    "get_missing_summary",
    # Feature engineering
    "FeatureEngineer",
    "get_feature_groups",
    "select_features",
    # Modeling
    "ModelTrainer",
    "compare_models",
    "tune_with_optuna",
    # Utilities
    "set_seed",
    "setup_logging",
    "set_plot_style",
    "save_figure",
    # SHAP utilities
    "create_shap_summary_plot",
    "create_shap_waterfall_plot",
    "create_shap_dependence_plot",
    "compute_shap_values",
    # Plotting utilities
    "plot_residuals",
    "plot_prediction_vs_actual",
    "plot_learning_curves",
]
