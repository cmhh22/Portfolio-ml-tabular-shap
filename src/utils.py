"""
Utility Functions

General utilities for the ML pipeline.
"""

import numpy as np
import pandas as pd
import random
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level
        log_file: Optional file path for logging
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger()
    logger.setLevel(level)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def set_plot_style():
    """Set consistent plot style for all visualizations."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 16


def save_figure(fig: plt.Figure, path: str, dpi: int = 150):
    """
    Save figure with consistent settings.
    
    Args:
        fig: Matplotlib figure
        path: Save path
        dpi: Resolution
    """
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# SHAP visualization utilities
def create_shap_summary_plot(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    max_display: int = 20,
    save_path: Optional[str] = None
):
    """
    Create SHAP summary plot.
    
    Args:
        shap_values: SHAP values array
        X: Feature DataFrame
        max_display: Maximum features to display
        save_path: Optional path to save figure
    """
    import shap
    
    fig, ax = plt.subplots(figsize=(10, 10))
    shap.summary_plot(shap_values, X, max_display=max_display, show=False)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    plt.tight_layout()
    return fig


def create_shap_waterfall_plot(
    shap_explanation,
    max_display: int = 15,
    save_path: Optional[str] = None
):
    """
    Create SHAP waterfall plot for a single prediction.
    
    Args:
        shap_explanation: SHAP Explanation object
        max_display: Maximum features to display
        save_path: Optional path to save figure
    """
    import shap
    
    fig = plt.figure(figsize=(10, 8))
    shap.plots.waterfall(shap_explanation, max_display=max_display, show=False)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def create_shap_dependence_plot(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: Optional[str] = None,
    save_path: Optional[str] = None
):
    """
    Create SHAP dependence plot.
    
    Args:
        shap_values: SHAP values array
        X: Feature DataFrame
        feature: Feature to plot
        interaction_feature: Optional interaction feature
        save_path: Optional path to save figure
    """
    import shap
    
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.dependence_plot(
        feature, 
        shap_values, 
        X, 
        interaction_index=interaction_feature,
        ax=ax,
        show=False
    )
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def compute_shap_values(model, X: pd.DataFrame, sample_size: Optional[int] = None):
    """
    Compute SHAP values for a model.
    
    Args:
        model: Trained model
        X: Feature DataFrame
        sample_size: Optional sample size for large datasets
        
    Returns:
        SHAP explainer and values
    """
    import shap
    
    if sample_size and len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=42)
    else:
        X_sample = X
    
    # Choose appropriate explainer based on model type
    model_name = type(model).__name__.lower()
    
    if 'xgb' in model_name or 'lgb' in model_name or 'catboost' in model_name:
        explainer = shap.TreeExplainer(model)
    elif 'forest' in model_name or 'tree' in model_name or 'gradient' in model_name:
        explainer = shap.TreeExplainer(model)
    else:
        # Use KernelExplainer for other models
        explainer = shap.KernelExplainer(model.predict, shap.sample(X_sample, 100))
    
    shap_values = explainer(X_sample)
    
    return explainer, shap_values


# Model evaluation utilities
def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None
):
    """
    Create residual plot.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolor='k', linewidth=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Predicted')
    
    # Residual distribution
    axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_xlabel('Residual Value')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None
):
    """
    Create prediction vs actual plot.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.scatter(y_true, y_pred, alpha=0.5, edgecolor='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title('Predicted vs Actual')
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def plot_learning_curves(
    train_scores: list,
    val_scores: list,
    metric_name: str = 'RMSE',
    save_path: Optional[str] = None
):
    """
    Plot learning curves.
    
    Args:
        train_scores: Training scores per epoch/iteration
        val_scores: Validation scores per epoch/iteration
        metric_name: Name of the metric
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_scores) + 1)
    ax.plot(epochs, train_scores, 'b-', label=f'Training {metric_name}')
    ax.plot(epochs, val_scores, 'r-', label=f'Validation {metric_name}')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric_name)
    ax.set_title('Learning Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


if __name__ == "__main__":
    # Test utilities
    set_seed(42)
    setup_logging()
    set_plot_style()
    
    print("Utilities module loaded successfully!")
