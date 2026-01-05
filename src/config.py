"""
Configuration Module

Centralized configuration for the ML pipeline.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, VISUALIZATIONS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Random seed
RANDOM_STATE = 42

# Data configuration
TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"

# Features with missing values that mean "no feature"
MISSING_MEANS_NONE = [
    'Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
    'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish',
    'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature'
]

# Ordinal quality mappings
QUALITY_MAPPING = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}

# Features to log transform (high skewness)
SKEWED_FEATURES = ['LotArea', 'GrLivArea', '1stFlrSF', 'TotalBsmtSF']

# Model configuration
DEFAULT_MODEL = "lightgbm"
CV_FOLDS = 5

# LightGBM default parameters
LIGHTGBM_DEFAULT_PARAMS = {
    'n_estimators': 500,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'verbose': -1
}

# XGBoost default parameters
XGBOOST_DEFAULT_PARAMS = {
    'n_estimators': 500,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'verbosity': 0
}

# Optuna tuning configuration
OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = None  # No timeout by default

# SHAP configuration
SHAP_SAMPLE_SIZE = 500  # Number of samples for SHAP analysis
SHAP_MAX_DISPLAY = 20   # Max features to display in plots

# Visualization configuration
FIGURE_DPI = 150
FIGURE_FORMAT = 'png'

# Plot colors
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#28A745',
    'danger': '#DC3545',
    'background': '#F5F5F5'
}

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
