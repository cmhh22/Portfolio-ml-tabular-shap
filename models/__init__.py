"""
Models Module

Contains saved model artifacts and metadata.
"""

from pathlib import Path

MODELS_DIR = Path(__file__).parent

# Default model paths
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

__all__ = ["MODELS_DIR", "BEST_MODEL_PATH", "FEATURE_NAMES_PATH"]
