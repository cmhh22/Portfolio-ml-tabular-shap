"""
Model Training and Evaluation Module

Handles model training, hyperparameter tuning, cross-validation, and SHAP analysis.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Optional, Tuple, Any
import joblib
import json
import logging
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Complete model training pipeline with cross-validation and SHAP.
    """
    
    MODELS = {
        'ridge': Ridge,
        'lasso': Lasso,
        'elasticnet': ElasticNet,
        'random_forest': RandomForestRegressor,
        'gradient_boosting': GradientBoostingRegressor,
        'xgboost': xgb.XGBRegressor,
        'lightgbm': lgb.LGBMRegressor,
    }
    
    DEFAULT_PARAMS = {
        'ridge': {'alpha': 10.0},
        'lasso': {'alpha': 0.001},
        'elasticnet': {'alpha': 0.001, 'l1_ratio': 0.5},
        'random_forest': {'n_estimators': 100, 'max_depth': 10, 'random_state': 42},
        'gradient_boosting': {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.1, 'random_state': 42},
        'xgboost': {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbosity': 0
        },
        'lightgbm': {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbose': -1
        },
    }
    
    def __init__(
        self,
        model_type: str = 'lightgbm',
        cv_folds: int = 5,
        random_state: int = 42
    ):
        """
        Initialize ModelTrainer.
        
        Args:
            model_type: Type of model to train
            cv_folds: Number of cross-validation folds
            random_state: Random seed for reproducibility
        """
        if model_type not in self.MODELS:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {list(self.MODELS.keys())}")
        
        self.model_type = model_type
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.cv_scores = None
        self.feature_names = None
        
    def create_model(self, params: Optional[Dict] = None):
        """
        Create a model instance with given parameters.
        
        Args:
            params: Model parameters (uses defaults if None)
            
        Returns:
            Model instance
        """
        if params is None:
            params = self.DEFAULT_PARAMS.get(self.model_type, {})
        
        return self.MODELS[self.model_type](**params)
    
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        params: Optional[Dict] = None
    ) -> 'ModelTrainer':
        """
        Train the model.
        
        Args:
            X: Training features
            y: Target variable
            params: Optional custom parameters
            
        Returns:
            self
        """
        self.feature_names = X.columns.tolist()
        
        self.model = self.create_model(params)
        self.model.fit(X, y)
        
        logger.info(f"Trained {self.model_type} model on {len(X)} samples")
        return self
    
    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        params: Optional[Dict] = None
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X: Features
            y: Target
            params: Model parameters
            
        Returns:
            Dictionary with CV metrics
        """
        model = self.create_model(params)
        
        cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        
        # For regression, use negative RMSE
        scores_rmse = cross_val_score(model, X, y, cv=cv, scoring='neg_root_mean_squared_error')
        scores_mae = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_absolute_error')
        scores_r2 = cross_val_score(model, X, y, cv=cv, scoring='r2')
        
        self.cv_scores = {
            'rmse_mean': -scores_rmse.mean(),
            'rmse_std': scores_rmse.std(),
            'mae_mean': -scores_mae.mean(),
            'mae_std': scores_mae.std(),
            'r2_mean': scores_r2.mean(),
            'r2_std': scores_r2.std(),
        }
        
        logger.info(f"CV RMSE: {self.cv_scores['rmse_mean']:.4f} (+/- {self.cv_scores['rmse_std']:.4f})")
        logger.info(f"CV R2: {self.cv_scores['r2_mean']:.4f} (+/- {self.cv_scores['r2_std']:.4f})")
        
        return self.cv_scores
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            X: Test features
            y: True values
            
        Returns:
            Dictionary with metrics
        """
        predictions = self.predict(X)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y, predictions)),
            'mae': mean_absolute_error(y, predictions),
            'r2': r2_score(y, predictions),
        }
        
        logger.info(f"Test RMSE: {metrics['rmse']:.4f}")
        logger.info(f"Test R2: {metrics['r2']:.4f}")
        
        return metrics
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the model.
        
        Returns:
            DataFrame with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_)
        else:
            raise ValueError(f"Model {self.model_type} doesn't have feature importance")
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def save_model(self, path: str):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save")
        
        joblib.dump(self.model, path)
        
        # Save feature names
        metadata_path = path.replace('.joblib', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump({
                'feature_names': self.feature_names,
                'model_type': self.model_type,
                'cv_scores': self.cv_scores
            }, f)
        
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model from disk."""
        self.model = joblib.load(path)
        
        metadata_path = path.replace('.joblib', '_metadata.json')
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.feature_names = metadata.get('feature_names')
                self.cv_scores = metadata.get('cv_scores')
        except FileNotFoundError:
            logger.warning("Metadata file not found")
        
        logger.info(f"Model loaded from {path}")


def tune_with_optuna(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = 'lightgbm',
    n_trials: int = 100,
    cv_folds: int = 5
) -> Dict[str, Any]:
    """
    Hyperparameter tuning using Optuna.
    
    Args:
        X: Features
        y: Target
        model_type: Type of model to tune
        n_trials: Number of Optuna trials
        cv_folds: CV folds
        
    Returns:
        Best parameters
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        raise ImportError("Optuna not installed. Run: pip install optuna")
    
    def objective(trial):
        if model_type == 'lightgbm':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'random_state': 42,
                'verbose': -1
            }
            model = lgb.LGBMRegressor(**params)
            
        elif model_type == 'xgboost':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'random_state': 42,
                'verbosity': 0
            }
            model = xgb.XGBRegressor(**params)
        else:
            raise ValueError(f"Tuning not implemented for {model_type}")
        
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='neg_root_mean_squared_error')
        
        return -scores.mean()
    
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    logger.info(f"Best RMSE: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")
    
    return study.best_params


def compare_models(
    X: pd.DataFrame,
    y: pd.Series,
    models: List[str] = ['ridge', 'random_forest', 'xgboost', 'lightgbm'],
    cv_folds: int = 5
) -> pd.DataFrame:
    """
    Compare multiple models using cross-validation.
    
    Args:
        X: Features
        y: Target
        models: List of model types to compare
        cv_folds: Number of CV folds
        
    Returns:
        DataFrame with comparison results
    """
    results = []
    
    for model_type in models:
        logger.info(f"Evaluating {model_type}...")
        trainer = ModelTrainer(model_type=model_type, cv_folds=cv_folds)
        scores = trainer.cross_validate(X, y)
        
        results.append({
            'model': model_type,
            'rmse_mean': scores['rmse_mean'],
            'rmse_std': scores['rmse_std'],
            'r2_mean': scores['r2_mean'],
            'r2_std': scores['r2_std'],
        })
    
    return pd.DataFrame(results).sort_values('rmse_mean')


if __name__ == "__main__":
    # Quick test with synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = X.sum(axis=1) + np.random.randn(n_samples) * 0.1
    
    # Test model training
    trainer = ModelTrainer(model_type='lightgbm')
    scores = trainer.cross_validate(X, y)
    print(f"CV Scores: {scores}")
    
    trainer.train(X, y)
    importance = trainer.get_feature_importance()
    print(f"\nTop 5 features:\n{importance.head()}")
