#!/usr/bin/env python
"""
Main Pipeline Script

Run the complete ML pipeline from command line.

Usage:
    python main.py --mode train
    python main.py --mode predict --input data.csv
    python main.py --mode tune --trials 100
"""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.feature_engineering import FeatureEngineer
from src.model import ModelTrainer, compare_models, tune_with_optuna
from src.utils import set_seed, setup_logging, set_plot_style


def setup_directories():
    """Create necessary directories if they don't exist."""
    dirs = ['data/raw', 'data/processed', 'models', 'visualizations', 'logs']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def train_pipeline(
    data_dir: str = 'data/raw',
    model_type: str = 'lightgbm',
    tune: bool = False,
    n_trials: int = 50,
    save_model: bool = True
):
    """
    Run the complete training pipeline.
    
    Args:
        data_dir: Path to raw data directory
        model_type: Type of model to train
        tune: Whether to run hyperparameter tuning
        n_trials: Number of Optuna trials
        save_model: Whether to save the trained model
        
    Returns:
        Trained model and evaluation results
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Starting ML Pipeline - House Prices Prediction")
    logger.info("=" * 60)
    
    # 1. Load Data
    logger.info("\n[1/6] Loading data...")
    loader = DataLoader(data_dir)
    train_df, test_df = loader.load_data()
    
    info = loader.get_data_info(train_df)
    logger.info(f"Training samples: {info['n_rows']}")
    logger.info(f"Features: {info['n_columns']}")
    logger.info(f"Missing values: {info['total_missing_values']}")
    
    # Separate features and target
    X = train_df.drop(columns=['SalePrice', 'Id'])
    y = np.log1p(train_df['SalePrice'])  # Log transform target
    
    # 2. Preprocess
    logger.info("\n[2/6] Preprocessing...")
    preprocessor = Preprocessor(
        handle_missing=True,
        scale_features=False,  # Tree models don't need scaling
        encode_ordinal=True
    )
    X_processed = preprocessor.fit_transform(X)
    
    # 3. Feature Engineering
    logger.info("\n[3/6] Feature engineering...")
    feature_engineer = FeatureEngineer(
        create_aggregates=True,
        create_age_features=True,
        log_transform=True,
        polynomial_features=False
    )
    X_engineered = feature_engineer.fit_transform(X_processed)
    
    # Handle remaining categorical columns with one-hot encoding
    categorical_cols = X_engineered.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        X_engineered = pd.get_dummies(X_engineered, columns=categorical_cols, drop_first=True)
    
    # Fill any remaining NaN
    X_engineered = X_engineered.fillna(0)
    
    logger.info(f"Final features: {X_engineered.shape[1]}")
    
    # 4. Model Comparison
    logger.info("\n[4/6] Comparing models...")
    comparison = compare_models(
        X_engineered, y, 
        models=['ridge', 'random_forest', 'xgboost', 'lightgbm'],
        cv_folds=5
    )
    logger.info("\nModel Comparison Results:")
    print(comparison.to_string(index=False))
    
    # 5. Hyperparameter Tuning (optional)
    best_params = None
    if tune:
        logger.info(f"\n[5/6] Tuning {model_type} with {n_trials} trials...")
        best_params = tune_with_optuna(X_engineered, y, model_type=model_type, n_trials=n_trials)
        logger.info(f"Best parameters: {best_params}")
    else:
        logger.info("\n[5/6] Skipping hyperparameter tuning...")
    
    # 6. Train Final Model
    logger.info(f"\n[6/6] Training final {model_type} model...")
    trainer = ModelTrainer(model_type=model_type)
    
    # Cross-validate
    cv_scores = trainer.cross_validate(X_engineered, y, params=best_params)
    
    # Train on full data
    trainer.train(X_engineered, y, params=best_params)
    
    # Get feature importance
    try:
        importance = trainer.get_feature_importance()
        logger.info("\nTop 10 Important Features:")
        print(importance.head(10).to_string(index=False))
    except Exception as e:
        logger.warning(f"Could not get feature importance: {e}")
    
    # Save model
    if save_model:
        model_path = 'models/best_model.joblib'
        trainer.save_model(model_path)
        logger.info(f"\nModel saved to {model_path}")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best Model: {model_type}")
    logger.info(f"CV RMSE: {cv_scores['rmse_mean']:.4f} (+/- {cv_scores['rmse_std']:.4f})")
    logger.info(f"CV R²: {cv_scores['r2_mean']:.4f}")
    
    return trainer, cv_scores


def predict_pipeline(
    input_path: str,
    model_path: str = 'models/best_model.joblib',
    output_path: str = 'predictions.csv'
):
    """
    Run prediction pipeline on new data.
    
    Args:
        input_path: Path to input CSV
        model_path: Path to saved model
        output_path: Path to save predictions
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Running Prediction Pipeline")
    logger.info("=" * 60)
    
    # Load model
    trainer = ModelTrainer()
    trainer.load_model(model_path)
    
    # Load and preprocess data
    data = pd.read_csv(input_path)
    ids = data['Id'] if 'Id' in data.columns else range(len(data))
    X = data.drop(columns=['Id', 'SalePrice'], errors='ignore')
    
    # Preprocess
    preprocessor = Preprocessor(handle_missing=True, scale_features=False)
    X_processed = preprocessor.fit_transform(X)
    
    # Feature engineering
    feature_engineer = FeatureEngineer()
    X_engineered = feature_engineer.fit_transform(X_processed)
    
    # One-hot encode
    categorical_cols = X_engineered.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        X_engineered = pd.get_dummies(X_engineered, columns=categorical_cols, drop_first=True)
    X_engineered = X_engineered.fillna(0)
    
    # Align columns with training data
    if trainer.feature_names:
        missing_cols = set(trainer.feature_names) - set(X_engineered.columns)
        for col in missing_cols:
            X_engineered[col] = 0
        X_engineered = X_engineered[trainer.feature_names]
    
    # Predict
    predictions_log = trainer.predict(X_engineered)
    predictions = np.expm1(predictions_log)  # Reverse log transform
    
    # Save
    results = pd.DataFrame({
        'Id': ids,
        'SalePrice': predictions
    })
    results.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")
    
    return results


def generate_shap_analysis(
    data_dir: str = 'data/raw',
    model_path: str = 'models/best_model.joblib',
    output_dir: str = 'visualizations'
):
    """
    Generate SHAP analysis visualizations.
    
    Args:
        data_dir: Path to data directory
        model_path: Path to saved model
        output_dir: Path to save visualizations
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Generating SHAP Analysis")
    logger.info("=" * 60)
    
    try:
        import shap
    except ImportError:
        logger.error("SHAP not installed. Run: pip install shap")
        return
    
    from src.utils import (
        create_shap_summary_plot,
        create_shap_waterfall_plot,
        create_shap_dependence_plot,
        compute_shap_values
    )
    
    # Load model
    trainer = ModelTrainer()
    trainer.load_model(model_path)
    
    # Load data
    loader = DataLoader(data_dir)
    train_df, _ = loader.load_data()
    X = train_df.drop(columns=['SalePrice', 'Id'])
    
    # Preprocess
    preprocessor = Preprocessor(handle_missing=True, scale_features=False)
    X_processed = preprocessor.fit_transform(X)
    
    feature_engineer = FeatureEngineer()
    X_engineered = feature_engineer.fit_transform(X_processed)
    
    categorical_cols = X_engineered.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        X_engineered = pd.get_dummies(X_engineered, columns=categorical_cols, drop_first=True)
    X_engineered = X_engineered.fillna(0)
    
    # Align columns
    if trainer.feature_names:
        missing_cols = set(trainer.feature_names) - set(X_engineered.columns)
        for col in missing_cols:
            X_engineered[col] = 0
        X_engineered = X_engineered[trainer.feature_names]
    
    # Compute SHAP values
    logger.info("Computing SHAP values...")
    explainer, shap_values = compute_shap_values(
        trainer.model, 
        X_engineered, 
        sample_size=500
    )
    
    # Create visualizations
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Summary plot
    logger.info("Creating summary plot...")
    create_shap_summary_plot(
        shap_values.values,
        X_engineered.iloc[:len(shap_values)],
        max_display=20,
        save_path=output_path / 'shap_summary.png'
    )
    
    # Waterfall plot for first prediction
    logger.info("Creating waterfall plot...")
    create_shap_waterfall_plot(
        shap_values[0],
        max_display=15,
        save_path=output_path / 'shap_waterfall.png'
    )
    
    # Dependence plots for top features
    top_features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF']
    for feature in top_features:
        if feature in X_engineered.columns:
            logger.info(f"Creating dependence plot for {feature}...")
            create_shap_dependence_plot(
                shap_values.values,
                X_engineered.iloc[:len(shap_values)],
                feature,
                save_path=output_path / f'shap_dependence_{feature}.png'
            )
    
    logger.info(f"\nSHAP visualizations saved to {output_dir}/")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='House Prices ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py --mode train
  python main.py --mode train --tune --trials 100
  python main.py --mode predict --input test.csv
  python main.py --mode shap
        '''
    )
    
    parser.add_argument(
        '--mode', 
        choices=['train', 'predict', 'shap', 'compare'],
        default='train',
        help='Pipeline mode (default: train)'
    )
    parser.add_argument(
        '--data-dir',
        default='data/raw',
        help='Path to raw data directory'
    )
    parser.add_argument(
        '--model',
        choices=['ridge', 'lasso', 'random_forest', 'xgboost', 'lightgbm'],
        default='lightgbm',
        help='Model type (default: lightgbm)'
    )
    parser.add_argument(
        '--tune',
        action='store_true',
        help='Run hyperparameter tuning'
    )
    parser.add_argument(
        '--trials',
        type=int,
        default=50,
        help='Number of Optuna trials (default: 50)'
    )
    parser.add_argument(
        '--input',
        help='Input file for prediction mode'
    )
    parser.add_argument(
        '--output',
        default='predictions.csv',
        help='Output file for predictions (default: predictions.csv)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_directories()
    set_seed(args.seed)
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(level=log_level, log_file='logs/pipeline.log')
    set_plot_style()
    
    # Run selected mode
    if args.mode == 'train':
        train_pipeline(
            data_dir=args.data_dir,
            model_type=args.model,
            tune=args.tune,
            n_trials=args.trials
        )
    
    elif args.mode == 'predict':
        if not args.input:
            print("Error: --input required for predict mode")
            sys.exit(1)
        predict_pipeline(
            input_path=args.input,
            output_path=args.output
        )
    
    elif args.mode == 'shap':
        generate_shap_analysis(data_dir=args.data_dir)
    
    elif args.mode == 'compare':
        # Quick model comparison
        loader = DataLoader(args.data_dir)
        train_df, _ = loader.load_data()
        X = train_df.drop(columns=['SalePrice', 'Id'])
        y = np.log1p(train_df['SalePrice'])
        
        preprocessor = Preprocessor()
        X_processed = preprocessor.fit_transform(X)
        
        feature_engineer = FeatureEngineer()
        X_engineered = feature_engineer.fit_transform(X_processed)
        
        categorical_cols = X_engineered.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            X_engineered = pd.get_dummies(X_engineered, columns=categorical_cols, drop_first=True)
        X_engineered = X_engineered.fillna(0)
        
        comparison = compare_models(X_engineered, y)
        print("\nModel Comparison:")
        print(comparison.to_string(index=False))


if __name__ == '__main__':
    main()
