"""
Data Loader Module

Handles loading and initial validation of the House Prices dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate the House Prices dataset."""
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize DataLoader.
        
        Args:
            data_dir: Path to directory containing raw data files
        """
        self.data_dir = Path(data_dir)
        self.train_path = self.data_dir / "train.csv"
        self.test_path = self.data_dir / "test.csv"
        
    def load_data(self, include_test: bool = True) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Load training and optionally test data.
        
        Args:
            include_test: Whether to load test data
            
        Returns:
            Tuple of (train_df, test_df) or (train_df, None)
        """
        logger.info(f"Loading training data from {self.train_path}")
        
        if not self.train_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {self.train_path}. "
                "Please download from Kaggle: "
                "https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data"
            )
        
        train_df = pd.read_csv(self.train_path)
        logger.info(f"Loaded training data: {train_df.shape[0]} rows, {train_df.shape[1]} columns")
        
        test_df = None
        if include_test and self.test_path.exists():
            test_df = pd.read_csv(self.test_path)
            logger.info(f"Loaded test data: {test_df.shape[0]} rows, {test_df.shape[1]} columns")
        
        return train_df, test_df
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """
        Get summary information about the dataset.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with dataset info
        """
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0].sort_values(ascending=False)
        
        info = {
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "n_numerical": len(numerical_cols),
            "n_categorical": len(categorical_cols),
            "numerical_columns": numerical_cols,
            "categorical_columns": categorical_cols,
            "columns_with_missing": missing_cols.to_dict(),
            "total_missing_values": df.isnull().sum().sum(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2,
        }
        
        return info
    
    def validate_data(self, df: pd.DataFrame, is_train: bool = True) -> bool:
        """
        Validate that the dataset has expected structure.
        
        Args:
            df: DataFrame to validate
            is_train: Whether this is training data (expects SalePrice)
            
        Returns:
            True if valid
        """
        required_columns = ['Id', 'MSSubClass', 'MSZoning', 'LotArea']
        
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        if is_train and 'SalePrice' not in df.columns:
            raise ValueError("Training data must contain 'SalePrice' column")
        
        logger.info("Data validation passed")
        return True


def load_house_prices(data_dir: str = "data/raw") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load House Prices data.
    
    Args:
        data_dir: Path to raw data directory
        
    Returns:
        Tuple of (train_df, test_df)
    """
    loader = DataLoader(data_dir)
    return loader.load_data(include_test=True)


if __name__ == "__main__":
    # Quick test
    loader = DataLoader()
    try:
        train, test = loader.load_data()
        print(loader.get_data_info(train))
    except FileNotFoundError as e:
        print(e)
