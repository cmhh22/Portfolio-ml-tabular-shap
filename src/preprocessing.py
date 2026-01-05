"""
Preprocessing Module

Handles data cleaning, missing value imputation, and encoding.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Preprocessor(BaseEstimator, TransformerMixin):
    """
    Complete preprocessing pipeline for House Prices data.
    
    Handles:
    - Missing value imputation
    - Outlier detection
    - Encoding categorical variables
    - Scaling numerical features
    """
    
    # Columns with known meaning for missing values (e.g., no garage)
    MISSING_MEANS_NONE = [
        'Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
        'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish',
        'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature'
    ]
    
    # Ordinal features with quality rankings
    ORDINAL_MAPPINGS = {
        'ExterQual': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'ExterCond': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'BsmtQual': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'BsmtCond': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'BsmtExposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
        'BsmtFinType1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
        'BsmtFinType2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
        'HeatingQC': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'KitchenQual': {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'FireplaceQu': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'GarageQual': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'GarageCond': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
        'GarageFinish': {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
        'PoolQC': {'None': 0, 'Fa': 1, 'TA': 2, 'Gd': 3, 'Ex': 4},
        'Fence': {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4},
    }
    
    def __init__(
        self,
        handle_missing: bool = True,
        scale_features: bool = True,
        encode_ordinal: bool = True,
        scaler_type: str = 'robust'
    ):
        """
        Initialize Preprocessor.
        
        Args:
            handle_missing: Whether to impute missing values
            scale_features: Whether to scale numerical features
            encode_ordinal: Whether to encode ordinal features
            scaler_type: Type of scaler ('standard' or 'robust')
        """
        self.handle_missing = handle_missing
        self.scale_features = scale_features
        self.encode_ordinal = encode_ordinal
        self.scaler_type = scaler_type
        
        self.numerical_imputer = None
        self.categorical_imputer = None
        self.scaler = None
        self.label_encoders = {}
        self.numerical_columns = []
        self.categorical_columns = []
        self.fitted = False
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fit the preprocessor on training data.
        
        Args:
            X: Training features
            y: Target variable (unused but required for sklearn API)
            
        Returns:
            self
        """
        logger.info("Fitting preprocessor...")
        
        # Identify column types
        self.numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
        
        # Remove Id if present
        if 'Id' in self.numerical_columns:
            self.numerical_columns.remove('Id')
        
        if self.handle_missing:
            # Fit numerical imputer (median for robustness)
            self.numerical_imputer = SimpleImputer(strategy='median')
            num_cols = [c for c in self.numerical_columns if c in X.columns]
            if num_cols:
                self.numerical_imputer.fit(X[num_cols])
            
            # Fit categorical imputer (most frequent)
            self.categorical_imputer = SimpleImputer(strategy='most_frequent')
            cat_cols = [c for c in self.categorical_columns if c in X.columns and c not in self.MISSING_MEANS_NONE]
            if cat_cols:
                self.categorical_imputer.fit(X[cat_cols])
        
        if self.scale_features:
            if self.scaler_type == 'robust':
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            
            num_cols = [c for c in self.numerical_columns if c in X.columns]
            if num_cols:
                # Temporary imputation for fitting scaler
                X_temp = X[num_cols].fillna(X[num_cols].median())
                self.scaler.fit(X_temp)
        
        self.fitted = True
        logger.info(f"Preprocessor fitted on {len(self.numerical_columns)} numerical and {len(self.categorical_columns)} categorical columns")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Data to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        X = X.copy()
        
        # Handle missing values that mean "None"
        for col in self.MISSING_MEANS_NONE:
            if col in X.columns:
                X[col] = X[col].fillna('None')
        
        if self.handle_missing:
            # Impute numerical
            num_cols = [c for c in self.numerical_columns if c in X.columns]
            if num_cols and self.numerical_imputer is not None:
                X[num_cols] = self.numerical_imputer.transform(X[num_cols])
            
            # Impute categorical
            cat_cols = [c for c in self.categorical_columns if c in X.columns and c not in self.MISSING_MEANS_NONE]
            if cat_cols and self.categorical_imputer is not None:
                X[cat_cols] = self.categorical_imputer.transform(X[cat_cols])
        
        # Encode ordinal features
        if self.encode_ordinal:
            for col, mapping in self.ORDINAL_MAPPINGS.items():
                if col in X.columns:
                    X[col] = X[col].map(mapping).fillna(0)
        
        if self.scale_features and self.scaler is not None:
            num_cols = [c for c in self.numerical_columns if c in X.columns]
            if num_cols:
                X[num_cols] = self.scaler.transform(X[num_cols])
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)


def detect_outliers_iqr(df: pd.DataFrame, columns: List[str], threshold: float = 1.5) -> pd.DataFrame:
    """
    Detect outliers using IQR method.
    
    Args:
        df: DataFrame to analyze
        columns: Numerical columns to check
        threshold: IQR multiplier for outlier detection
        
    Returns:
        DataFrame with boolean outlier flags
    """
    outliers = pd.DataFrame(index=df.index)
    
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers[col] = (df[col] < lower_bound) | (df[col] > upper_bound)
    
    return outliers


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get summary of missing values.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        DataFrame with missing value statistics
    """
    missing = df.isnull().sum()
    missing_pct = 100 * missing / len(df)
    
    summary = pd.DataFrame({
        'missing_count': missing,
        'missing_pct': missing_pct
    })
    
    return summary[summary['missing_count'] > 0].sort_values('missing_pct', ascending=False)


if __name__ == "__main__":
    # Quick test
    import pandas as pd
    
    # Create sample data
    sample_data = pd.DataFrame({
        'LotArea': [8450, 9600, 11250, np.nan, 14260],
        'OverallQual': [7, 6, 7, 7, 8],
        'ExterQual': ['Gd', 'TA', 'Gd', 'TA', 'Gd'],
        'GarageQual': ['TA', 'TA', np.nan, 'TA', 'TA'],
    })
    
    preprocessor = Preprocessor()
    processed = preprocessor.fit_transform(sample_data)
    print(processed)
