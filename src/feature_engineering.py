"""
Feature Engineering Module

Creates new features and transforms existing ones for better model performance.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Feature engineering pipeline for House Prices data.
    
    Creates:
    - Aggregate features (total area, bathrooms, etc.)
    - Age-based features
    - Quality interaction features
    - Log transformations for skewed features
    - Polynomial features for key predictors
    """
    
    # Features with high skewness that benefit from log transform
    SKEWED_FEATURES = ['LotArea', 'GrLivArea', '1stFlrSF', 'TotalBsmtSF']
    
    def __init__(
        self,
        create_aggregates: bool = True,
        create_age_features: bool = True,
        log_transform: bool = True,
        polynomial_features: bool = False,
        current_year: int = 2025
    ):
        """
        Initialize FeatureEngineer.
        
        Args:
            create_aggregates: Create aggregate features
            create_age_features: Create age-based features
            log_transform: Apply log transform to skewed features
            polynomial_features: Create polynomial features
            current_year: Current year for age calculations
        """
        self.create_aggregates = create_aggregates
        self.create_age_features = create_age_features
        self.log_transform = log_transform
        self.polynomial_features = polynomial_features
        self.current_year = current_year
        self.fitted = False
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """Fit the feature engineer (stateless, for sklearn compatibility)."""
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by creating new features.
        
        Args:
            X: Input features
            
        Returns:
            DataFrame with new features
        """
        X = X.copy()
        
        if self.create_aggregates:
            X = self._create_aggregate_features(X)
        
        if self.create_age_features:
            X = self._create_age_features(X)
        
        if self.log_transform:
            X = self._apply_log_transform(X)
        
        if self.polynomial_features:
            X = self._create_polynomial_features(X)
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def _create_aggregate_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create aggregate features from multiple columns."""
        
        # Total square footage
        sf_cols = ['TotalBsmtSF', '1stFlrSF', '2ndFlrSF']
        if all(col in X.columns for col in sf_cols):
            X['TotalSF'] = X['TotalBsmtSF'] + X['1stFlrSF'] + X['2ndFlrSF']
        
        # Total bathrooms
        bath_cols = ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath']
        if all(col in X.columns for col in bath_cols):
            X['TotalBath'] = (
                X['FullBath'] + 
                0.5 * X['HalfBath'] + 
                X['BsmtFullBath'] + 
                0.5 * X['BsmtHalfBath']
            )
        
        # Total porch area
        porch_cols = ['WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
        if all(col in X.columns for col in porch_cols):
            X['TotalPorchSF'] = X[porch_cols].sum(axis=1)
        
        # Has features (binary)
        if 'PoolArea' in X.columns:
            X['HasPool'] = (X['PoolArea'] > 0).astype(int)
        
        if 'GarageArea' in X.columns:
            X['HasGarage'] = (X['GarageArea'] > 0).astype(int)
        
        if 'TotalBsmtSF' in X.columns:
            X['HasBsmt'] = (X['TotalBsmtSF'] > 0).astype(int)
        
        if 'Fireplaces' in X.columns:
            X['HasFireplace'] = (X['Fireplaces'] > 0).astype(int)
        
        # Quality features
        if 'OverallQual' in X.columns and 'GrLivArea' in X.columns:
            X['QualityArea'] = X['OverallQual'] * X['GrLivArea']
        
        if 'OverallQual' in X.columns and 'OverallCond' in X.columns:
            X['OverallScore'] = X['OverallQual'] * X['OverallCond']
        
        logger.info("Created aggregate features")
        return X
    
    def _create_age_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create age-based features."""
        
        if 'YearBuilt' in X.columns:
            X['Age'] = self.current_year - X['YearBuilt']
            X['IsNew'] = (X['Age'] <= 5).astype(int)
        
        if 'YearRemodAdd' in X.columns:
            X['RemodAge'] = self.current_year - X['YearRemodAdd']
        
        if 'YearBuilt' in X.columns and 'YearRemodAdd' in X.columns:
            X['YearsSinceRemod'] = X['YearRemodAdd'] - X['YearBuilt']
            X['WasRemodeled'] = (X['YearsSinceRemod'] > 0).astype(int)
        
        if 'GarageYrBlt' in X.columns:
            X['GarageAge'] = self.current_year - X['GarageYrBlt']
            X['GarageAge'] = X['GarageAge'].fillna(X['GarageAge'].median())
        
        if 'YrSold' in X.columns and 'YearBuilt' in X.columns:
            X['AgeAtSale'] = X['YrSold'] - X['YearBuilt']
        
        logger.info("Created age features")
        return X
    
    def _apply_log_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply log transformation to skewed features."""
        
        for col in self.SKEWED_FEATURES:
            if col in X.columns:
                # Add 1 to handle zeros
                X[f'{col}_Log'] = np.log1p(X[col])
        
        # Also create log of new aggregate features if they exist
        if 'TotalSF' in X.columns:
            X['TotalSF_Log'] = np.log1p(X['TotalSF'])
        
        logger.info("Applied log transformations")
        return X
    
    def _create_polynomial_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features for key predictors."""
        
        key_features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF']
        existing_features = [f for f in key_features if f in X.columns]
        
        if len(existing_features) >= 2:
            # Create interaction terms
            for i, col1 in enumerate(existing_features):
                for col2 in existing_features[i+1:]:
                    X[f'{col1}_x_{col2}'] = X[col1] * X[col2]
            
            # Square terms for quality
            if 'OverallQual' in X.columns:
                X['OverallQual_Sq'] = X['OverallQual'] ** 2
        
        logger.info("Created polynomial features")
        return X


def get_feature_groups() -> Dict[str, List[str]]:
    """
    Get logical groupings of features.
    
    Returns:
        Dictionary mapping group names to feature lists
    """
    return {
        'location': ['MSSubClass', 'MSZoning', 'Neighborhood', 'Condition1', 'Condition2'],
        'lot': ['LotFrontage', 'LotArea', 'LotShape', 'LandContour', 'LotConfig', 'LandSlope'],
        'size': ['GrLivArea', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF'],
        'quality': ['OverallQual', 'OverallCond', 'ExterQual', 'ExterCond', 'HeatingQC', 'KitchenQual'],
        'age': ['YearBuilt', 'YearRemodAdd', 'GarageYrBlt'],
        'rooms': ['TotRmsAbvGrd', 'BedroomAbvGr', 'KitchenAbvGr'],
        'bathrooms': ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath'],
        'garage': ['GarageType', 'GarageYrBlt', 'GarageFinish', 'GarageCars', 'GarageArea', 'GarageQual', 'GarageCond'],
        'basement': ['BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinSF1', 'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF'],
        'exterior': ['Exterior1st', 'Exterior2nd', 'MasVnrType', 'MasVnrArea', 'ExterQual', 'ExterCond'],
        'utilities': ['Utilities', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical'],
        'misc': ['Fireplaces', 'FireplaceQu', 'PoolArea', 'PoolQC', 'Fence', 'MiscFeature', 'MiscVal'],
    }


def select_features(
    X: pd.DataFrame,
    importance_threshold: float = 0.01,
    correlation_threshold: float = 0.95
) -> List[str]:
    """
    Select features based on importance and correlation.
    
    Args:
        X: Feature DataFrame
        importance_threshold: Minimum importance to keep
        correlation_threshold: Maximum correlation between features
        
    Returns:
        List of selected feature names
    """
    # Remove highly correlated features
    corr_matrix = X.select_dtypes(include=[np.number]).corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > correlation_threshold)]
    
    selected = [col for col in X.columns if col not in to_drop]
    
    logger.info(f"Selected {len(selected)} features (dropped {len(to_drop)} correlated)")
    return selected


if __name__ == "__main__":
    # Quick test
    sample_data = pd.DataFrame({
        'YearBuilt': [2000, 1990, 2015, 1980],
        'YearRemodAdd': [2005, 1990, 2015, 2010],
        'GrLivArea': [1500, 2000, 1800, 2200],
        'TotalBsmtSF': [1000, 1200, 900, 1500],
        '1stFlrSF': [1000, 1000, 900, 1200],
        '2ndFlrSF': [500, 1000, 900, 1000],
        'OverallQual': [7, 6, 8, 5],
        'OverallCond': [5, 5, 6, 4],
        'FullBath': [2, 2, 2, 3],
        'HalfBath': [1, 0, 1, 0],
        'BsmtFullBath': [1, 1, 0, 1],
        'BsmtHalfBath': [0, 0, 1, 0],
        'PoolArea': [0, 0, 200, 0],
        'GarageArea': [500, 600, 400, 700],
        'Fireplaces': [1, 2, 0, 1],
    })
    
    fe = FeatureEngineer()
    result = fe.fit_transform(sample_data)
    print(f"Original features: {len(sample_data.columns)}")
    print(f"After engineering: {len(result.columns)}")
    print(f"New features: {set(result.columns) - set(sample_data.columns)}")
