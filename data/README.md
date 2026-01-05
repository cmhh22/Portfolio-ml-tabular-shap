# 📁 Data Directory

## Structure

```
data/
├── raw/           # Original Kaggle data (not committed)
│   ├── train.csv
│   └── test.csv
└── processed/     # Engineered features (not committed)
    ├── X_train.parquet
    ├── X_test.parquet
    └── feature_metadata.json
```

## Download Instructions

1. Go to [Kaggle House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
2. Download `train.csv` and `test.csv`
3. Place them in the `raw/` folder

## Dataset Overview

The Ames Housing dataset has **81 features** describing residential homes:

### Target Variable
- `SalePrice`: The property's sale price in dollars (target for prediction)

### Feature Categories

| Category | Count | Examples |
|----------|-------|----------|
| **Location** | 5 | Neighborhood, MSZoning |
| **Size** | 10 | GrLivArea, TotalBsmtSF, LotArea |
| **Quality** | 8 | OverallQual, OverallCond, ExterQual |
| **Age** | 4 | YearBuilt, YearRemodAdd |
| **Rooms** | 8 | BedroomAbvGr, FullBath, KitchenAbvGr |
| **Garage** | 7 | GarageCars, GarageArea, GarageType |
| **Basement** | 11 | TotalBsmtSF, BsmtQual, BsmtCond |
| **Other** | 28 | Various amenities and conditions |

### Key Statistics (Training Set)

- **Samples**: 1,460 houses
- **Features**: 79 (36 numerical, 43 categorical)
- **Target Range**: $34,900 - $755,000
- **Median Price**: $163,000

## Data Processing Pipeline

```python
# Load data
from src.data_loader import DataLoader
loader = DataLoader('data/raw')
train_df, test_df = loader.load_data()

# Preprocess
from src.preprocessing import Preprocessor
preprocessor = Preprocessor()
X_processed = preprocessor.fit_transform(X)

# Feature engineering
from src.feature_engineering import FeatureEngineer
fe = FeatureEngineer()
X_final = fe.fit_transform(X_processed)
```

## Citation

De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project," Journal of Statistics Education, Volume 19, Number 3.

De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project." *Journal of Statistics Education*, 19(3).
