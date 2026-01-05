# 📖 Feature Dictionary

Complete data dictionary for the Ames Housing Dataset.

---

## 🎯 Target Variable

| Feature | Type | Description |
|---------|------|-------------|
| **SalePrice** | Continuous | Sale price in dollars (target) |

---

## 📍 Location Features

| Feature | Type | Values/Range | Description |
|---------|------|--------------|-------------|
| MSSubClass | Categorical | 20-190 | Building class (dwelling type) |
| MSZoning | Categorical | A, C, FV, I, RH, RL, RM, RP | General zoning classification |
| Neighborhood | Categorical | 25 values | Physical location within Ames |
| Condition1 | Categorical | 9 values | Proximity to main road/railroad |
| Condition2 | Categorical | 9 values | Proximity to second feature |
| Street | Categorical | Grvl, Pave | Type of road access |
| Alley | Categorical | Grvl, Pave, None | Type of alley access |

---

## 📐 Size Features

| Feature | Type | Values/Range | Description |
|---------|------|--------------|-------------|
| LotFrontage | Continuous | 21-313 | Linear feet of street connected |
| LotArea | Continuous | 1,300-215,245 | Lot size in square feet |
| GrLivArea | Continuous | 334-5,642 | Above ground living area |
| TotalBsmtSF | Continuous | 0-6,110 | Total basement square footage |
| 1stFlrSF | Continuous | 334-4,692 | First floor square feet |
| 2ndFlrSF | Continuous | 0-2,065 | Second floor square feet |
| LowQualFinSF | Continuous | 0-572 | Low quality finished square feet |
| BsmtFinSF1 | Continuous | 0-5,644 | Type 1 finished basement SF |
| BsmtFinSF2 | Continuous | 0-1,474 | Type 2 finished basement SF |
| BsmtUnfSF | Continuous | 0-2,336 | Unfinished basement SF |
| GarageArea | Continuous | 0-1,418 | Garage size in square feet |
| PoolArea | Continuous | 0-738 | Pool area in square feet |
| WoodDeckSF | Continuous | 0-857 | Wood deck area |
| OpenPorchSF | Continuous | 0-547 | Open porch area |
| EnclosedPorch | Continuous | 0-552 | Enclosed porch area |
| 3SsnPorch | Continuous | 0-508 | Three season porch area |
| ScreenPorch | Continuous | 0-480 | Screen porch area |

---

## ⭐ Quality Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| OverallQual | Ordinal | 1-10 | Overall material and finish quality |
| OverallCond | Ordinal | 1-10 | Overall condition rating |
| ExterQual | Ordinal | Ex, Gd, TA, Fa, Po | Exterior material quality |
| ExterCond | Ordinal | Ex, Gd, TA, Fa, Po | Current exterior condition |
| BsmtQual | Ordinal | Ex, Gd, TA, Fa, Po, None | Basement height quality |
| BsmtCond | Ordinal | Ex, Gd, TA, Fa, Po, None | Basement general condition |
| HeatingQC | Ordinal | Ex, Gd, TA, Fa, Po | Heating quality and condition |
| KitchenQual | Ordinal | Ex, Gd, TA, Fa, Po | Kitchen quality |
| FireplaceQu | Ordinal | Ex, Gd, TA, Fa, Po, None | Fireplace quality |
| GarageQual | Ordinal | Ex, Gd, TA, Fa, Po, None | Garage quality |
| GarageCond | Ordinal | Ex, Gd, TA, Fa, Po, None | Garage condition |
| PoolQC | Ordinal | Ex, Gd, TA, Fa, None | Pool quality |

**Quality Encoding:**
- Ex (Excellent) = 5
- Gd (Good) = 4
- TA (Typical/Average) = 3
- Fa (Fair) = 2
- Po (Poor) = 1
- None = 0

---

## 📅 Age/Year Features

| Feature | Type | Values/Range | Description |
|---------|------|--------------|-------------|
| YearBuilt | Discrete | 1872-2010 | Original construction year |
| YearRemodAdd | Discrete | 1950-2010 | Remodel date (same as YearBuilt if no remodel) |
| GarageYrBlt | Discrete | 1900-2010 | Year garage was built |
| YrSold | Discrete | 2006-2010 | Year sold |
| MoSold | Discrete | 1-12 | Month sold |

---

## 🛏️ Room Features

| Feature | Type | Values/Range | Description |
|---------|------|--------------|-------------|
| TotRmsAbvGrd | Discrete | 2-14 | Total rooms above grade (excl. bathrooms) |
| BedroomAbvGr | Discrete | 0-8 | Bedrooms above grade |
| KitchenAbvGr | Discrete | 0-3 | Kitchens above grade |
| FullBath | Discrete | 0-3 | Full bathrooms above grade |
| HalfBath | Discrete | 0-2 | Half bathrooms above grade |
| BsmtFullBath | Discrete | 0-3 | Basement full bathrooms |
| BsmtHalfBath | Discrete | 0-2 | Basement half bathrooms |
| Fireplaces | Discrete | 0-3 | Number of fireplaces |

---

## 🚗 Garage Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| GarageType | Categorical | 2Types, Attchd, Basment, BuiltIn, CarPort, Detchd, None | Garage location |
| GarageFinish | Ordinal | Fin, RFn, Unf, None | Interior finish |
| GarageCars | Discrete | 0-4 | Size in car capacity |
| GarageArea | Continuous | 0-1,418 | Size in square feet |
| GarageQual | Ordinal | Ex, Gd, TA, Fa, Po, None | Garage quality |
| GarageCond | Ordinal | Ex, Gd, TA, Fa, Po, None | Garage condition |

**GarageFinish Encoding:**
- Fin (Finished) = 3
- RFn (Rough Finished) = 2
- Unf (Unfinished) = 1
- None = 0

---

## 🏠 Basement Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| BsmtQual | Ordinal | Ex, Gd, TA, Fa, Po, None | Basement height |
| BsmtCond | Ordinal | Ex, Gd, TA, Fa, Po, None | Basement condition |
| BsmtExposure | Ordinal | Gd, Av, Mn, No, None | Walkout or garden level walls |
| BsmtFinType1 | Ordinal | GLQ-Unf, None | Rating of Type 1 finished area |
| BsmtFinType2 | Ordinal | GLQ-Unf, None | Rating of Type 2 finished area |
| TotalBsmtSF | Continuous | 0-6,110 | Total basement area |
| BsmtFinSF1 | Continuous | 0-5,644 | Type 1 finished SF |
| BsmtFinSF2 | Continuous | 0-1,474 | Type 2 finished SF |
| BsmtUnfSF | Continuous | 0-2,336 | Unfinished SF |

**BsmtExposure Encoding:**
- Gd (Good) = 4
- Av (Average) = 3
- Mn (Minimum) = 2
- No = 1
- None = 0

**BsmtFinType Encoding:**
- GLQ (Good Living Quarters) = 6
- ALQ (Average Living Quarters) = 5
- BLQ (Below Average Living Quarters) = 4
- Rec (Average Rec Room) = 3
- LwQ (Low Quality) = 2
- Unf (Unfinished) = 1
- None = 0

---

## 🏗️ Exterior Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| Exterior1st | Categorical | 15 values | Exterior covering on house |
| Exterior2nd | Categorical | 16 values | Second exterior covering |
| MasVnrType | Categorical | BrkCmn, BrkFace, CBlock, None, Stone | Masonry veneer type |
| MasVnrArea | Continuous | 0-1,600 | Masonry veneer area |
| RoofStyle | Categorical | 6 values | Type of roof |
| RoofMatl | Categorical | 8 values | Roof material |
| Foundation | Categorical | 6 values | Type of foundation |

---

## ⚡ Utilities Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| Utilities | Categorical | AllPub, NoSeWa | Type of utilities available |
| Heating | Categorical | 6 values | Type of heating |
| HeatingQC | Ordinal | Ex, Gd, TA, Fa, Po | Heating quality |
| CentralAir | Binary | Y, N | Central air conditioning |
| Electrical | Categorical | 5 values | Electrical system type |

---

## 🏷️ Sale Features

| Feature | Type | Values | Description |
|---------|------|--------|-------------|
| SaleType | Categorical | 9 values | Type of sale |
| SaleCondition | Categorical | 6 values | Condition of sale |

---

## 🔧 Engineered Features

| Feature | Formula | Description |
|---------|---------|-------------|
| TotalSF | TotalBsmtSF + 1stFlrSF + 2ndFlrSF | Total square footage |
| TotalBath | FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath | Total bathrooms |
| TotalPorchSF | Sum of all porch areas | Total porch square footage |
| Age | CurrentYear - YearBuilt | House age |
| RemodAge | CurrentYear - YearRemodAdd | Years since remodel |
| WasRemodeled | 1 if YearRemodAdd > YearBuilt | Binary remodel indicator |
| QualityArea | OverallQual * GrLivArea | Quality-size interaction |
| OverallScore | OverallQual * OverallCond | Combined quality score |
| HasPool | 1 if PoolArea > 0 | Binary pool indicator |
| HasGarage | 1 if GarageArea > 0 | Binary garage indicator |
| HasBsmt | 1 if TotalBsmtSF > 0 | Binary basement indicator |
| HasFireplace | 1 if Fireplaces > 0 | Binary fireplace indicator |
| GrLivArea_Log | log1p(GrLivArea) | Log-transformed living area |
| LotArea_Log | log1p(LotArea) | Log-transformed lot area |
| TotalSF_Log | log1p(TotalSF) | Log-transformed total SF |

---

## 📊 Feature Statistics

### Top Correlations with SalePrice
| Feature | Correlation |
|---------|-------------|
| OverallQual | 0.79 |
| GrLivArea | 0.71 |
| GarageCars | 0.64 |
| GarageArea | 0.62 |
| TotalBsmtSF | 0.61 |
| 1stFlrSF | 0.61 |
| FullBath | 0.56 |
| TotRmsAbvGrd | 0.53 |
| YearBuilt | 0.52 |
| YearRemodAdd | 0.51 |

### Missing Value Patterns
| Feature | Missing % | Reason |
|---------|-----------|--------|
| PoolQC | 99.5% | No pool |
| MiscFeature | 96.3% | No misc |
| Alley | 93.8% | No alley |
| Fence | 80.8% | No fence |
| FireplaceQu | 47.3% | No fireplace |
| LotFrontage | 17.7% | Unknown |
| GarageType | 5.5% | No garage |
| BsmtQual | 2.5% | No basement |
