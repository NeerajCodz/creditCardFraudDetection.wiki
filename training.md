# Training Process & Statistics

**Navigation**: [← Algorithms](algorithms) | [Home](home) | [Metrics →](metrics)

---

## Overview: From Raw Data to Trained Models

The training phase transforms raw transactional data into production-ready fraud detection models. This page documents the complete pipeline: data preparation, feature engineering, model training, and resource utilization analysis.

![Training Summary](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/training_summary.png)

---

## Data Preparation Pipeline

### Source Data Generation

The system uses a synthetic dataset generator that creates realistic transaction patterns. The generator (provided in the project) produces 23-feature transaction records covering:

**Data Generation Script Breakdown**:
```python
def generate_and_export_sample():
    N_ROWS = 50  # Configurable sample size
    np.random.seed(42)  # Reproducibility
    
    # Time-series foundation
    timestamps = pd.date_range('2023-01-01', periods=N_ROWS, freq='H')
    
    # Feature categories
    - Base: Transaction_ID, Amount, Is_Fraud, Timestamp
    - Customer: Customer_ID, Age, Gender, Zip_Code, Card_Type
    - Location: City, State, Hour_of_Day, Day_of_Week, Distance_From_Home
    - Transaction: Merchant_Category, Time_Taken_ms, Used_Chip, 
                   Total_Transactions_Day, Average_Amount_Day
    - Risk: Is_Foreign, IP_Country, Card_Present, Risk_Score
```

**Data Characteristics**:
- **Total Features**: 23 columns
- **Target Variable**: `Is_Fraud` (binary: 0=legitimate, 1=fraud)
- **Data Types**: Mixed (numerical, categorical, temporal, boolean)
- **Class Distribution**: Imbalanced (typical fraud rate: 1-2%)

### Feature Engineering

The raw features undergo transformation to enhance model learning:

**Temporal Features**:
```python
df['Hour_of_Day'] = df['Timestamp'].dt.hour
df['Day_of_Week'] = df['Timestamp'].dt.dayofweek  # 0=Monday, 6=Sunday
df['Is_Weekend'] = df['Day_of_Week'].isin([5, 6]).astype(int)
```

**Categorical Encoding**:
```python
# Label Encoding for tree-based models (ordinal relationships)
from sklearn.preprocessing import LabelEncoder

categorical_features = ['Gender', 'Card_Type', 'City', 'State', 
                        'Merchant_Category', 'IP_Country']

for col in categorical_features:
    le = LabelEncoder()
    df[col + '_encoded'] = le.fit_transform(df[col])
```

**Numerical Scaling** (for XGBoost optimization):
```python
from sklearn.preprocessing import StandardScaler

numerical_features = ['Amount', 'Age', 'Distance_From_Home', 
                      'Time_Taken_ms', 'Risk_Score']

scaler = StandardScaler()
df[numerical_features] = scaler.fit_transform(df[numerical_features])
```

**Derived Risk Indicators**:
```python
# Transaction velocity
df['Amount_per_Transaction_Ratio'] = df['Amount'] / df['Average_Amount_Day']

# Geographic risk
df['Foreign_and_CardNotPresent'] = (df['Is_Foreign'] & ~df['Card_Present']).astype(int)

# Time-based risk
df['Unusual_Hour'] = df['Hour_of_Day'].isin(range(0, 6)).astype(int)  # Midnight-6am
```

### Train-Test Split Strategy

**Stratified Splitting**:
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 80-20 split
    stratify=y,         # Maintain class distribution
    random_state=42     # Reproducibility
)
```

**Why Stratification?** 
With imbalanced data (fraud is rare), stratification ensures both train and test sets have proportional fraud representation. Without stratification, random splits could result in test sets with no fraud cases.

**Split Statistics**:
- Training Set: 80% of data (~40 samples in the example)
- Test Set: 20% of data (~10 samples in the example)
- Fraud Ratio Preserved: Both sets maintain original fraud percentage

---

## Model Training Configuration

### Decision Tree Training

**Hyperparameters**:
```python
from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    criterion='gini',           # Impurity measure
    max_depth=10,               # Prevent overfitting
    min_samples_split=5,        # Min samples to split node
    min_samples_leaf=2,         # Min samples in leaf
    random_state=42,
    class_weight='balanced'     # Handle imbalanced classes
)

dt_model.fit(X_train, y_train)
```

**Training Process**:
1. Recursive binary splitting on features
2. Gini impurity calculated at each node
3. Best split selected (maximizes information gain)
4. Pruning applied based on `max_depth` and sample constraints
5. Class weights adjust decision boundaries for fraud minority class

**Resource Utilization**:
- **Training Time**: 82.9 seconds (fastest among three models)
- **RAM Delta**: -0.18 GB (memory efficient, likely due to garbage collection)
- **Model Size**: 0.15 MB (most compact)

**Analysis**: Decision Tree's speed advantage stems from:
- Single tree structure (no ensemble overhead)
- Greedy algorithm (doesn't explore all possible splits)
- Minimal memory allocations during training

---

### Random Forest Training

**Hyperparameters**:
```python
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,           # Number of trees
    max_depth=15,               # Individual tree depth
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',        # Features per split: √23 ≈ 5
    bootstrap=True,             # Enable bagging
    oob_score=True,             # Out-of-bag validation
    n_jobs=-1,                  # Parallel training
    random_state=42,
    class_weight='balanced'
)

rf_model.fit(X_train, y_train)
```

**Training Process**:
1. Bootstrap sampling: 200 random subsets (with replacement)
2. For each subset: Train a decision tree
3. At each node: Consider √23 ≈ 5 random features
4. No pruning (trees grow to max depth)
5. Out-of-bag samples used for internal validation
6. Parallel processing across CPU cores

**Resource Utilization**:
- **Training Time**: 992.0 seconds (slowest, but expected for 200 trees)
- **RAM Delta**: +0.17 GB (ensemble storage overhead)
- **Model Size**: 41.45 MB (largest, stores all 200 trees)

**Analysis**: Random Forest's computational cost is explained by:
- 200 independent decision trees (200× base tree cost)
- Feature randomness requires recalculating splits
- Bootstrap sampling creates 200× data copies
- Model serialization stores full forest structure

**Optimization Opportunities**:
- Reduce `n_estimators` to 50-100 for 4-5× speedup
- Lower `max_depth` to 10 for smaller model size
- Trade-off: Slight performance decrease for efficiency

---

### XGBoost Training

**Hyperparameters**:
```python
import xgboost as xgb

# Calculate class weight for imbalanced data
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

xgb_model = xgb.XGBClassifier(
    learning_rate=0.1,          # Step size shrinkage
    n_estimators=100,           # Boosting rounds
    max_depth=6,                # Tree depth
    min_child_weight=1,         # Min sum of instance weight in child
    gamma=0.1,                  # Min loss reduction for split
    subsample=0.8,              # Row sampling per tree
    colsample_bytree=0.8,       # Column sampling per tree
    reg_alpha=0.1,              # L1 regularization
    reg_lambda=1.0,             # L2 regularization
    scale_pos_weight=scale_pos_weight,  # Handle imbalance
    objective='binary:logistic',
    eval_metric='auc',
    random_state=42,
    tree_method='hist'          # Histogram-based algorithm (faster)
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=10,   # Stop if no improvement
    verbose=False
)
```

**Training Process**:
1. Initialize predictions: ŷ⁽⁰⁾ = 0
2. For each boosting round (1 to 100):
   - Calculate gradients and Hessians
   - Build tree to fit residuals
   - Add tree to ensemble: ŷ⁽ᵗ⁾ = ŷ⁽ᵗ⁻¹⁾ + η·fₜ(X)
   - Evaluate on test set
3. Early stopping: If AUC doesn't improve for 10 rounds, stop
4. Regularization applied to prevent overfitting

**Resource Utilization**:
- **Training Time**: 284.8 seconds (moderate)
- **RAM Delta**: +0.08 GB (efficient gradient storage)
- **Model Size**: 5.48 MB (compact compared to Random Forest)

**Analysis**: XGBoost balances efficiency and performance through:
- Sequential boosting (learns from errors progressively)
- Histogram binning (reduces feature split computations)
- Column subsampling (0.8) reduces computation per tree
- Early stopping (likely stopped before 100 rounds)
- Regularization keeps trees shallow and simple

---

## Training Statistics Comparison

![Training Stats](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/stats.png)

### Training Time Analysis

| Model | Training Time (s) | Relative Speed | Parallelizable? |
|-------|-------------------|----------------|-----------------|
| Decision Tree | 82.9 | 1.0× (baseline) | No |
| XGBoost | 284.8 | 3.4× slower | Yes (limited) |
| Random Forest | 992.0 | 12.0× slower | Yes (full) |

**Key Insights**:

1. **Decision Tree Efficiency**: Single-threaded, greedy algorithm is inherently fast. No ensemble overhead.

2. **XGBoost Moderate Cost**: Sequential boosting limits parallelization, but histogram optimization and early stopping keep training manageable.

3. **Random Forest Trade-off**: Embarrassingly parallel (each tree independent), but 200 trees dominate total time. Highly suitable for distributed computing.

**Production Consideration**: For frequent retraining (e.g., daily), Decision Tree or XGBoost preferred. Random Forest better for offline, batch training scenarios.

---

### Memory Utilization Analysis

| Model | RAM Delta (GB) | Model Size (MB) | Memory Efficiency |
|-------|----------------|-----------------|-------------------|
| Decision Tree | -0.18 | 0.15 | ⭐⭐⭐⭐⭐ |
| XGBoost | +0.08 | 5.48 | ⭐⭐⭐⭐ |
| Random Forest | +0.17 | 41.45 | ⭐⭐ |

**RAM Delta Interpretation**:
- **Negative Delta (DT)**: Garbage collection during training reclaimed more memory than model used
- **Positive Delta (RF, XGB)**: Net memory increase due to ensemble structures

**Model Size Impact**:
- **Decision Tree**: 0.15 MB → fits in CPU cache, ultra-fast inference
- **XGBoost**: 5.48 MB → reasonable for production deployment
- **Random Forest**: 41.45 MB → requires careful memory management at scale

**Deployment Implications**:

For cloud deployment (AWS Lambda, Google Cloud Functions):
- Decision Tree: Any tier (minimal resources)
- XGBoost: Standard tier (2-4 GB RAM)
- Random Forest: High-memory tier (8+ GB RAM for headroom)

For edge deployment (mobile, IoT):
- Decision Tree: Fully viable
- XGBoost: Viable with optimization
- Random Forest: Impractical without model compression

---

## Training Optimization Strategies

### Hyperparameter Tuning

**Grid Search** (exhaustive but slow):
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(),
    param_grid,
    cv=5,                    # 5-fold cross-validation
    scoring='f1',            # Optimize F1-score
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
```

**Randomized Search** (faster, good approximation):
```python
from sklearn.model_selection import RandomizedSearchCV

param_distributions = {
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': range(3, 15),
    'n_estimators': range(50, 200, 10),
    'gamma': [0, 0.1, 0.2, 0.5]
}

random_search = RandomizedSearchCV(
    xgb.XGBClassifier(),
    param_distributions,
    n_iter=50,               # Try 50 random combinations
    cv=5,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)
```

### Cross-Validation Strategy

**Stratified K-Fold** for imbalanced data:
```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
    y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
    
    model.fit(X_fold_train, y_fold_train)
    score = model.score(X_fold_val, y_fold_val)
    print(f"Fold {fold + 1} Score: {score:.4f}")
```

Benefits:
- Reduces overfitting risk
- More robust performance estimates
- Validates across different data distributions

---

## Class Imbalance Handling

Fraud detection is inherently imbalanced (fraud << legitimate). Multiple strategies applied:

### 1. Class Weighting
```python
# Scikit-learn models
class_weight='balanced'  # Weights inversely proportional to class frequency

# XGBoost
scale_pos_weight = n_negative / n_positive  # Manual calculation
```

**Effect**: Increases penalty for misclassifying minority class (fraud), forcing model to learn fraud patterns better.

### 2. SMOTE (Synthetic Minority Oversampling)
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
```

**Effect**: Generates synthetic fraud examples by interpolating between existing fraud cases.

### 3. Threshold Adjustment
```python
# Default threshold: 0.5
# Adjusted for recall: 0.3 (more aggressive fraud detection)
# Adjusted for precision: 0.7 (conservative, fewer false positives)

y_pred_proba = model.predict_proba(X_test)[:, 1]
y_pred_adjusted = (y_pred_proba >= 0.3).astype(int)
```

**Effect**: Shifts decision boundary to optimize desired metric (precision vs. recall trade-off).

---

## Training Reproducibility

All training runs use fixed random seeds for reproducibility:

```python
# Python built-in
import random
random.seed(42)

# NumPy
np.random.seed(42)

# Scikit-learn
random_state=42  # In all model constructors

# XGBoost
random_state=42
```

**Importance**: 
- Enables comparison across experiments
- Facilitates debugging
- Ensures model versioning consistency

**Note**: Full reproducibility also requires:
- Fixed library versions (requirements.txt)
- Deterministic hardware operations (limit CPU threads)
- Controlled data order

---

## Training Pipeline Summary

The complete training workflow:

1. **Data Generation**: Synthetic dataset with 23 features
2. **Feature Engineering**: Encoding, scaling, derived features
3. **Train-Test Split**: 80-20 stratified split
4. **Model Training**:
   - Decision Tree: 82.9s, 0.15 MB
   - Random Forest: 992.0s, 41.45 MB
   - XGBoost: 284.8s, 5.48 MB
5. **Hyperparameter Tuning**: Grid/Random search with cross-validation
6. **Class Imbalance Handling**: Weighting, SMOTE, threshold tuning
7. **Model Serialization**: Saved via joblib for deployment

**Next Steps**: Evaluate trained models on test set to measure real-world performance (see [Metrics →](metrics)).

---

**Navigation**: [← Algorithms](algorithms) | [Home](home) | [Metrics →](metrics)