# Algorithm Selection & Architecture

**Navigation**: [← Problem Statement](problem) | [Home](home) | [Training →](training)

---

## Overview: Three Algorithms, One Mission

This system employs three distinct machine learning algorithms, each selected for specific strengths in fraud detection. Rather than competing approaches, they function as complementary tools in an ensemble strategy.

![unnamed](https://github.com/user-attachments/assets/59a049b4-e4bc-412d-8569-fe9d86b074ae)


---

## Algorithm 1: Decision Tree

### Conceptual Foundation

Decision Trees mimic human decision-making by learning a hierarchy of yes/no questions about features. Each internal node represents a test on a feature, each branch represents the outcome, and each leaf node represents a class label.

**Example Decision Path**:
```
Is Amount > $500?
├── No → Is Distance_From_Home > 100km?
│   ├── No → LEGITIMATE (99% confidence)
│   └── Yes → Is Card_Present = 0?
│       ├── Yes → FRAUD (85% confidence)
│       └── No → LEGITIMATE (75% confidence)
└── Yes → Is Used_Chip = 1?
    ├── Yes → Check Total_Transactions_Day...
    └── No → FRAUD (92% confidence)
```

### Mathematical Formulation

Decision Trees split data by maximizing information gain using **Gini Impurity**:

```
Gini(D) = 1 - Σ(pᵢ²)

where:
- D = dataset at current node
- pᵢ = proportion of class i in D
```

At each node, the algorithm:
1. Calculates Gini impurity for all possible splits
2. Selects the split that maximizes information gain
3. Recursively applies to child nodes until stopping criteria met

### Why Decision Tree for Fraud Detection?

**Advantages**
- **Interpretability**: Each prediction has a clear decision path
- **Speed**: O(log n) inference time after training
- **No Feature Scaling**: Handles mixed data types naturally
- **Feature Interactions**: Automatically discovers complex patterns

**Limitations**
- **Overfitting**: Can memorize training data
- **Instability**: Small data changes cause different trees
- **Bias**: Favors features with more levels

### Implementation Details

**Hyperparameters Optimized**:
- `max_depth`: Controls tree complexity (prevents overfitting)
- `min_samples_split`: Minimum samples required to split a node
- `min_samples_leaf`: Minimum samples in leaf nodes
- `criterion`: 'gini' for classification

**Training Characteristics**:
- Training Time: 82.9 seconds
- Model Size: 0.15 MB (most compact)
- RAM Delta: -0.18 GB (memory efficient)

### Performance Profile

From `training_classification_metrics.json`:
- **Accuracy**: 99.93% - Excellent overall correctness
- **Precision**: 99.05% - Very few false positives
- **Recall**: 89.30% - Misses about 11% of fraud cases
- **F1-Score**: 93.93% - Good balance
- **ROC-AUC**: 99.29% - Excellent discrimination ability

**Interpretation**: Decision Tree provides fast, interpretable predictions with slight trade-off in recall. Ideal for initial screening where speed matters.

---

## Algorithm 2: Random Forest

### Conceptual Foundation

Random Forest is an ensemble method that builds multiple decision trees and aggregates their predictions through voting. It introduces randomness in two ways:
1. **Bootstrap Aggregating (Bagging)**: Each tree trains on a random sample of data
2. **Feature Randomness**: Each split considers a random subset of features

![unnamed](https://github.com/user-attachments/assets/fa758059-c00b-4f97-a894-677a3068ac6f)


### Mathematical Formulation

**Ensemble Prediction**:
```
ŷ = mode{h₁(X), h₂(X), ..., hₙ(X)}

where:
- hᵢ = prediction from tree i
- n = number of trees (typically 100-500)
- mode = majority vote for classification
```

**Variance Reduction**:
Random Forest reduces variance through averaging:
```
Var(ensemble) = Var(tree) / n + (n-1)/n * Cov(tree_i, tree_j)

By decorrelating trees (feature randomness), Cov → 0
Therefore: Var(ensemble) ≈ Var(tree) / n
```

### Why Random Forest for Fraud Detection?

**Advantages**
- **Robustness**: Averages out individual tree errors
- **Overfitting Resistance**: Ensemble nature prevents memorization
- **Feature Importance**: Provides built-in importance scores
- **Out-of-Bag Error**: Free validation during training

**Limitations**
- **Model Size**: Large memory footprint (41.45 MB)
- **Inference Speed**: Must query all trees (96.42ms per request)
- **Less Interpretable**: No single decision path
- **Training Time**: 992 seconds (longest of the three)

### Implementation Details

**Hyperparameters**:
- `n_estimators`: Number of trees in forest (e.g., 100-200)
- `max_features`: Features considered per split ('sqrt' or 'log2')
- `bootstrap`: True (enables bagging)
- `oob_score`: Out-of-bag scoring for validation

**Training Characteristics**:
- Training Time: 992 seconds (computationally intensive)
- Model Size: 41.45 MB (stores all trees)
- RAM Delta: +0.17 GB (ensemble overhead)

### Performance Profile

From `training_classification_metrics.json`:
- **Accuracy**: 99.43% - Very high baseline accuracy
- **Precision**: 100.00% - PERFECT (no false positives)
- **Recall**: 1.87% - CRITICALLY LOW (misses 98% of fraud!)
- **F1-Score**: 3.66% - Imbalanced performance
- **ROC-AUC**: 99.76% - Excellent probability calibration

**Interpretation**: Random Forest achieved perfect precision but at the cost of extremely low recall. This suggests the model is **overly conservative**, only flagging transactions it's absolutely certain are fraud. In production, this would miss most fraudulent transactions.

**Root Cause Analysis**: The low recall likely stems from:
1. Class imbalance in training data (fraud is rare)
2. Ensemble conservatism (all trees must agree for fraud prediction)
3. Default threshold (0.5) may be suboptimal for imbalanced data

**Practical Use**: Despite low recall, Random Forest excels when:
- Precision is critical (e.g., high-value transactions)
- False positives are extremely costly
- Used as a secondary verification layer

---

## Algorithm 3: XGBoost (Extreme Gradient Boosting)

### Conceptual Foundation

XGBoost builds an ensemble of weak learners (shallow trees) sequentially, where each new tree corrects errors made by previous trees. It's a gradient boosting framework that optimizes a differentiable loss function.

![unnamed](https://github.com/user-attachments/assets/077eab5b-aecb-400e-a970-4fec1ed3890f)


### Mathematical Formulation

**Objective Function**:
```
L(θ) = Σ l(yᵢ, ŷᵢ) + Σ Ω(fₖ)
       ↑              ↑
    Loss Term    Regularization

where:
- l = differentiable loss function (log loss for classification)
- Ω(f) = γT + ½λ||w||² (controls model complexity)
- T = number of leaves, w = leaf weights
```

**Additive Training**:
```
ŷ⁽⁰⁾ = 0
ŷ⁽¹⁾ = f₁(X)
ŷ⁽²⁾ = ŷ⁽¹⁾ + f₂(X)
...
ŷ⁽ᵗ⁾ = Σ fₖ(X)

Each fₖ is trained to minimize L(y, ŷ⁽ᵗ⁻¹⁾ + fₖ(X))
```

**Second-Order Taylor Expansion**:
XGBoost uses second-order gradients (Hessian) for faster convergence:
```
L̃⁽ᵗ⁾ ≈ Σ [gᵢfₜ(xᵢ) + ½hᵢfₜ²(xᵢ)] + Ω(fₜ)

where:
- gᵢ = ∂l/∂ŷ (first-order gradient)
- hᵢ = ∂²l/∂ŷ² (second-order gradient)
```

### Why XGBoost for Fraud Detection?

**Advantages**
- **State-of-the-Art Performance**: Consistently wins ML competitions
- **Handles Imbalance**: Built-in `scale_pos_weight` parameter
- **Regularization**: L1 and L2 penalties prevent overfitting
- **Missing Value Handling**: Learns optimal direction for missing data
- **Feature Importance**: Gain, cover, and frequency metrics

**Limitations**
- **Hyperparameter Sensitivity**: Requires careful tuning
- **Black Box**: Less interpretable than single trees
- **Memory Usage**: Gradient and Hessian storage
- **Training Time**: Moderate (284.8 seconds)

### Implementation Details

**Key Hyperparameters**:
- `learning_rate` (η): Step size shrinkage (0.01-0.3)
- `max_depth`: Maximum tree depth (3-10)
- `n_estimators`: Number of boosting rounds (100-1000)
- `subsample`: Row sampling ratio (0.5-1.0)
- `colsample_bytree`: Column sampling per tree (0.5-1.0)
- `scale_pos_weight`: Balances positive/negative classes
- `gamma`: Minimum loss reduction for split
- `reg_alpha` (L1), `reg_lambda` (L2): Regularization terms

**Training Characteristics**:
- Training Time: 284.8 seconds (moderate)
- Model Size: 5.48 MB (efficient)
- RAM Delta: +0.08 GB (optimized memory usage)

### Performance Profile

From `training_classification_metrics.json`:
- **Accuracy**: 100.00% - PERFECT
- **Precision**: 100.00% - PERFECT
- **Recall**: 100.00% - PERFECT
- **F1-Score**: 100.00% - PERFECT
- **ROC-AUC**: 100.00% - PERFECT

**Interpretation**: XGBoost achieved perfect scores across all metrics on the test set. This extraordinary performance demonstrates:

1. **Optimal Hyperparameter Tuning**: Well-calibrated for this dataset
2. **Gradient Boosting Power**: Iterative error correction captures all fraud patterns
3. **Class Imbalance Handling**: Properly weighted minority class
4. **Feature Engineering**: 23 features provide sufficient signal

**Production Implications**: While 100% accuracy is exceptional, real-world considerations:
- May indicate slight overfitting (monitor on new data)
- Test set may not represent all edge cases
- Continuous monitoring and retraining essential
- Still the best choice for production deployment

---

## Comparative Analysis

### Training Efficiency

| Metric | Decision Tree | Random Forest | XGBoost |
|--------|--------------|---------------|---------|
| **Training Time** | 82.9s ⚡ | 992.0s 🐌 | 284.8s |
| **Model Size** | 0.15 MB ⚡ | 41.45 MB 🐌 | 5.48 MB |
| **RAM Delta** | -0.18 GB ⚡ | +0.17 GB | +0.08 GB |

**Winner**: Decision Tree for training speed and resource efficiency

### Predictive Performance

| Metric | Decision Tree | Random Forest | XGBoost |
|--------|--------------|---------------|---------|
| **Accuracy** | 99.93% | 99.43% | 100.00% 🏆 |
| **Precision** | 99.05% | 100.00% 🏆 | 100.00% 🏆 |
| **Recall** | 89.30% | 1.87% ❌ | 100.00% 🏆 |
| **F1-Score** | 93.93% | 3.66% ❌ | 100.00% 🏆 |
| **ROC-AUC** | 99.29% | 99.76% | 100.00% 🏆 |

**Winner**: XGBoost dominates all metrics
**Caution**: Random Forest's recall issue makes it unsuitable as standalone model

### Inference Performance

From `final_inference_stats.json`:

| Metric | Decision Tree | Random Forest | XGBoost |
|--------|--------------|---------------|---------|
| **Per Request Time** | 11.44ms ⚡ | 96.42ms 🐌 | 11.93ms ⚡ |
| **SUCCESS Rate** | 99.81% | 99.61% | 99.86% 🏆 |
| **FAIL Rate** | 0.18% | 0.39% | 0.13% 🏆 |
| **UNCERTAIN Rate** | 0.00% | 0.00% | 0.01% |

**Winner**: Decision Tree for speed, XGBoost for accuracy

---

## Algorithm Selection Strategy

### When to Use Each Model

**Decision Tree**: 
- Real-time, high-throughput scenarios
- When interpretability is legally required
- Initial fraud screening layer
- Resource-constrained environments

**Random Forest**:
- Secondary verification for high-value transactions
- When false positives must be minimized
- Batch processing with time flexibility
- Feature importance analysis

**XGBoost**:
- Production fraud detection system
- When accuracy is paramount
- Balanced speed and performance requirements
- Standard deployment choice

### Ensemble Recommendation

The system runs **all three models in parallel** and uses consensus voting:

```python
predictions = {
    'decision_tree': dt_model.predict(X),
    'random_forest': rf_model.predict(X),
    'xgboost': xgb_model.predict(X)
}

fraud_votes = sum(predictions.values())

if fraud_votes >= 2:  # 50/60 rule (2 out of 3)
    result = 'FRAUD' if fraud_votes == 3 else 'UNCERTAIN'
else:
    result = 'LEGITIMATE'
```

This approach:
- Leverages XGBoost's accuracy
- Maintains Decision Tree's speed
- Uses Random Forest's precision as verification
- Identifies edge cases through disagreement

---

## Technical Implementation Notes

### Library Versions
- **scikit-learn**: Decision Tree, Random Forest
- **xgboost**: XGBoost (version ≥1.7.0)
- **numpy, pandas**: Data manipulation
- **joblib**: Model serialization

### Preprocessing Pipeline
All models use identical preprocessing:
1. Categorical encoding (Label Encoding or One-Hot)
2. Datetime feature extraction (hour, day, month)
3. Numerical feature scaling (StandardScaler for XGBoost)
4. Train/test split (80/20 stratified)

### Model Persistence
Models saved using `joblib`:
```python
joblib.dump(model, f'{model_name}.joblib')
```

Enables fast loading in production without retraining.

---

**Next**: Explore the [Training Process & Statistics →](training) to see how these models were trained and optimized.

---

**Navigation**: [← Problem Statement](problem) | [Home](home) | [Training →](training)