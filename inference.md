# Inference System & Classification Rules

**Navigation**: [← Metrics](metrics) | [Home](home) | [Backend →](backend)

---

## Overview: From Training to Real-Time Predictions

After training, models are deployed for real-time inference—predicting fraud on live transactions. This page details the inference pipeline, the 50/60 consensus rule, performance characteristics, and classification logic.

![Prediction Performance](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/predict.png)

---

## Inference Architecture

### Deployment Flow

---
IMAGE:
A detailed flowchart showing the inference pipeline: 1) User submits transaction data through frontend, 2) API receives JSON payload, 3) Feature preprocessing (encoding, scaling), 4) Three parallel paths to Decision Tree, Random Forest, and XGBoost models, 5) Each returns prediction (0/1), 6) Consensus logic (50/60 rule) aggregates predictions, 7) Final classification (SUCCESS/FAIL/UNCERTAIN) returned to frontend. Use arrows to show data flow, include timing annotations, and use green for success paths, red for fail paths, and yellow for uncertain paths.
---

### Component Breakdown

**1. API Endpoint**
```python
@app.post("/predict")
def predict_fraud(transaction: TransactionInput):
    """
    Receives transaction data, runs inference, returns classification.
    """
    # Input validation
    features = extract_features(transaction)
    
    # Parallel model inference
    predictions = {
        'decision_tree': dt_model.predict([features])[0],
        'random_forest': rf_model.predict([features])[0],
        'xgboost': xgb_model.predict([features])[0]
    }
    
    # Consensus classification
    result = apply_50_60_rule(predictions)
    
    return {
        'classification': result,
        'predictions': predictions,
        'confidence': calculate_confidence(predictions)
    }
```

**2. Feature Preprocessing**
```python
def extract_features(transaction):
    """
    Transforms raw transaction into model-ready features.
    """
    features = []
    
    # Numerical features (no transformation)
    features.extend([
        transaction.amount,
        transaction.age,
        transaction.distance_from_home,
        transaction.time_taken_ms,
        transaction.risk_score
    ])
    
    # Categorical encoding (using pre-fitted encoders)
    features.extend([
        gender_encoder.transform([transaction.gender])[0],
        card_type_encoder.transform([transaction.card_type])[0],
        city_encoder.transform([transaction.city])[0],
        merchant_encoder.transform([transaction.merchant_category])[0]
    ])
    
    # Temporal features
    timestamp = datetime.fromisoformat(transaction.timestamp)
    features.extend([
        timestamp.hour,
        timestamp.weekday()
    ])
    
    # Boolean features
    features.extend([
        int(transaction.used_chip),
        int(transaction.is_foreign),
        int(transaction.card_present)
    ])
    
    return features
```

**3. Model Inference**
```python
# Efficient batch processing
import joblib

# Load models once at server startup
dt_model = joblib.load('decision_tree.joblib')
rf_model = joblib.load('random_forest.joblib')
xgb_model = joblib.load('xgboost.joblib')

# Inference (vectorized for performance)
def batch_predict(features_batch):
    """
    Predict on multiple transactions simultaneously.
    """
    return {
        'decision_tree': dt_model.predict(features_batch),
        'random_forest': rf_model.predict(features_batch),
        'xgboost': xgb_model.predict(features_batch)
    }
```

---

## The 50/60 Consensus Rule

### Concept: Ensemble Decision Making

Rather than relying on a single model, the system aggregates predictions from all three models using a **voting mechanism**:

```
Total Models: 3
Fraud Votes Needed: 2 (≥50% + 1) → "50/60 rule"
```

### Rule Logic

```python
def apply_50_60_rule(predictions):
    """
    Classify transaction based on model consensus.
    
    Returns:
        'SUCCESS': 0-1 models predict fraud (likely legitimate)
        'FAIL': All 3 models predict fraud (high confidence fraud)
        'UNCERTAIN': Exactly 2 models predict fraud (requires review)
    """
    fraud_votes = sum(predictions.values())
    
    if fraud_votes == 0:
        return 'SUCCESS'  # All models agree: legitimate
    elif fraud_votes == 1:
        return 'SUCCESS'  # Majority (2/3) say legitimate
    elif fraud_votes == 2:
        return 'UNCERTAIN'  # Split decision: needs review
    else:  # fraud_votes == 3
        return 'FAIL'  # All models agree: fraud
```

### Decision Matrix

| DT Pred | RF Pred | XGB Pred | Fraud Votes | Classification | Interpretation |
|---------|---------|----------|-------------|----------------|----------------|
| 0 | 0 | 0 | 0 | SUCCESS | All models confident: legitimate |
| 1 | 0 | 0 | 1 | SUCCESS | 2/3 majority: likely legitimate |
| 0 | 1 | 0 | 1 | SUCCESS | 2/3 majority: likely legitimate |
| 0 | 0 | 1 | 1 | SUCCESS | 2/3 majority: likely legitimate |
| 1 | 1 | 0 | 2 | UNCERTAIN | Split decision: needs human review |
| 1 | 0 | 1 | 2 | UNCERTAIN | Split decision: needs human review |
| 0 | 1 | 1 | 2 | UNCERTAIN | Split decision: needs human review |
| 1 | 1 | 1 | 3 | FAIL | All models confident: fraud |

---

## Classification Categories Explained

### SUCCESS (Legitimate Transaction)
**Definition**: 0-1 fraud votes (≤33% of models predict fraud)

**Meaning**: Transaction passes fraud detection with high confidence. Overwhelming majority (or unanimity) indicates legitimacy.

**Action**: Approve transaction automatically, no manual review needed.

**From `final_inference_stats.json`**:
- Decision Tree: 99.81% of predictions → SUCCESS
- Random Forest: 99.61% of predictions → SUCCESS
- XGBoost: 99.86% of predictions → SUCCESS

**Interpretation**: These percentages represent the fraction of test transactions that each model classified as definitely legitimate (fraud vote = 0). The high percentages reflect the imbalanced nature of fraud detection (legitimate transactions vastly outnumber fraud).

---

### FAIL (Fraudulent Transaction)
**Definition**: 3 fraud votes (100% of models predict fraud)

**Meaning**: All three models independently agree this is fraud. Extremely high confidence.

**Action**: Block transaction immediately, notify cardholder, flag for investigation.

**From `final_inference_stats.json`**:
- Decision Tree: 0.18% of predictions → FAIL
- Random Forest: 0.39% of predictions → FAIL
- XGBoost: 0.13% of predictions → FAIL

**Interpretation**: These low percentages indicate:
1. Fraud is rare in the dataset (realistic for production)
2. XGBoost has the lowest FAIL rate (0.13%), meaning it's the most stringent—only flags very obvious fraud
3. Random Forest's higher FAIL rate (0.39%) might indicate more aggressive fraud detection (but recall its low recall in training)

---

### UNCERTAIN (Requires Manual Review)
**Definition**: 2 fraud votes (models disagree)

**Meaning**: Split decision—one model says legitimate, two say fraud (or vice versa). Indicates edge case that needs human expertise.

**Action**: Route to manual review queue. Analyst examines transaction context, customer history, and additional signals.

**From `final_inference_stats.json`**:
- Decision Tree: 0.00% of predictions → UNCERTAIN
- Random Forest: 0.00% of predictions → UNCERTAIN
- XGBoost: 0.01% of predictions → UNCERTAIN

**Interpretation**: Extremely low UNCERTAIN rates (≤0.01%) indicate:
1. Models generally agree (consensus is common)
2. Ensemble stability—models trained on same data converge to similar decisions
3. Potential concern: If UNCERTAIN is too rare, system might benefit from higher sensitivity (catching edge cases)

**Production Consideration**: In real-world deployment, UNCERTAIN rate of 0.01% translates to:
- 1M daily transactions → ~100 manual reviews per day (manageable)
- Efficient human-in-the-loop workflow
- Opportunity for active learning (retrain on reviewed cases)

---

## Inference Performance Analysis

![Request Processing Time and RAM Usage](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/request_ram.png)

### Speed Metrics

From `final_inference_stats.json`:

| Model | Full Time (s) | Per Request (ms) | Throughput (req/s) |
|-------|--------------|------------------|---------------------|
| Decision Tree | 1.87 | 11.44 | 87.4 |
| Random Forest | 17.32 | 96.42 | 10.4 |
| XGBoost | 36.17 | 11.93 | 83.8 |

**Analysis**:

**Decision Tree: Speed Champion**
- 11.44ms per request → fastest inference
- "Full Time" of 1.87s likely represents batch processing of multiple transactions
- Throughput: ~87 requests/second on single thread
- **Why fast?**: Single tree, O(log n) traversal, minimal computation

**XGBoost: Balanced Performance**
- 11.93ms per request → nearly as fast as Decision Tree
- Throughput: ~84 requests/second
- Despite ensemble nature (100 trees), optimized C++ implementation keeps speed competitive
- **Why fast?**: Efficient gradient boosting, histogram-based splitting, hardware optimization

**Random Forest: Slowest**
- 96.42ms per request → 8× slower than Decision Tree
- Throughput: ~10 requests/second
- **Why slow?**: Must query all 200 trees, aggregate votes, pure Python overhead in sklearn

![Speed Comparison](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/speed.png)

### Latency Requirements

**Production SLA (Service Level Agreement)**:
- **Real-time payment processing**: < 100ms required
  - ✅ Decision Tree: 11.44ms (passes)
  - ✅ XGBoost: 11.93ms (passes)
  - ✅ Random Forest: 96.42ms (marginally passes)

- **Batch processing**: < 1s acceptable
  - ✅ All models pass

- **High-frequency trading fraud detection**: < 10ms
  - ✅ Decision Tree: 11.44ms (close, optimizable)
  - ⚠️ XGBoost: 11.93ms (close, optimizable)
  - ❌ Random Forest: 96.42ms (too slow)

**Optimization Strategies**:
1. **Model Quantization**: Reduce precision (float32 → float16) for 2× speedup
2. **ONNX Runtime**: Convert to ONNX format for optimized inference
3. **GPU Acceleration**: XGBoost supports GPU inference for large batches
4. **Caching**: Cache predictions for recurring transaction patterns
5. **Parallel Processing**: Run models on separate CPU cores

---

### Memory Utilization

From `final_inference_stats.json`:

| Model | RAM Usage (GB) | Memory Efficiency |
|-------|----------------|-------------------|
| Decision Tree | 2.37 | ⭐⭐⭐⭐⭐ |
| Random Forest | 2.44 | ⭐⭐⭐⭐ |
| XGBoost | 2.39 | ⭐⭐⭐⭐⭐ |

**Analysis**:
- All models use ~2.4 GB RAM during inference
- Relatively uniform despite different model sizes (0.15 MB vs. 41.45 MB)
- Suggests RAM usage dominated by Python runtime and data structures, not model size

**Production Implications**:
- Standard cloud instances (4 GB RAM) sufficient for all models
- Can run multiple model instances on same machine
- Horizontal scaling straightforward

---

## Confidence Calibration

Beyond binary classification, probability scores provide nuanced risk assessment:

```python
def get_fraud_probability(features):
    """
    Returns calibrated fraud probability from ensemble.
    """
    probas = []
    
    # Get probability from each model
    if hasattr(dt_model, 'predict_proba'):
        probas.append(dt_model.predict_proba([features])[0][1])
    
    if hasattr(rf_model, 'predict_proba'):
        probas.append(rf_model.predict_proba([features])[0][1])
    
    if hasattr(xgb_model, 'predict_proba'):
        probas.append(xgb_model.predict_proba([features])[0][1])
    
    # Average probabilities (ensemble)
    return np.mean(probas)
```

### Risk-Based Actions

```python
def fraud_action_from_probability(probability):
    """
    Maps fraud probability to business action.
    """
    if probability >= 0.9:
        return {
            'action': 'BLOCK',
            'reason': 'Extremely high fraud risk',
            'manual_review': False
        }
    elif probability >= 0.7:
        return {
            'action': 'CHALLENGE',
            'reason': 'High fraud risk - require 2FA',
            'manual_review': False
        }
    elif probability >= 0.4:
        return {
            'action': 'MANUAL_REVIEW',
            'reason': 'Moderate fraud risk',
            'manual_review': True
        }
    elif probability >= 0.2:
        return {
            'action': 'MONITOR',
            'reason': 'Low fraud risk - log for analysis',
            'manual_review': False
        }
    else:
        return {
            'action': 'APPROVE',
            'reason': 'Very low fraud risk',
            'manual_review': False
        }
```

This provides more granular control than binary classification:
- **High confidence (>90%)**: Immediate action (block)
- **Moderate confidence (40-70%)**: Additional verification
- **Low confidence (20-40%)**: Logging and monitoring
- **Very low (<20%)**: Standard approval

---

## Edge Case Handling

### Missing Features
```python
def handle_missing_features(transaction_data):
    """
    Imputes missing values using learned statistics.
    """
    # Numerical: Use median
    if pd.isna(transaction_data.get('amount')):
        transaction_data['amount'] = median_amount
    
    # Categorical: Use mode
    if not transaction_data.get('merchant_category'):
        transaction_data['merchant_category'] = mode_merchant
    
    # Boolean: Default to safe value
    if pd.isna(transaction_data.get('used_chip')):
        transaction_data['used_chip'] = True  # Chip usage is safer
    
    return transaction_data
```

### Out-of-Vocabulary Categories
```python
def handle_unknown_category(value, encoder, default='UNKNOWN'):
    """
    Handles categories not seen during training.
    """
    try:
        return encoder.transform([value])[0]
    except ValueError:
        # Category not in training set, use default encoding
        return encoder.transform([default])[0]
```

### Feature Distribution Drift
```python
def detect_drift(recent_features, training_stats):
    """
    Flags when input features diverge from training distribution.
    """
    for feature, value in recent_features.items():
        mean = training_stats[feature]['mean']
        std = training_stats[feature]['std']
        
        # Z-score > 3 indicates significant drift
        z_score = abs((value - mean) / std)
        if z_score > 3:
            logger.warning(f"Feature drift detected: {feature} z-score = {z_score}")
            # Optionally trigger model retraining
```

---

## Inference Pipeline Optimization

### Batching Strategy
```python
async def predict_batch(transactions: List[TransactionInput]):
    """
    Processes multiple transactions in single inference call.
    """
    # Extract features for all transactions
    features_batch = [extract_features(t) for t in transactions]
    
    # Batch inference (10-100× faster than sequential)
    dt_preds = dt_model.predict(features_batch)
    rf_preds = rf_model.predict(features_batch)
    xgb_preds = xgb_model.predict(features_batch)
    
    # Apply consensus rule to each transaction
    results = []
    for i in range(len(transactions)):
        predictions = {
            'decision_tree': dt_preds[i],
            'random_forest': rf_preds[i],
            'xgboost': xgb_preds[i]
        }
        results.append(apply_50_60_rule(predictions))
    
    return results
```

**Benefit**: Batching amortizes model loading overhead and enables vectorized operations.

### Caching Mechanism
```python
from functools import lru_cache

@lru_cache(maxsize=10000)
def predict_cached(features_tuple):
    """
    Caches predictions for identical feature sets.
    """
    features = list(features_tuple)
    return predict_fraud(features)

# Convert features to hashable tuple
features_tuple = tuple(extract_features(transaction))
result = predict_cached(features_tuple)
```

**Benefit**: Repeated identical transactions (e.g., subscription payments) return instantly from cache.

---

## Inference Monitoring

### Key Performance Indicators (KPIs)

**Latency Monitoring**:
- P50 (median latency): Target < 10ms
- P95 (95th percentile): Target < 50ms
- P99 (99th percentile): Target < 100ms

**Accuracy Monitoring**:
- Daily true positive rate
- Daily false positive rate
- Drift in SUCCESS/FAIL/UNCERTAIN distribution

**System Health**:
- Request throughput (req/s)
- Error rate (%)
- Model availability (uptime %)

### Alert Triggers
```python
# Latency spike
if p95_latency > 100:  # ms
    alert("Inference latency degraded")

# Prediction drift
if uncertain_rate > 5:  # %
    alert("High UNCERTAIN rate - model confidence dropping")

# Accuracy drop
if daily_fraud_catch_rate < 85:  # %
    alert("Fraud detection recall declining")
```

---

**Next**: Dive into the [Backend Architecture (Hugging Face) →](backend) to understand the Python implementation and API design.

---

**Navigation**: [← Metrics](metrics) | [Home](home) | [Backend →](backend)