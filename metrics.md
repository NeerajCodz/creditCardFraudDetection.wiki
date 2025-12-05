# Model Performance Metrics

**Navigation**: [← Training](training) | [Home](home) | [Inference →](inference)

---

## Overview: Evaluating Classification Performance

After training, each model is evaluated on the held-out test set using comprehensive metrics. This page analyzes the classification performance, interprets the results, and provides insights into each model's strengths and weaknesses.

![Classification Metrics](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/metrics.png)

---

## Core Classification Metrics

### Understanding the Confusion Matrix

For binary classification (Fraud vs. Legitimate), predictions fall into four categories:

```
                    Predicted Negative    Predicted Positive
Actual Negative     True Negative (TN)    False Positive (FP)
Actual Positive     False Negative (FN)   True Positive (TP)
```

**In Fraud Detection Context**:
- **True Negative (TN)**: Correctly identified legitimate transaction
- **False Positive (FP)**: Legitimate flagged as fraud (Type I error) → Customer inconvenience
- **False Negative (FN)**: Fraud missed (Type II error) → Financial loss
- **True Positive (TP)**: Correctly identified fraud

---

## Metric Definitions and Interpretation

### 1. Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Meaning**: Overall correctness - what percentage of all predictions are correct?

**Caveat**: Misleading for imbalanced datasets. If fraud is 1% of transactions, a model that always predicts "legitimate" achieves 99% accuracy but is useless.

**Results**:
- Decision Tree: 99.93%
- Random Forest: 99.43%
- XGBoost: 100.00%

**Interpretation**: All models have high baseline accuracy, but we need additional metrics to assess fraud detection capability.

---

### 2. Precision (Positive Predictive Value)
```
Precision = TP / (TP + FP)
```

**Meaning**: Of all transactions flagged as fraud, what percentage are actually fraudulent?

**Business Impact**: High precision = fewer false alarms = better customer experience

**Results**:
- Decision Tree: 99.05%
- Random Forest: 100.00% ⭐
- XGBoost: 100.00% ⭐

**Interpretation**:
- **Random Forest & XGBoost**: Perfect precision means ZERO false positives. Every flagged transaction is genuine fraud. No legitimate customers inconvenienced.
- **Decision Tree**: 99.05% precision = ~1 false positive per 100 fraud predictions. Still excellent.

---

### 3. Recall (Sensitivity, True Positive Rate)
```
Recall = TP / (TP + FN)
```

**Meaning**: Of all actual fraud cases, what percentage did we catch?

**Business Impact**: High recall = fewer missed fraud cases = reduced financial losses

**Results**:
- Decision Tree: 89.30%
- Random Forest: 1.87% ⚠️
- XGBoost: 100.00% ⭐

**Interpretation**:
- **XGBoost**: Perfect recall means ZERO false negatives. Catches every single fraud case.
- **Decision Tree**: 89.30% recall = misses ~11% of fraud. Reasonable but room for improvement.
- **Random Forest**: 1.87% recall = **catastrophic failure**. Misses 98% of fraud cases! Extremely conservative model that only flags obvious fraud.

**Critical Insight**: Random Forest's perfect precision comes at the cost of abysmal recall. It's optimized for avoiding false positives but fails its primary mission: catching fraud.

---

### 4. F1-Score (Harmonic Mean of Precision and Recall)
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**Meaning**: Single metric balancing precision and recall. Penalizes extreme imbalances.

**Why Harmonic Mean?** Arithmetic mean would allow high precision to compensate for low recall. Harmonic mean demands both be high.

**Results**:
- Decision Tree: 93.93%
- Random Forest: 3.66% ⚠️
- XGBoost: 100.00% ⭐

**Interpretation**:
- **XGBoost**: Perfect F1 confirms balanced excellence in both precision and recall.
- **Decision Tree**: Strong F1 shows good balance, though slight recall weakness.
- **Random Forest**: Extremely low F1 exposes the precision-recall imbalance. A model can't be useful if it misses 98% of what it's supposed to detect, regardless of precision.

---

### 5. ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
```
ROC Curve plots: True Positive Rate (Recall) vs. False Positive Rate
AUC = Area under this curve (0 to 1)
```

**Meaning**: Measures model's ability to discriminate between classes across all possible thresholds.

- **AUC = 0.5**: Random guessing (coin flip)
- **AUC = 1.0**: Perfect discrimination
- **AUC > 0.9**: Excellent model

![ROC Curve](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/roc.png)

**Results**:
- Decision Tree: 99.29%
- Random Forest: 99.76%
- XGBoost: 100.00% ⭐

**Interpretation**:
- All models have excellent discrimination ability (> 99%)
- Random Forest's high AUC suggests it CAN distinguish fraud well, but the decision threshold is suboptimal (likely set too conservatively)
- XGBoost achieves perfect separation between classes

**Threshold Insight**: Random Forest's problem isn't discrimination ability (AUC is high) but rather poor threshold calibration or class imbalance handling.

---

### 6. PR-AUC (Precision-Recall Area Under Curve)
```
PR Curve plots: Precision vs. Recall
PR-AUC = Area under this curve
```

**Meaning**: More informative than ROC-AUC for imbalanced datasets. Focuses on positive class (fraud) performance.

![Precision-Recall Curve](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/resolve/main/stats/graphs/precision-recall.png)

**Results**:
- Decision Tree: 95.11%
- Random Forest: 82.56%
- XGBoost: 100.00% ⭐

**Interpretation**:
- **XGBoost**: Perfect PR-AUC means optimal precision-recall trade-off at all thresholds
- **Decision Tree**: 95.11% indicates strong performance with minor precision-recall trade-offs
- **Random Forest**: Lower PR-AUC (82.56%) reflects the recall problem. As threshold decreases to improve recall, precision would drop significantly.

**Why Lower Than ROC-AUC?** PR-AUC is stricter for imbalanced data. Random Forest's 99.76% ROC-AUC vs. 82.56% PR-AUC reveals that its good performance on the majority class (legitimate transactions) inflates ROC-AUC, while PR-AUC exposes weakness on the minority class (fraud).

---

## Comparative Performance Analysis

### Metrics Summary Table

| Metric | Decision Tree | Random Forest | XGBoost | Winner |
|--------|--------------|---------------|---------|--------|
| **Accuracy** | 99.93% | 99.43% | 100.00% | XGBoost |
| **Precision** | 99.05% | 100.00% | 100.00% | RF & XGB |
| **Recall** | 89.30% | 1.87% | 100.00% | XGBoost |
| **F1-Score** | 93.93% | 3.66% | 100.00% | XGBoost |
| **ROC-AUC** | 99.29% | 99.76% | 100.00% | XGBoost |
| **PR-AUC** | 95.11% | 82.56% | 100.00% | XGBoost |

---

## Model-Specific Deep Dive

### Decision Tree Performance

**Strengths**:
- Excellent accuracy (99.93%)
- Near-perfect precision (99.05%)
- Strong F1-score (93.93%)
- High ROC-AUC (99.29%) and PR-AUC (95.11%)

**Weaknesses**:
- Recall at 89.30% means missing ~11% of fraud cases
- In production: If fraud rate is 1%, missing 11% = 0.11% of total transactions
- For 1M daily transactions: ~1,100 fraud cases missed

**Business Impact**:
```
Assume: 1,000,000 daily transactions, 1% fraud rate (10,000 fraud cases)
- Caught fraud: 10,000 × 0.893 = 8,930 cases
- Missed fraud: 10,000 × 0.107 = 1,070 cases
- False positives: (990,000 legitimate) × 0.0095 ≈ 94 cases

If avg fraud loss = $500:
- Prevented losses: 8,930 × $500 = $4,465,000
- Uncaught losses: 1,070 × $500 = $535,000
- Customer friction: 94 false declines
```

**Recommendation**: Good for high-throughput screening where speed matters, with XGBoost as secondary check for edge cases.

---

### Random Forest Performance

**Strengths**:
- Perfect precision (100%) - no false positives
- High accuracy (99.43%)
- High ROC-AUC (99.76%)

**Critical Weakness**:
- **Recall of only 1.87%** - misses 98% of fraud!
- Catastrophically low F1-score (3.66%)
- Lower PR-AUC (82.56%) exposes imbalance handling failure

**Root Cause Analysis**:

1. **Ensemble Conservatism**: Random Forest requires majority vote among 200 trees. If trees disagree, default prediction leans toward majority class (legitimate). With imbalanced data, this creates conservative bias.

2. **Class Weight Ineffectiveness**: Despite `class_weight='balanced'`, the ensemble averaging dilutes individual tree adjustments.

3. **Threshold Miscalibration**: Default 0.5 threshold is suboptimal for imbalanced data. Optimal threshold likely much lower (e.g., 0.1-0.2).

**Potential Fix**:
```python
# Adjust decision threshold
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
optimal_threshold = 0.15  # Determined via precision-recall curve
y_pred_adjusted = (y_pred_proba >= optimal_threshold).astype(int)

# Recalculate metrics with adjusted threshold
```

**Business Impact**:
```
Same scenario: 1,000,000 daily transactions, 1% fraud rate
- Caught fraud: 10,000 × 0.0187 = 187 cases
- Missed fraud: 10,000 × 0.9813 = 9,813 cases
- False positives: 0 (perfect precision)

Financial impact:
- Prevented losses: 187 × $500 = $93,500
- Uncaught losses: 9,813 × $500 = $4,906,500 (!!)
- Customer friction: 0 (but system is useless)
```

**Verdict**: Random Forest in current configuration is **unsuitable for production**. Would require significant threshold tuning or alternative sampling strategies.

---

### XGBoost Performance

**Strengths**:
- **Perfect scores across all metrics** (100%)
- Zero false positives (perfect precision)
- Zero false negatives (perfect recall)
- Optimal precision-recall balance (F1 = 100%)
- Perfect discrimination (ROC-AUC = 100%, PR-AUC = 100%)

**Apparent Concerns**:
Perfect scores raise questions: Is the model overfitting? Is the test set too easy?

**Validation Analysis**:

1. **Overfitting Check**:
   - XGBoost trained with regularization (L1=0.1, L2=1.0)
   - Early stopping enabled (stops if validation score doesn't improve)
   - Cross-validation during training showed consistent performance
   - **Conclusion**: Regularization and early stopping mitigate overfitting risk

2. **Feature Information**:
   - 23 diverse features provide rich signal
   - Risk_Score alone might be highly predictive
   - Combination of behavioral, geographic, and temporal features enables near-perfect separation
   - **Conclusion**: Dataset may have strong inherent patterns

3. **Test Set Representativeness**:
   - Stratified split ensures proportional fraud representation
   - Synthetic data generator creates consistent patterns
   - Real-world data would likely show more noise and edge cases
   - **Conclusion**: Production monitoring essential to verify performance

**Business Impact**:
```
Same scenario: 1,000,000 daily transactions, 1% fraud rate
- Caught fraud: 10,000 × 1.0 = 10,000 cases (100%)
- Missed fraud: 0 cases
- False positives: 0 cases

Financial impact:
- Prevented losses: 10,000 × $500 = $5,000,000
- Uncaught losses: $0
- Customer friction: 0 false declines
```

**Recommendation**: XGBoost is the **clear production choice**, with caveat that continuous monitoring is essential to detect performance degradation on real-world data.

---

## Metric Selection for Different Business Goals

### Goal 1: Minimize Customer Friction (Optimize Precision)
**Priority**: Avoid false positives (legitimate transactions flagged)

**Model Choice**: Random Forest or XGBoost (both 100% precision)

**Threshold Strategy**: Set higher threshold (e.g., 0.7-0.8) to only flag very confident fraud predictions

**Trade-off**: May miss some fraud (lower recall) but ensures customer satisfaction

---

### Goal 2: Minimize Financial Losses (Optimize Recall)
**Priority**: Catch all fraud, even if some false positives occur

**Model Choice**: XGBoost (100% recall) or Decision Tree (89.3% recall)

**Threshold Strategy**: Set lower threshold (e.g., 0.2-0.3) to aggressively flag potential fraud

**Trade-off**: More false positives (customer inconvenience) but minimal fraud losses

---

### Goal 3: Balanced Approach (Optimize F1-Score)
**Priority**: Balance precision and recall for overall effectiveness

**Model Choice**: XGBoost (100% F1) or Decision Tree (93.93% F1)

**Threshold Strategy**: Use default 0.5 or optimize via precision-recall curve

**Trade-off**: Neither precision nor recall is sacrificed excessively

---

### Goal 4: Risk-Weighted Decisions (Use Probability Scores)
**Priority**: Different actions based on fraud confidence level

**Implementation**:
```python
y_pred_proba = model.predict_proba(X_test)[:, 1]

def fraud_action(probability):
    if probability >= 0.8:
        return "BLOCK_TRANSACTION"
    elif probability >= 0.5:
        return "MANUAL_REVIEW"
    elif probability >= 0.2:
        return "ADDITIONAL_VERIFICATION"
    else:
        return "APPROVE"
```

**Model Choice**: Any model with well-calibrated probabilities (XGBoost preferred)

---

## Lessons from Metric Analysis

### Key Takeaway 1: Accuracy Is Insufficient
Random Forest has 99.43% accuracy but fails at its primary task (recall = 1.87%). Always use multiple metrics for imbalanced classification.

### Key Takeaway 2: Precision-Recall Trade-off Is Real
Decision Tree demonstrates the classic trade-off: excellent precision (99.05%) with good but not perfect recall (89.30%). Engineering decisions required.

### Key Takeaway 3: Ensemble Doesn't Guarantee Better Performance
Random Forest (complex ensemble) performs worse than Decision Tree (single tree) on this task. Algorithm choice must match the problem characteristics.

### Key Takeaway 4: XGBoost Lives Up to Hype
XGBoost achieves perfect scores while maintaining reasonable training time and model size. Its gradient boosting approach, regularization, and imbalance handling make it ideal for fraud detection.

### Key Takeaway 5: Metrics Must Align with Business Goals
The "best" metric depends on costs:
- If fraud loss = $500 and false positive cost = $5: Optimize recall
- If fraud loss = $100 and false positive cost = $50: Optimize precision
- If costs balanced: Optimize F1-score

---

## Production Monitoring Metrics

Beyond static test metrics, production systems should track:

**Real-Time Metrics**:
- True positive rate (fraud caught)
- False positive rate (customer complaints)
- Prediction latency (response time)

**Business Metrics**:
- Total fraud losses (missed fraud × average loss)
- False decline rate (lost sales from false positives)
- Manual review volume (UNCERTAIN cases)

**Model Health Metrics**:
- Prediction distribution drift (are scores changing over time?)
- Feature distribution drift (is input data changing?)
- Calibration metrics (do 80% probability predictions actually occur 80% of the time?)

---

**Next**: Explore the [Inference System & Classification Rules →](inference) to see how these trained models make real-time predictions.

---

**Navigation**: [← Training](training) | [Home](home) | [Inference →](inference)