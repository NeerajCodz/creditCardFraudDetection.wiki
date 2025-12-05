# System Workflow & Integration

**Navigation**: [← Frontend](frontend) | [Home](home) | [Future →](future)

---

## Overview: Complete System Operation

This page documents the end-to-end workflow, showing how all components—frontend, backend, models, and classification logic—work together to detect fraud in real-time.

---

## High-Level System Architecture

---
IMAGE:
A comprehensive system architecture diagram showing: 1) User at computer/mobile, 2) Vercel frontend (React/Next.js) with transaction form, 3) HTTPS requests to Hugging Face Spaces, 4) Backend server with FastAPI processing pipeline, 5) Three ML models running in parallel (Decision Tree, Random Forest, XGBoost), 6) Consensus logic applying 50/60 rule, 7) Response flow back to frontend with SUCCESS/FAIL/UNCERTAIN classification, 8) Visual result display to user. Use different colors for each layer: blue for frontend, green for backend, orange for models, purple for classification logic. Include timing annotations and data flow arrows.
---

---

## Detailed Workflow Steps

### Step 1: User Input (Frontend)

**Actor**: Customer or fraud analyst  
**Component**: Vercel Frontend (React)

**Process**:
1. User navigates to https://ai-credit-card-fraud-detection.vercel.app/
2. Fills out transaction form with 23 required fields:
   - Transaction details (ID, amount, timestamp)
   - Customer information (ID, age, gender, card type)
   - Location data (city, state, ZIP, distance from home)
   - Merchant details (category, processing time)
   - Risk indicators (foreign transaction, chip usage, risk score)

3. Client-side validation occurs on form submission:
   ```javascript
   const errors = validateTransactionForm(formData);
   if (errors) {
     showErrors(errors);
     return;
   }
   ```

4. Loading spinner displayed while awaiting response

**Data Flow**:
```
User Input → Form Validation → Loading State → API Request
```

---

### Step 2: API Request (Frontend → Backend)

**Protocol**: HTTPS POST request  
**Endpoint**: `/predict`

**Request Payload**:
```json
{
  "transaction_id": 1000,
  "amount": 450.75,
  "customer_id": 5234,
  "age": 35,
  "gender": "Female",
  "zip_code": "10001",
  "card_type": "Visa",
  "city": "New York",
  "state": "NY",
  "timestamp": "2024-01-15T14:30:00",
  "distance_from_home": 25.5,
  "merchant_category": "Online Retail",
  "time_taken_ms": 1200,
  "used_chip": true,
  "total_transactions_day": 3,
  "average_amount_day": 320.50,
  "is_foreign": false,
  "ip_country": "USA",
  "card_present": false,
  "risk_score": 42.0
}
```

**Network Details**:
- CORS headers ensure Vercel domain is allowed
- Request timeout: 30 seconds
- Retry logic: 3 attempts with exponential backoff

---

### Step 3: Request Reception (Backend)

**Component**: Hugging Face Spaces (FastAPI)

**Process**:
1. **Request Validation**: Pydantic models validate all fields
   ```python
   class TransactionInput(BaseModel):
       amount: float = Field(..., ge=0)
       age: int = Field(..., ge=18, le=120)
       # ... etc
   ```

2. **Error Handling**: Invalid inputs return 422 status
   ```json
   {
     "detail": [
       {
         "loc": ["body", "amount"],
         "msg": "ensure this value is greater than or equal to 0",
         "type": "value_error"
       }
     ]
   }
   ```

3. **Logging**: Request logged for monitoring
   ```python
   logger.info(f"Received prediction request: {transaction.transaction_id}")
   ```

---

### Step 4: Feature Preprocessing

**Component**: Preprocessing Pipeline

**Process**:
1. **Categorical Encoding**:
   ```python
   encoded_features = []
   for categorical_field in ['gender', 'card_type', 'city', ...]:
       encoder = encoders[categorical_field]
       encoded = encoder.transform([getattr(transaction, categorical_field)])[0]
       encoded_features.append(encoded)
   ```

2. **Temporal Feature Extraction**:
   ```python
   timestamp = datetime.fromisoformat(transaction.timestamp)
   temporal_features = [
       timestamp.hour,        # 0-23
       timestamp.weekday(),   # 0-6 (Monday-Sunday)
   ]
   ```

3. **Boolean Conversion**:
   ```python
   boolean_features = [
       int(transaction.used_chip),
       int(transaction.is_foreign),
       int(transaction.card_present)
   ]
   ```

4. **Feature Vector Assembly**:
   ```python
   features = (
       numerical_features +      # Amount, age, distance, etc.
       encoded_features +        # Encoded categorical values
       temporal_features +       # Hour, day of week
       boolean_features          # Binary flags
   )
   # Result: List of 23 numerical values
   ```

**Output**: `[450.75, 35, 25.5, 1200, ..., 1, 0, 0]` (23 features)

---

### Step 5: Parallel Model Inference

**Component**: Three ML Models (Decision Tree, Random Forest, XGBoost)

**Process**:
All three models receive the same feature vector **simultaneously**:

```python
# Efficient parallel execution
dt_prediction = dt_model.predict([features])[0]     # ~11.44ms
rf_prediction = rf_model.predict([features])[0]     # ~96.42ms
xgb_prediction = xgb_model.predict([features])[0]   # ~11.93ms

# Total time: max(11.44, 96.42, 11.93) ≈ 96ms (parallelizable)
```

**Model Decision-Making**:

**Decision Tree**:
```
if amount > 500:
  if distance_from_home > 100:
    if not used_chip:
      return 1  # FRAUD
    else:
      return 0  # LEGITIMATE
  else:
    return 0
else:
  return 0
```

**Random Forest**:
- Queries all 200 trees
- Each tree votes (fraud or legitimate)
- Majority vote determines prediction

**XGBoost**:
- Iterates through 100 boosted trees
- Each tree adds weighted prediction
- Final score passed through sigmoid
- Threshold (0.5) determines binary outcome

**Example Predictions**:
```python
{
  'decision_tree': 0,    # Legitimate
  'random_forest': 0,    # Legitimate
  'xgboost': 0           # Legitimate
}
```

---

### Step 6: Consensus Classification (50/60 Rule)

**Component**: Classification Logic

**Process**:
```python
def apply_50_60_rule(predictions):
    fraud_votes = sum(predictions.values())
    
    if fraud_votes == 0:
        return 'SUCCESS'     # 0 votes: All say legitimate
    elif fraud_votes == 1:
        return 'SUCCESS'     # 1 vote: 2/3 majority (67%) say legitimate
    elif fraud_votes == 2:
        return 'UNCERTAIN'   # 2 votes: Split decision (models disagree)
    else:  # fraud_votes == 3
        return 'FAIL'        # 3 votes: All say fraud
```

**Decision Table**:

| Scenario | DT | RF | XGB | Votes | Classification | Interpretation |
|----------|----|----|-----|-------|----------------|----------------|
| 1 | 0 | 0 | 0 | 0 | SUCCESS | Unanimous: Legitimate |
| 2 | 1 | 0 | 0 | 1 | SUCCESS | Outlier: Likely legitimate |
| 3 | 0 | 1 | 0 | 1 | SUCCESS | Outlier: Likely legitimate |
| 4 | 0 | 0 | 1 | 1 | SUCCESS | Outlier: Likely legitimate |
| 5 | 1 | 1 | 0 | 2 | UNCERTAIN | Split: Needs review |
| 6 | 1 | 0 | 1 | 2 | UNCERTAIN | Split: Needs review |
| 7 | 0 | 1 | 1 | 2 | UNCERTAIN | Split: Needs review |
| 8 | 1 | 1 | 1 | 3 | FAIL | Unanimous: Fraud |

**Confidence Calculation**:
```python
def calculate_confidence(fraud_votes):
    if fraud_votes in [0, 3]:
        return 1.0      # 100% - all models agree
    elif fraud_votes == 1:
        return 0.67     # 67% - strong majority
    else:  # fraud_votes == 2
        return 0.33     # 33% - split decision (low confidence)
```

---

### Step 7: Probability Score Calculation

**Component**: Ensemble Probability Aggregation

**Process**:
```python
# Get probability scores from each model
dt_proba = dt_model.predict_proba([features])[0]
rf_proba = rf_model.predict_proba([features])[0]
xgb_proba = xgb_model.predict_proba([features])[0]

# Extract fraud probability (class 1)
dt_fraud_prob = dt_proba[1]    # e.g., 0.12
rf_fraud_prob = rf_proba[1]    # e.g., 0.08
xgb_fraud_prob = xgb_proba[1]  # e.g., 0.05

# Ensemble average
fraud_probability = (dt_fraud_prob + rf_fraud_prob + xgb_fraud_prob) / 3
# Result: (0.12 + 0.08 + 0.05) / 3 = 0.083 (8.3% fraud probability)
```

**Interpretation**:
- **0-20%**: Very low fraud risk → Approve
- **20-40%**: Low fraud risk → Monitor
- **40-70%**: Moderate risk → Additional verification
- **70-90%**: High risk → Challenge (2FA, etc.)
- **90-100%**: Extremely high risk → Block

---

### Step 8: Response Formation

**Component**: Backend API

**Process**:
```python
# Calculate processing time
processing_time_ms = (time.time() - start_time) * 1000

# Build response
response = {
    "transaction_id": transaction.transaction_id,
    "classification": "SUCCESS",  # or FAIL/UNCERTAIN
    "confidence": 1.0,
    "model_predictions": {
        "decision_tree": 0,
        "random_forest": 0,
        "xgboost": 0
    },
    "fraud_probability": 0.083,
    "processing_time_ms": 96.42
}

return response
```

**Response Payload**:
```json
{
  "transaction_id": 1000,
  "classification": "SUCCESS",
  "confidence": 1.0,
  "model_predictions": {
    "decision_tree": 0,
    "random_forest": 0,
    "xgboost": 0
  },
  "fraud_probability": 0.083,
  "processing_time_ms": 96.42
}
```

---

### Step 9: Response Reception (Frontend)

**Component**: Vercel Frontend

**Process**:
1. **Parse Response**:
   ```javascript
   const result = await response.json();
   ```

2. **Update UI State**:
   ```javascript
   setPredictionResult(result);
   setLoading(false);
   ```

3. **Render Result Component**:
   - Display classification (SUCCESS/FAIL/UNCERTAIN) with appropriate color coding
   - Show confidence percentage
   - Display fraud probability
   - Breakdown of individual model predictions
   - Show processing time

---

### Step 10: User Feedback

**Component**: Frontend UI

**Visual Feedback**:

**SUCCESS (Green)**:
```
✅ Transaction Approved
All models agree this transaction is legitimate.

Confidence: 100%
Fraud Probability: 8.3%
Processed in 96.42ms
```

**FAIL (Red)**:
```
❌ Fraud Detected
All models identified this as fraudulent activity.

Confidence: 100%
Fraud Probability: 95.7%
Processed in 96.42ms

Recommended Action: Block transaction and notify cardholder
```

**UNCERTAIN (Yellow)**:
```
⚠️ Manual Review Required
Models disagree - human expertise needed.

Confidence: 33%
Fraud Probability: 52.3%
Processed in 96.42ms

Recommended Action: Route to fraud analyst for investigation
```

---

## Complete Timing Breakdown

### End-to-End Latency

| Stage | Time (ms) | Description |
|-------|-----------|-------------|
| **User Input** | ~1000 | Form filling (varies) |
| **Client Validation** | ~10 | JavaScript validation |
| **Network Request** | ~50-200 | Vercel → HF Spaces (depends on location) |
| **Backend Validation** | ~5 | Pydantic validation |
| **Feature Preprocessing** | ~10 | Encoding and extraction |
| **Model Inference** | ~96 | Parallel execution (slowest model wins) |
| **Consensus Logic** | ~1 | Simple vote counting |
| **Response Formation** | ~5 | JSON serialization |
| **Network Response** | ~50-200 | HF Spaces → Vercel |
| **Frontend Rendering** | ~50 | React component update |
| **TOTAL** | ~300-700ms | **Average: ~500ms** |

**Production SLA**: < 1000ms (1 second) end-to-end

---

## Error Handling Workflow

### Error Scenarios and Responses

**Scenario 1: Invalid Input**
```
User Input → Validation Error → Display Field-Specific Error Message
```
Example: "Amount must be positive"

**Scenario 2: Network Timeout**
```
Frontend → Request Timeout (30s) → Retry Logic (3 attempts) → 
  Success: Display Result
  Failure: "Service temporarily unavailable. Please try again."
```

**Scenario 3: Backend Server Error**
```
Backend → Exception → 500 Status Code → Frontend Error Handler →
  "An unexpected error occurred. Our team has been notified."
```

**Scenario 4: Model Loading Failure**
```
Server Startup → Model Load Error → Server Fails to Start →
  Health Check Failure → Alert Sent to Admin
```

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                         USER                                 │
└──────────────────────┬──────────────────────────────────────┘
                       │ Transaction Data
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  VERCEL FRONTEND                             │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Form      │→ │  Validation  │→ │   API Call   │       │
│  └─────────────┘  └──────────────┘  └──────┬───────┘       │
└─────────────────────────────────────────────┼───────────────┘
                                               │ HTTPS POST
                                               ▼
┌─────────────────────────────────────────────────────────────┐
│              HUGGING FACE BACKEND                            │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Receive   │→ │ Preprocess   │→ │   Parallel   │       │
│  │   Request   │  │   Features   │  │   Inference  │       │
│  └─────────────┘  └──────────────┘  └──────┬───────┘       │
│                                             │               │
│  ┌──────────────────────────────────────────┼──────┐       │
│  │  Decision Tree  │  Random Forest  │  XGBoost    │       │
│  │       ↓         │        ↓        │      ↓      │       │
│  │       0         │        0        │      0      │       │
│  └──────────────────────────────────────────┬──────┘       │
│                                             │               │
│  ┌─────────────┐  ┌──────────────┐  ┌──────▼───────┐       │
│  │   Return    │← │   Consensus  │← │  Probability │       │
│  │  Response   │  │   (50/60)    │  │  Calculation │       │
│  └─────┬───────┘  └──────────────┘  └──────────────┘       │
└────────┼────────────────────────────────────────────────────┘
         │ JSON Response
         ▼
┌─────────────────────────────────────────────────────────────┐
│                  VERCEL FRONTEND                             │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Receive   │→ │    Update    │→ │   Display    │       │
│  │   Response  │  │     State    │  │    Result    │       │
│  └─────────────┘  └──────────────┘  └──────────────┘       │
└──────────────────────┬──────────────────────────────────────┘
                       │ Visual Feedback
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                         USER                                 │
│           ✅ SUCCESS / ❌ FAIL / ⚠️ UNCERTAIN                │
└─────────────────────────────────────────────────────────────┘
```

---

## Scalability Considerations

### Horizontal Scaling

**Frontend (Vercel)**:
- Automatic scaling based on traffic
- CDN edge caching for static assets
- Serverless functions for API routes

**Backend (Hugging Face)**:
- Can upgrade to higher compute tiers
- Implement load balancer for multiple instances
- Queue-based processing for high volume

### Optimization Strategies

1. **Model Optimization**:
   - Convert to ONNX format (2-3× speedup)
   - Quantize models (float32 → float16)
   - Cache frequent predictions

2. **API Optimization**:
   - Batch processing endpoint (100 transactions at once)
   - WebSocket for real-time streaming
   - GraphQL for flexible queries

3. **Database Integration** (future):
   - Store predictions for audit trail
   - Enable historical analysis
   - Support retraining on new data

---

## Monitoring and Observability

### Key Metrics Tracked

**Frontend Metrics**:
- Page load time
- API response time (client perspective)
- Error rate
- User engagement

**Backend Metrics**:
- Request throughput (requests/second)
- Average inference time
- Model availability
- Error distribution

**Business Metrics**:
- Total predictions
- Classification distribution (SUCCESS/FAIL/UNCERTAIN)
- Fraud catch rate (if ground truth available)
- False positive rate

### Alerting

```python
# Example alert conditions
if p95_latency > 1000:  # ms
    alert("High latency detected")

if error_rate > 5:  # %
    alert("Elevated error rate")

if uncertain_rate > 10:  # %
    alert("High uncertainty - models disagreeing frequently")
```

---

## Conclusion: Seamless Integration

The system achieves:
- **Speed**: ~500ms end-to-end latency (well under 1s SLA)
- **Accuracy**: Leverages three models with consensus voting
- **Reliability**: Comprehensive error handling at every stage
- **Scalability**: Cloud-native architecture supports growth
- **User Experience**: Clear visual feedback with actionable results

**Next**: Explore [Future Enhancements →](future) to see planned improvements and roadmap.

---

**Navigation**: [← Frontend](frontend) | [Home](fraud_detection_wiki) | [Future →](future)