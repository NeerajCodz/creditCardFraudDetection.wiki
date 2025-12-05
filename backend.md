# Backend Architecture (Hugging Face)

**Navigation**: [← Inference](inference) | [Home](home) | [Frontend →](frontend)

---

## Overview: Python-Powered ML API

The backend is deployed on **Hugging Face Spaces** as a Python web server, providing RESTful API endpoints for fraud detection. This page details the implementation architecture, technology stack, API design, and deployment configuration.

**Live API**: https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection

---

## Technology Stack

### Core Technologies

**Web Framework**: FastAPI or Gradio
- FastAPI: Modern, high-performance API framework with automatic documentation
- Gradio: Rapid UI creation for ML models (if using interactive interface)

**ML Libraries**:
```python
scikit-learn==1.3.0      # Decision Tree, Random Forest
xgboost==2.0.0           # XGBoost
pandas==2.1.0            # Data manipulation
numpy==1.24.0            # Numerical operations
joblib==1.3.0            # Model serialization
```

**Server Infrastructure**:
```python
uvicorn==0.23.0          # ASGI server (for FastAPI)
pydantic==2.3.0          # Data validation
python-multipart==0.0.6  # File upload support
```

---

## Project Structure

```
creditCardFraudDetection/
│
├── app.py                    # Main application entry point
├── models/
│   ├── decision_tree.joblib  # Trained Decision Tree
│   ├── random_forest.joblib  # Trained Random Forest
│   └── xgboost.joblib        # Trained XGBoost
│
├── utils/
│   ├── preprocessing.py      # Feature engineering functions
│   ├── inference.py          # Prediction logic
│   └── validation.py         # Input validation
│
├── encoders/
│   ├── gender_encoder.joblib # Pre-fitted label encoders
│   ├── card_type_encoder.joblib
│   ├── city_encoder.joblib
│   └── merchant_encoder.joblib
│
├── config/
│   ├── training_stats.json   # Feature statistics from training
│   └── model_config.json     # Model hyperparameters
│
├── stats/
│   └── graphs/               # Performance visualization images
│
├── requirements.txt          # Python dependencies
└── README.md                 # Documentation
```

---

## Core Application Implementation

### app.py - Main Server

```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import joblib
import numpy as np
from datetime import datetime

# Initialize FastAPI application
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection using ensemble ML models",
    version="1.0.0"
)

# CORS configuration for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ai-credit-card-fraud-detection.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained models at startup (once)
@app.on_event("startup")
async def load_models():
    global dt_model, rf_model, xgb_model, encoders
    
    try:
        dt_model = joblib.load('models/decision_tree.joblib')
        rf_model = joblib.load('models/random_forest.joblib')
        xgb_model = joblib.load('models/xgboost.joblib')
        
        # Load feature encoders
        encoders = {
            'gender': joblib.load('encoders/gender_encoder.joblib'),
            'card_type': joblib.load('encoders/card_type_encoder.joblib'),
            'city': joblib.load('encoders/city_encoder.joblib'),
            'state': joblib.load('encoders/state_encoder.joblib'),
            'merchant': joblib.load('encoders/merchant_encoder.joblib'),
            'ip_country': joblib.load('encoders/ip_country_encoder.joblib')
        }
        
        print("✅ Models and encoders loaded successfully")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        raise

# Request schema definition
class TransactionInput(BaseModel):
    transaction_id: int = Field(..., description="Unique transaction identifier")
    amount: float = Field(..., ge=0, description="Transaction amount in USD")
    customer_id: int = Field(..., description="Customer identifier")
    age: int = Field(..., ge=18, le=120, description="Customer age")
    gender: str = Field(..., description="Customer gender (Male/Female/Other)")
    zip_code: str = Field(..., pattern=r"^\d{5}$", description="5-digit ZIP code")
    card_type: str = Field(..., description="Card type (Visa/Mastercard/Amex/Discover)")
    city: str = Field(..., description="Transaction city")
    state: str = Field(..., pattern=r"^[A-Z]{2}$", description="2-letter state code")
    timestamp: str = Field(..., description="ISO format timestamp")
    distance_from_home: float = Field(..., ge=0, description="Distance in km")
    merchant_category: str = Field(..., description="Merchant category")
    time_taken_ms: int = Field(..., ge=0, description="Transaction processing time")
    used_chip: bool = Field(..., description="Was chip used?")
    total_transactions_day: int = Field(..., ge=0, description="Total transactions today")
    average_amount_day: float = Field(..., ge=0, description="Average transaction amount today")
    is_foreign: bool = Field(..., description="Is foreign transaction?")
    ip_country: str = Field(..., description="IP address country")
    card_present: bool = Field(..., description="Was card physically present?")
    risk_score: float = Field(..., ge=0, le=100, description="Pre-computed risk score")

# Response schema
class PredictionResponse(BaseModel):
    transaction_id: int
    classification: str  # SUCCESS, FAIL, or UNCERTAIN
    confidence: float
    model_predictions: Dict[str, int]
    fraud_probability: float
    processing_time_ms: float

# Health check endpoint
@app.get("/")
async def root():
    return {
        "service": "Credit Card Fraud Detection API",
        "status": "operational",
        "version": "1.0.0",
        "models": ["Decision Tree", "Random Forest", "XGBoost"],
        "docs": "/docs"
    }

# Main prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_fraud(transaction: TransactionInput):
    """
    Predicts fraud probability for a given transaction.
    
    Returns classification (SUCCESS/FAIL/UNCERTAIN) based on ensemble voting.
    """
    import time
    start_time = time.time()
    
    try:
        # 1. Extract and preprocess features
        features = preprocess_transaction(transaction)
        
        # 2. Get predictions from all models
        dt_pred = int(dt_model.predict([features])[0])
        rf_pred = int(rf_model.predict([features])[0])
        xgb_pred = int(xgb_model.predict([features])[0])
        
        model_predictions = {
            'decision_tree': dt_pred,
            'random_forest': rf_pred,
            'xgboost': xgb_pred
        }
        
        # 3. Apply 50/60 consensus rule
        fraud_votes = sum(model_predictions.values())
        classification = classify_consensus(fraud_votes)
        
        # 4. Calculate fraud probability (ensemble average)
        dt_proba = dt_model.predict_proba([features])[0][1]
        rf_proba = rf_model.predict_proba([features])[0][1]
        xgb_proba = xgb_model.predict_proba([features])[0][1]
        fraud_probability = float(np.mean([dt_proba, rf_proba, xgb_proba]))
        
        # 5. Calculate confidence based on agreement
        confidence = calculate_confidence(fraud_votes)
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return PredictionResponse(
            transaction_id=transaction.transaction_id,
            classification=classification,
            confidence=confidence,
            model_predictions=model_predictions,
            fraud_probability=fraud_probability,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(transactions: List[TransactionInput]):
    """
    Processes multiple transactions in a single request.
    More efficient than sequential individual requests.
    """
    results = []
    
    for transaction in transactions:
        result = await predict_fraud(transaction)
        results.append(result)
    
    return {
        "total_transactions": len(transactions),
        "results": results
    }

# Model information endpoint
@app.get("/models/info")
async def get_model_info():
    """
    Returns metadata about deployed models.
    """
    return {
        "decision_tree": {
            "type": "Single Decision Tree",
            "training_time_s": 82.9,
            "model_size_mb": 0.15,
            "accuracy": 0.9993,
            "inference_time_ms": 11.44
        },
        "random_forest": {
            "type": "Ensemble (200 trees)",
            "training_time_s": 992.0,
            "model_size_mb": 41.45,
            "accuracy": 0.9943,
            "inference_time_ms": 96.42
        },
        "xgboost": {
            "type": "Gradient Boosting (100 rounds)",
            "training_time_s": 284.8,
            "model_size_mb": 5.48,
            "accuracy": 1.0,
            "inference_time_ms": 11.93
        }
    }

# Helper functions
def preprocess_transaction(transaction: TransactionInput) -> List[float]:
    """
    Converts transaction input to model-ready feature vector.
    """
    from utils.preprocessing import extract_temporal_features, encode_categorical
    
    features = []
    
    # Numerical features (direct)
    features.extend([
        transaction.amount,
        transaction.age,
        transaction.distance_from_home,
        transaction.time_taken_ms,
        transaction.total_transactions_day,
        transaction.average_amount_day,
        transaction.risk_score
    ])
    
    # Categorical features (encoded)
    features.extend([
        encode_categorical(transaction.gender, encoders['gender']),
        encode_categorical(transaction.card_type, encoders['card_type']),
        encode_categorical(transaction.city, encoders['city']),
        encode_categorical(transaction.state, encoders['state']),
        encode_categorical(transaction.merchant_category, encoders['merchant']),
        encode_categorical(transaction.ip_country, encoders['ip_country'])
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

def classify_consensus(fraud_votes: int) -> str:
    """
    Applies 50/60 rule to determine classification.
    """
    if fraud_votes == 0:
        return "SUCCESS"
    elif fraud_votes == 1:
        return "SUCCESS"
    elif fraud_votes == 2:
        return "UNCERTAIN"
    else:  # fraud_votes == 3
        return "FAIL"

def calculate_confidence(fraud_votes: int) -> float:
    """
    Confidence score based on model agreement.
    """
    if fraud_votes == 0 or fraud_votes == 3:
        return 1.0  # All models agree: 100% confidence
    elif fraud_votes == 1:
        return 0.67  # 2/3 majority: ~67% confidence
    else:  # fraud_votes == 2
        return 0.33  # Split decision: low confidence
```

---

## Preprocessing Utilities

### utils/preprocessing.py

```python
from typing import List, Dict, Any
import numpy as np
from datetime import datetime

def extract_temporal_features(timestamp: str) -> Dict[str, int]:
    """
    Extracts hour, day of week, and other temporal features.
    """
    dt = datetime.fromisoformat(timestamp)
    
    return {
        'hour': dt.hour,
        'day_of_week': dt.weekday(),
        'day_of_month': dt.day,
        'month': dt.month,
        'is_weekend': int(dt.weekday() >= 5)
    }

def encode_categorical(value: str, encoder) -> int:
    """
    Encodes categorical value using fitted encoder.
    Handles unknown categories gracefully.
    """
    try:
        return int(encoder.transform([value])[0])
    except ValueError:
        # Unknown category - use default encoding
        default_category = encoder.classes_[0]
        return int(encoder.transform([default_category])[0])

def normalize_numerical(value: float, mean: float, std: float) -> float:
    """
    Z-score normalization for numerical features.
    """
    if std == 0:
        return 0.0
    return (value - mean) / std

def handle_missing_values(data: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fills missing values with learned defaults from training data.
    """
    for key, default_value in defaults.items():
        if key not in data or data[key] is None:
            data[key] = default_value
    
    return data

def validate_feature_range(features: List[float], min_vals: List[float], max_vals: List[float]) -> bool:
    """
    Checks if features are within expected ranges (drift detection).
    """
    for feat, min_val, max_val in zip(features, min_vals, max_vals):
        if feat < min_val * 0.8 or feat > max_val * 1.2:  # 20% tolerance
            return False
    return True
```

---

## Deployment Configuration

### requirements.txt

```txt
fastapi==0.103.0
uvicorn[standard]==0.23.2
pydantic==2.4.0
scikit-learn==1.3.0
xgboost==2.0.0
pandas==2.1.0
numpy==1.24.3
joblib==1.3.2
python-multipart==0.0.6
python-dotenv==1.0.0
```

### Hugging Face Spaces Configuration

**Space Settings** (in Hugging Face dashboard):
```yaml
title: Credit Card Fraud Detection
sdk: docker  # or gradio/streamlit
app_file: app.py
python_version: 3.10
hardware: cpu-basic  # Free tier (2 vCPU, 16GB RAM)
```

**Dockerfile** (if using Docker SDK):
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and models
COPY . .

# Expose port
EXPOSE 7860

# Run server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
```

---

## API Documentation

### Interactive Documentation

FastAPI automatically generates interactive API documentation:
- **Swagger UI**: `/docs` - Try out endpoints directly
- **ReDoc**: `/redoc` - Alternative documentation format

### Example API Calls

**Single Prediction**:
```bash
curl -X POST "https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Response**:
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
  "fraud_probability": 0.03,
  "processing_time_ms": 12.45
}
```

---

## Error Handling

### Comprehensive Error Responses

```python
from fastapi import HTTPException, status

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Invalid input", "detail": str(exc)}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "detail": str(exc)}
    )
```

### Input Validation

Pydantic automatically validates:
- Type checking (int, float, str, bool)
- Range constraints (ge, le, pattern)
- Required vs. optional fields
- Custom validators

Example custom validator:
```python
from pydantic import validator

class TransactionInput(BaseModel):
    amount: float
    
    @validator('amount')
    def amount_must_be_positive(cls, v):
        if v < 0:
            raise ValueError('Amount must be non-negative')
        if v > 100000:
            raise ValueError('Amount exceeds maximum limit')
        return v
```

---

## Performance Optimization

### Caching Strategy

```python
from functools import lru_cache
import hashlib

def generate_cache_key(transaction: TransactionInput) -> str:
    """
    Creates deterministic hash of transaction for caching.
    """
    transaction_str = str(transaction.dict())
    return hashlib.md5(transaction_str.encode()).hexdigest()

# In-memory cache (Redis in production)
prediction_cache = {}

@app.post("/predict")
async def predict_fraud_cached(transaction: TransactionInput):
    cache_key = generate_cache_key(transaction)
    
    if cache_key in prediction_cache:
        return prediction_cache[cache_key]
    
    # Compute prediction
    result = await predict_fraud(transaction)
    
    # Cache for 1 hour (implement expiration in production)
    prediction_cache[cache_key] = result
    
    return result
```

### Async Processing

```python
import asyncio

@app.post("/predict/async")
async def predict_fraud_async(transaction: TransactionInput):
    """
    Asynchronous prediction for high concurrency.
    """
    loop = asyncio.get_event_loop()
    
    # Run inference in thread pool to avoid blocking
    result = await loop.run_in_executor(
        None,  # Use default executor
        predict_fraud_sync,
        transaction
    )
    
    return result
```

---

## Monitoring and Logging

### Structured Logging

```python
import logging
import json
from datetime import datetime

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.middleware("http")
async def log_requests(request, call_next):
    """
    Logs all incoming requests and responses.
    """
    start_time = datetime.now()
    
    # Log request
    logger.info(json.dumps({
        "type": "request",
        "method": request.method,
        "path": request.url.path,
        "client": request.client.host
    }))
    
    # Process request
    response = await call_next(request)
    
    # Log response
    duration = (datetime.now() - start_time).total_seconds()
    logger.info(json.dumps({
        "type": "response",
        "status_code": response.status_code,
        "duration_s": duration
    }))
    
    return response
```

### Metrics Collection

```python
from prometheus_client import Counter, Histogram, generate_latest

# Define metrics
prediction_counter = Counter('predictions_total', 'Total predictions', ['classification'])
prediction_latency = Histogram('prediction_latency_seconds', 'Prediction latency')

@app.post("/predict")
@prediction_latency.time()
async def predict_fraud_monitored(transaction: TransactionInput):
    result = await predict_fraud(transaction)
    
    # Increment counter
    prediction_counter.labels(classification=result.classification).inc()
    
    return result

# Expose metrics endpoint
@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

---

## Security Considerations

### API Key Authentication

```python
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY = "your_secret_api_key"  # In production: use environment variables
api_key_header = APIKeyHeader(name="X-API-Key")

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key

@app.post("/predict")
async def predict_fraud_secure(
    transaction: TransactionInput,
    api_key: str = Depends(verify_api_key)
):
    return await predict_fraud(transaction)
```

### Rate Limiting

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/predict")
@limiter.limit("100/minute")  # Max 100 requests per minute per IP
async def predict_fraud_limited(transaction: TransactionInput):
    return await predict_fraud(transaction)
```

---

**Next**: Explore the [Frontend Interface (Vercel) →](frontend) to see how users interact with this API.

---

**Navigation**: [← Inference](inference) | [Home](home) | [Frontend →](frontend)