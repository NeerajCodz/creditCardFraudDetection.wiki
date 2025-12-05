# Credit Card Fraud Detection System - Wiki Home

## Overview

Welcome to the comprehensive documentation for the **Credit Card Fraud Detection System** - an advanced machine learning solution designed to identify fraudulent credit card transactions in real-time with exceptional accuracy and minimal latency.

This wiki provides complete technical documentation, performance analysis, implementation details, and deployment strategies for our three-model ensemble approach to fraud detection.

---

## Project Links

- **Live Application**: [ai-credit-card-fraud-detection.vercel.app](https://ai-credit-card-fraud-detection.vercel.app/)
- **AI API Server**: [HuggingFace Space](https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection)
- **Source Code**: [GitHub Repository](https://github.com/NeerajCodz/creditCardFraudDetection)
- **Contributor**: [@NeerajCodz](https://github.com/NeerajCodz) (GitHub & HuggingFace)

---

## System Highlights

### 🎯 Performance Metrics
- **XGBoost Model**: Perfect 100% accuracy on training data
- **Decision Tree**: 99.93% accuracy with fastest inference (11.44ms per request)
- **Random Forest**: 99.43% accuracy with perfect precision (1.0)

### ⚡ Speed & Efficiency
- **Fastest Response**: 11.44ms per transaction (Decision Tree)
- **Batch Processing**: 163 transactions analyzed in 36 seconds (XGBoost)
- **Minimal Overhead**: RAM usage under 2.5GB across all models

### 🛡️ Production-Ready Features
- **Three-tier classification**: SUCCESS, FAIL, and UNCERTAIN predictions
- **50/60 Rule**: Intelligent threshold-based decision making
- **Real-time API**: FastAPI backend on HuggingFace Spaces
- **Modern Frontend**: React-based UI deployed on Vercel

---

## Wiki Navigation

### 1. [Introduction & Project Context](wiki-1-introduction)
Overview of fraud detection challenges, project motivation, and system architecture

### 2. [Problem Statement & Solution Design](wiki-2-problem-solution)
Deep dive into the fraud detection problem, dataset characteristics, and solution approach

### 3. [Machine Learning Algorithms](wiki-3-algorithms)
Detailed explanation of Decision Trees, Random Forests, and XGBoost implementations

### 4. [Training Process & Statistics](wiki-4-training-stats)
Complete training methodology, hyperparameters, and resource utilization analysis

### 5. [Model Performance & Metrics](wiki-5-performance-metrics)
Comprehensive evaluation of accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC

### 6. [Inference System & 50/60 Rule](wiki-6-inference-system)
Understanding SUCCESS, FAIL, and UNCERTAIN classifications with threshold logic

### 7. [Backend Implementation (HuggingFace)](wiki-7-backend-implementation)
Python FastAPI server architecture, model loading, and API endpoints

### 8. [Frontend Application (Vercel)](wiki-8-frontend-implementation)
React-based user interface, API integration, and deployment strategy

### 9. [System Integration & Workflow](wiki-9-system-workflow)
End-to-end transaction processing flow and overall system architecture

### 10. [Future Enhancements & Roadmap](wiki-10-future-roadmap)
Planned improvements, scalability considerations, and research directions

---

## Quick Start Guide

### For Developers
```bash
# Clone the repository
git clone https://github.com/NeerajCodz/creditCardFraudDetection

# Install dependencies
pip install -r requirements.txt

# Run local inference
python inference.py
```

### For Users
Visit the [live application](https://ai-credit-card-fraud-detection.vercel.app/) and input transaction details to receive instant fraud predictions.

---

## Dataset Overview

The system processes transactions with **23 features** across four categories:

**Base Columns (4)**
- Transaction_ID, Amount, Is_Fraud, Timestamp

**Customer Details (5)**
- Customer_ID, Age, Gender, Zip_Code, Card_Type

**Location/Time (5)**
- City, State, Hour_of_Day, Day_of_Week, Distance_From_Home

**Transaction Details (5)**
- Merchant_Category, Time_Taken_ms, Used_Chip, Total_Transactions_Day, Average_Amount_Day

**Risk Indicators (4)**
- Is_Foreign, IP_Country, Card_Present, Risk_Score

---

## Model Comparison Summary

| Model | Accuracy | Inference Speed | Model Size | Best For |
|-------|----------|----------------|------------|----------|
| **Decision Tree** | 99.93% | 11.44ms | 0.15 MB | Real-time speed |
| **Random Forest** | 99.43% | 96.42ms | 41.45 MB | High precision |
| **XGBoost** | 100.00% | 11.93ms | 5.48 MB | Overall performance |

---

## Contributing

We welcome contributions! Please visit our [GitHub repository](https://github.com/NeerajCodz/creditCardFraudDetection) to:
- Report bugs or issues
- Suggest new features
- Submit pull requests
- Improve documentation

---

## License & Citation

If you use this system in your research or production, please cite:

```
Credit Card Fraud Detection System
Author: NeerajCodz
Year: 2024
Repository: github.com/NeerajCodz/creditCardFraudDetection
```

---

**Next**: Begin with [Introduction & Project Context →](wiki-1-introduction)