# Frontend Interface (Vercel)

**Navigation**: [← Backend](backend) | [Home](fraud_detection_wiki) | [Workflow →](workflow)

---

## Overview: User-Facing Web Application

The frontend is a modern web application deployed on **Vercel**, providing an intuitive interface for fraud detection. Built with React/Next.js, it communicates with the Hugging Face backend API to deliver real-time predictions with visual feedback.

**Live Application**: https://ai-credit-card-fraud-detection.vercel.app/

**Source Code**: https://github.com/NeerajCodz/creditCardFraudDetection

---

## Technology Stack

### Frontend Framework

**Next.js 14** (React-based framework)
- Server-side rendering (SSR) for SEO optimization
- Client-side routing for smooth navigation
- API routes for serverless functions
- Automatic code splitting for performance

**React 18**
- Component-based architecture
- Hooks for state management (useState, useEffect)
- Context API for global state

### UI/Styling

**Tailwind CSS**
- Utility-first CSS framework
- Responsive design out of the box
- Custom color schemes and components

**Additional Libraries**:
```json
{
  "dependencies": {
    "next": "14.0.0",
    "react": "18.2.0",
    "react-dom": "18.2.0",
    "axios": "1.5.0",
    "react-icons": "4.11.0",
    "framer-motion": "10.16.0",
    "recharts": "2.8.0",
    "date-fns": "2.30.0"
  }
}
```

---

## Application Architecture

### Project Structure

```
creditCardFraudDetection/
│
├── pages/
│   ├── index.js                 # Home page
│   ├── predict.js               # Prediction form
│   ├── results.js               # Results display
│   └── api/
│       └── proxy.js             # Backend API proxy
│
├── components/
│   ├── TransactionForm.jsx      # Input form component
│   ├── PredictionResult.jsx     # Result display component
│   ├── ModelInsights.jsx        # Model comparison viz
│   ├── LoadingSpinner.jsx       # Loading state
│   └── ErrorBoundary.jsx        # Error handling
│
├── lib/
│   ├── api.js                   # API client
│   ├── validators.js            # Input validation
│   └── formatters.js            # Data formatting utilities
│
├── styles/
│   ├── globals.css              # Global styles
│   └── components.module.css    # Component-specific styles
│
├── public/
│   ├── images/                  # Static assets
│   └── icons/                   # SVG icons
│
├── next.config.js               # Next.js configuration
├── tailwind.config.js           # Tailwind configuration
└── package.json                 # Dependencies
```

---

## Key Components

### Transaction Input Form

**components/TransactionForm.jsx**

```jsx
import { useState } from 'react';
import { submitTransaction } from '../lib/api';

export default function TransactionForm({ onPredictionComplete }) {
  const [formData, setFormData] = useState({
    transaction_id: '',
    amount: '',
    customer_id: '',
    age: '',
    gender: 'Male',
    zip_code: '',
    card_type: 'Visa',
    city: '',
    state: '',
    timestamp: new Date().toISOString(),
    distance_from_home: '',
    merchant_category: 'Grocery',
    time_taken_ms: '',
    used_chip: true,
    total_transactions_day: '',
    average_amount_day: '',
    is_foreign: false,
    ip_country: 'USA',
    card_present: true,
    risk_score: ''
  });

  const [loading, setLoading] = useState(false);
  const [errors, setErrors] = useState({});

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setErrors({});

    try {
      // Validate input
      const validationErrors = validateForm(formData);
      if (Object.keys(validationErrors).length > 0) {
        setErrors(validationErrors);
        setLoading(false);
        return;
      }

      // Submit to API
      const result = await submitTransaction(formData);
      onPredictionComplete(result);
    } catch (error) {
      setErrors({ api: error.message });
    } finally {
      setLoading(false);
    }
  };

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? checked : value
    }));
  };

  return (
    <form onSubmit={handleSubmit} className="max-w-4xl mx-auto p-6 space-y-6">
      {/* Transaction Details Section */}
      <section className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-2xl font-bold mb-4 text-gray-800">
          Transaction Details
        </h2>
        
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Transaction ID */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Transaction ID
            </label>
            <input
              type="number"
              name="transaction_id"
              value={formData.transaction_id}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
            {errors.transaction_id && (
              <p className="text-red-500 text-sm mt-1">{errors.transaction_id}</p>
            )}
          </div>

          {/* Amount */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Amount ($)
            </label>
            <input
              type="number"
              step="0.01"
              name="amount"
              value={formData.amount}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          {/* Customer ID */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Customer ID
            </label>
            <input
              type="number"
              name="customer_id"
              value={formData.customer_id}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          {/* Age */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Age
            </label>
            <input
              type="number"
              name="age"
              min="18"
              max="120"
              value={formData.age}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          {/* Gender */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Gender
            </label>
            <select
              name="gender"
              value={formData.gender}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
            >
              <option value="Male">Male</option>
              <option value="Female">Female</option>
              <option value="Other">Other</option>
            </select>
          </div>

          {/* Card Type */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Card Type
            </label>
            <select
              name="card_type"
              value={formData.card_type}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
            >
              <option value="Visa">Visa</option>
              <option value="Mastercard">Mastercard</option>
              <option value="Amex">American Express</option>
              <option value="Discover">Discover</option>
            </select>
          </div>
        </div>
      </section>

      {/* Location Section */}
      <section className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-2xl font-bold mb-4 text-gray-800">
          Location Information
        </h2>
        
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              City
            </label>
            <input
              type="text"
              name="city"
              value={formData.city}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              State
            </label>
            <input
              type="text"
              name="state"
              pattern="[A-Z]{2}"
              value={formData.state}
              onChange={handleChange}
              placeholder="NY"
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              ZIP Code
            </label>
            <input
              type="text"
              name="zip_code"
              pattern="[0-9]{5}"
              value={formData.zip_code}
              onChange={handleChange}
              placeholder="10001"
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>
        </div>
      </section>

      {/* Risk Indicators Section */}
      <section className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-2xl font-bold mb-4 text-gray-800">
          Risk Indicators
        </h2>
        
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Distance from Home (km)
            </label>
            <input
              type="number"
              step="0.1"
              name="distance_from_home"
              value={formData.distance_from_home}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Risk Score (0-100)
            </label>
            <input
              type="number"
              name="risk_score"
              min="0"
              max="100"
              value={formData.risk_score}
              onChange={handleChange}
              className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500"
              required
            />
          </div>

          {/* Boolean toggles */}
          <div className="flex items-center space-x-2">
            <input
              type="checkbox"
              name="used_chip"
              checked={formData.used_chip}
              onChange={handleChange}
              className="w-5 h-5 text-blue-600"
            />
            <label className="text-sm font-medium text-gray-700">
              Chip Used
            </label>
          </div>

          <div className="flex items-center space-x-2">
            <input
              type="checkbox"
              name="is_foreign"
              checked={formData.is_foreign}
              onChange={handleChange}
              className="w-5 h-5 text-blue-600"
            />
            <label className="text-sm font-medium text-gray-700">
              Foreign Transaction
            </label>
          </div>

          <div className="flex items-center space-x-2">
            <input
              type="checkbox"
              name="card_present"
              checked={formData.card_present}
              onChange={handleChange}
              className="w-5 h-5 text-blue-600"
            />
            <label className="text-sm font-medium text-gray-700">
              Card Present
            </label>
          </div>
        </div>
      </section>

      {/* Submit Button */}
      <div className="flex justify-center">
        <button
          type="submit"
          disabled={loading}
          className={`
            px-8 py-3 rounded-lg text-white font-semibold text-lg
            transition-all duration-300 transform hover:scale-105
            ${loading 
              ? 'bg-gray-400 cursor-not-allowed' 
              : 'bg-blue-600 hover:bg-blue-700 shadow-lg'
            }
          `}
        >
          {loading ? (
            <span className="flex items-center">
              <svg className="animate-spin h-5 w-5 mr-3" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"/>
              </svg>
              Analyzing...
            </span>
          ) : (
            'Check for Fraud'
          )}
        </button>
      </div>

      {/* API Errors */}
      {errors.api && (
        <div className="bg-red-50 border-l-4 border-red-500 p-4 rounded">
          <p className="text-red-700 font-medium">{errors.api}</p>
        </div>
      )}
    </form>
  );
}
```

---

### Prediction Result Display

**components/PredictionResult.jsx**

```jsx
import { motion } from 'framer-motion';
import { CheckCircle, XCircle, AlertCircle } from 'react-icons/fi';

export default function PredictionResult({ result }) {
  const getStatusConfig = (classification) => {
    switch (classification) {
      case 'SUCCESS':
        return {
          icon: CheckCircle,
          color: 'green',
          bgColor: 'bg-green-50',
          borderColor: 'border-green-500',
          textColor: 'text-green-700',
          title: 'Transaction Approved',
          description: 'All models agree this transaction is legitimate.'
        };
      case 'FAIL':
        return {
          icon: XCircle,
          color: 'red',
          bgColor: 'bg-red-50',
          borderColor: 'border-red-500',
          textColor: 'text-red-700',
          title: 'Fraud Detected',
          description: 'All models identified this as fraudulent activity.'
        };
      case 'UNCERTAIN':
        return {
          icon: AlertCircle,
          color: 'yellow',
          bgColor: 'bg-yellow-50',
          borderColor: 'border-yellow-500',
          textColor: 'text-yellow-700',
          title: 'Manual Review Required',
          description: 'Models disagree - human expertise needed.'
        };
      default:
        return {};
    }
  };

  const config = getStatusConfig(result.classification);
  const Icon = config.icon;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className="max-w-4xl mx-auto p-6"
    >
      {/* Main Result Card */}
      <div className={`${config.bgColor} border-l-4 ${config.borderColor} rounded-lg p-8 shadow-xl`}>
        <div className="flex items-center space-x-4">
          <Icon className={`w-16 h-16 ${config.textColor}`} />
          <div>
            <h2 className={`text-3xl font-bold ${config.textColor}`}>
              {config.title}
            </h2>
            <p className={`${config.textColor} mt-2`}>
              {config.description}
            </p>
          </div>
        </div>

        {/* Confidence and Probability */}
        <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-white rounded-lg p-4 shadow">
            <p className="text-gray-600 text-sm">Confidence Level</p>
            <p className="text-3xl font-bold text-gray-800">
              {(result.confidence * 100).toFixed(1)}%
            </p>
          </div>

          <div className="bg-white rounded-lg p-4 shadow">
            <p className="text-gray-600 text-sm">Fraud Probability</p>
            <p className="text-3xl font-bold text-gray-800">
              {(result.fraud_probability * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      </div>

      {/* Model Breakdown */}
      <div className="mt-8 bg-white rounded-lg shadow-lg p-6">
        <h3 className="text-2xl font-bold text-gray-800 mb-4">
          Model Predictions
        </h3>

        <div className="space-y-4">
          {Object.entries(result.model_predictions).map(([model, prediction]) => (
            <div key={model} className="flex items-center justify-between p-4 bg-gray-50 rounded-lg">
              <span className="font-medium text-gray-700 capitalize">
                {model.replace('_', ' ')}
              </span>
              <span className={`
                px-4 py-2 rounded-full font-semibold
                ${prediction === 1 
                  ? 'bg-red-100 text-red-700' 
                  : 'bg-green-100 text-green-700'
                }
              `}>
                {prediction === 1 ? 'Fraud' : 'Legitimate'}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Processing Time */}
      <div className="mt-4 text-center text-gray-600 text-sm">
        Processed in {result.processing_time_ms.toFixed(2)}ms
      </div>
    </motion.div>
  );
}
```

---

## API Integration

### API Client Library

**lib/api.js**

```javascript
import axios from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 
  'https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,  // 30 seconds
  headers: {
    'Content-Type': 'application/json',
  }
});

// Request interceptor (add auth, logging, etc.)
apiClient.interceptors.request.use(
  (config) => {
    console.log(`API Request: ${config.method.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Response interceptor (error handling)
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response) {
      // Server responded with error
      console.error('API Error:', error.response.status, error.response.data);
      throw new Error(error.response.data.detail || 'API request failed');
    } else if (error.request) {
      // Request made but no response
      console.error('Network Error:', error.message);
      throw new Error('Network error - please check your connection');
    } else {
      console.error('Error:', error.message);
      throw new Error('Unexpected error occurred');
    }
  }
);

/**
 * Submit transaction for fraud prediction
 */
export async function submitTransaction(transactionData) {
  try {
    const response = await apiClient.post('/predict', transactionData);
    return response.data;
  } catch (error) {
    throw error;
  }
}

/**
 * Get model information
 */
export async function getModelInfo() {
  try {
    const response = await apiClient.get('/models/info');
    return response.data;
  } catch (error) {
    throw error;
  }
}

/**
 * Health check
 */
export async function healthCheck() {
  try {
    const response = await apiClient.get('/');
    return response.data;
  } catch (error) {
    throw error;
  }
}
```

---

## Deployment Configuration

### Vercel Configuration

**vercel.json**

```json
{
  "version": 2,
  "builds": [
    {
      "src": "package.json",
      "use": "@vercel/next"
    }
  ],
  "routes": [
    {
      "src": "/api/(.*)",
      "dest": "/api/$1"
    },
    {
      "src": "/(.*)",
      "dest": "/$1"
    }
  ],
  "env": {
    "NEXT_PUBLIC_API_URL": "https://huggingface.co/spaces/NeerajCodz/creditCardFraudDetection"
  }
}
```

### Environment Variables

**.env.local** (for local development):
```bash
NEXT_PUBLIC_API_URL=http://localhost:7860
NEXT_PUBLIC_APP_NAME=Credit Card Fraud Detection
NEXT_PUBLIC_ANALYTICS_ID=your_analytics_id
```

**Vercel Dashboard** (for production):
- `NEXT_PUBLIC_API_URL`: Set to Hugging Face Space URL
- `NEXT_PUBLIC_APP_NAME`: Application name
- Other environment-specific configs

---

## User Experience Features

### Real-Time Validation

```javascript
// lib/validators.js

export function validateTransactionForm(data) {
  const errors = {};

  // Amount validation
  if (!data.amount || data.amount <= 0) {
    errors.amount = 'Amount must be positive';
  }
  if (data.amount > 100000) {
    errors.amount = 'Amount exceeds maximum limit ($100,000)';
  }

  // Age validation
  if (!data.age || data.age < 18) {
    errors.age = 'Customer must be at least 18 years old';
  }
  if (data.age > 120) {
    errors.age = 'Invalid age';
  }

  // ZIP code validation
  if (!/^\d{5}$/.test(data.zip_code)) {
    errors.zip_code = 'ZIP code must be 5 digits';
  }

  // State code validation
  if (!/^[A-Z]{2}$/.test(data.state)) {
    errors.state = 'State must be 2-letter code (e.g., NY)';
  }

  return errors;
}
```

### Loading States

Framer Motion animations provide smooth transitions:
```jsx
<motion.div
  initial={{ opacity: 0 }}
  animate={{ opacity: 1 }}
  exit={{ opacity: 0 }}
>
  {/* Content */}
</motion.div>
```

### Error Boundaries

```jsx
// components/ErrorBoundary.jsx

import React from 'react';

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error('Error caught by boundary:', error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-gray-100">
          <div className="bg-white p-8 rounded-lg shadow-lg max-w-md">
            <h2 className="text-2xl font-bold text-red-600 mb-4">
              Something went wrong
            </h2>
            <p className="text-gray-700 mb-4">
              {this.state.error?.message || 'An unexpected error occurred'}
            </p>
            <button
              onClick={() => window.location.reload()}
              className="bg-blue-600 text-white px-6 py-2 rounded-lg hover:bg-blue-700"
            >
              Reload Page
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
```

---

## Performance Optimization

### Code Splitting

Next.js automatically splits code per page:
```jsx
// Dynamic import for heavy components
import dynamic from 'next/dynamic';

const HeavyChart = dynamic(() => import('../components/HeavyChart'), {
  loading: () => <LoadingSpinner />,
  ssr: false  // Disable server-side rendering if not needed
});
```

### Image Optimization

```jsx
import Image from 'next/image';

<Image
  src="/logo.png"
  alt="Logo"
  width={200}
  height={100}
  priority  // Load immediately for above-the-fold images
/>
```

### Caching Strategy

```javascript
// API response caching
const cache = new Map();

export async function cachedApiCall(endpoint, ttl = 60000) {
  const cacheKey = endpoint;
  const cached = cache.get(cacheKey);

  if (cached && Date.now() - cached.timestamp < ttl) {
    return cached.data;
  }

  const data = await apiClient.get(endpoint);
  cache.set(cacheKey, { data, timestamp: Date.now() });

  return data;
}
```

---

**Next**: See the complete [System Workflow & Integration →](workflow) to understand how frontend and backend work together.

---

**Navigation**: [← Backend](backend) | [Home](fraud_detection_wiki) | [Workflow →](workflow)