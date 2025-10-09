# STEP 3: FastAPI Backend for Sentiment Analysis - FIXED PATHS
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from typing import List, Dict
import uvicorn
import os

print("🚀 STEP 3: Starting FastAPI Medical Sentiment Analysis Server")
print("=" * 60)

# Fix file paths - adjust based on your actual structure
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
model_path = os.path.join(project_root, 'models', 'medical_sentiment_model.joblib')

print(f"📁 Current directory: {current_dir}")
print(f"📁 Project root: {project_root}")
print(f"📁 Model path: {model_path}")

app = FastAPI(
    title="HealthAI Sentiment Analysis API",
    description="AI-powered sentiment analysis for patient feedback",
    version="1.0.0"
)

# Request model
class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]
    aspects: List[str]

# Load the trained model
print("📦 Loading trained model...")
try:
    # Try multiple possible paths
    possible_paths = [
        model_path,
        '../models/medical_sentiment_model.joblib',
        '../../models/medical_sentiment_model.joblib',
        'medical_sentiment_model.joblib'
    ]
    
    model = None
    for path in possible_paths:
        if os.path.exists(path):
            model = joblib.load(path)
            print(f"✅ Model loaded successfully from: {path}")
            break
    
    if model is None:
        # List available files to help debug
        print("🔍 Searching for model files...")
        for root, dirs, files in os.walk('..'):
            for file in files:
                if '.joblib' in file or '.pkl' in file:
                    print(f"   Found: {os.path.join(root, file)}")
        raise FileNotFoundError("Model file not found in any expected location")
        
    print(f"🎯 Model classes: {model.classes_}")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("💡 Please make sure you completed STEP 2 successfully")
    exit()

# Medical aspect detection keywords
MEDICAL_ASPECTS = {
    'staff': ['doctor', 'nurse', 'staff', 'surgeon', 'physician', 'receptionist'],
    'waiting_time': ['wait', 'time', 'appointment', 'schedule', 'delay', 'hours'],
    'facilities': ['room', 'clean', 'bed', 'hospital', 'facility', 'equipment', 'building'],
    'treatment': ['treatment', 'medicine', 'medication', 'therapy', 'surgery', 'diagnosis'],
    'billing': ['bill', 'cost', 'price', 'insurance', 'payment', 'charge', 'expensive'],
    'care_quality': ['care', 'service', 'attention', 'support', 'help', 'professional'],
    'communication': ['explain', 'communicate', 'listen', 'understand', 'information'],
    'emergency': ['emergency', 'urgent', 'critical', 'immediate']
}

def detect_medical_aspects(text: str) -> List[str]:
    """Detect medical aspects mentioned in the feedback"""
    text_lower = text.lower()
    detected_aspects = []
    
    for aspect, keywords in MEDICAL_ASPECTS.items():
        if any(keyword in text_lower for keyword in keywords):
            detected_aspects.append(aspect)
    
    return detected_aspects

@app.get("/")
async def root():
    return {
        "message": "🏥 HealthAI Sentiment Analysis API",
        "status": "running",
        "endpoints": {
            "analyze_sentiment": "POST /analyze-sentiment",
            "health": "GET /health",
            "model_info": "GET /model-info"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/analyze-sentiment", response_model=SentimentResponse)
async def analyze_sentiment(request: SentimentRequest):
    try:
        # Predict sentiment
        prediction = model.predict([request.text])[0]
        probabilities = model.predict_proba([request.text])[0]
        confidence = max(probabilities)
        
        # Create probability dictionary
        prob_dict = {
            model.classes_[i]: float(probabilities[i]) 
            for i in range(len(model.classes_))
        }
        
        # Detect medical aspects
        aspects = detect_medical_aspects(request.text)
        
        return SentimentResponse(
            sentiment=prediction,
            confidence=confidence,
            probabilities=prob_dict,
            aspects=aspects
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")

@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    return {
        "model_type": str(type(model)),
        "classes": model.classes_.tolist(),
        "features_count": len(model.named_steps['tfidf'].get_feature_names_out()) if hasattr(model.named_steps['tfidf'], 'get_feature_names_out') else "Unknown"
    }

if __name__ == "__main__":
    print("\n🌐 Starting FastAPI server...")
    print("📚 API Documentation available at: http://localhost:8000/docs")
    print("🩺 Health check at: http://localhost:8000/health")
    print("⏹️  Press Ctrl+C to stop the server")
    print("=" * 60)
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )