# HealthAI Suite - Length of Stay Prediction API
# api.py - FastAPI Server

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn

# Load the trained model and features
try:
    model = joblib.load("healthai_los_model_20250920_224111.pkl")
    feature_cols = joblib.load("healthai_features_20250920_224111.pkl")
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# Create FastAPI app
app = FastAPI(
    title="HealthAI Length of Stay Predictor",
    description="AI-powered hospital stay prediction API",
    version="1.0.0"
)

# Define input data structure
class PatientData(BaseModel):
    Hospital_code: int
    Available_Extra_Rooms_in_Hospital: int
    Visitors_with_Patient: int
    Admission_Deposit: float
    Bed_Grade: int
    City_Code_Hospital: int
    City_Code_Patient: int

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "Welcome to HealthAI Suite API",
        "endpoints": {
            "docs": "/docs",
            "predict": "/predict",
            "health": "/health"
        }
    }

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

# Prediction endpoint
@app.post("/predict")
async def predict_length_of_stay(patient_data: PatientData):
    try:
        # Convert input to dictionary
        input_dict = patient_data.dict()
        
        # Map to model feature names
        prediction_data = {
            'Hospital_code': input_dict['Hospital_code'],
            'Available Extra Rooms in Hospital': input_dict['Available_Extra_Rooms_in_Hospital'],
            'Visitors with Patient': input_dict['Visitors_with_Patient'],
            'Admission_Deposit': input_dict['Admission_Deposit'],
            'Bed Grade': input_dict['Bed_Grade'],
            'City_Code_Hospital': input_dict['City_Code_Hospital'],
            'City_Code_Patient': input_dict['City_Code_Patient']
        }
        
        # Create DataFrame
        df = pd.DataFrame([prediction_data])
        
        # Ensure all features are present
        for feature in feature_cols:
            if feature not in df.columns:
                df[feature] = 0  # Default value
                
        # Select features in correct order
        X_pred = df[feature_cols]
        
        # Make prediction
        prediction = model.predict(X_pred)[0]
        
        # Calculate confidence
        confidence = max(0.1, min(0.95, 1 - (abs(prediction - 30) / 100)))
        
        return {
            "prediction": round(float(prediction), 1),
            "confidence": round(float(confidence), 3),
            "units": "days",
            "status": "success"
        }
        
    except Exception as e:
        return {
            "error": str(e),
            "status": "error"
        }

# Run the server
if __name__ == "__main__":
    print("🚀 Starting HealthAI API Server...")
    print("📍 Local URL: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("⏹️  Press Ctrl+C to stop the server")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )