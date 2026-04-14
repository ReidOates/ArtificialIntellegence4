from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json
import os
import train_model

app = FastAPI(title="ANN Prediction API", description="Predict Stress Level using Artificial Neural Networks")

# Allow requests from Next.js (usually runs on port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the static directory
frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
os.makedirs(frontend_path, exist_ok=True)
app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
async def serve_frontend():
    index_file = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "index.html not found in frontend directory"}

# Input data schema
class PredInput(BaseModel):
    Age: float
    Sleep_Hours: float
    Work_Study_Hours: float
    Social_Media_Usage: float
    Physical_Activity: str # 'Low', 'Medium', 'High'
    Anxiety: int # 0 or 1
    Depression: int # 0 or 1
    Burnout: int # 0 or 1

# Global variables for model and scaler cache
MODEL_PATH = "model.keras"
SCALER_PATH = "scaler.pkl"
METRICS_PATH = "metrics.json"

model = None
scaler = None

def load_resources():
    global model, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
        except Exception as e:
            print(f"Error loading resources: {e}")

# Call load_resources on start
load_resources()

@app.on_event("startup")
async def startup_event():
    # If not trained yet, let's train it
    if model is None or scaler is None:
        pass # Better to call /train endpoint or provide manual script

@app.post("/train")
async def train_endpoint(background_tasks: BackgroundTasks):
    """
    Trigger the model training process in the background to avoid blocking.
    """
    def run_training():
        train_model.train()
        load_resources() # Reload model after training
        
    background_tasks.add_task(run_training)
    return {"message": "Training started in background..."}

@app.post("/predict")
async def predict_endpoint(data: PredInput):
    """
    Predict Stress Level
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model is not trained yet. Call /train or run train_model.py")
    
    # Preprocessing: Map Physical_Activity to numerical
    activity_map = {'Low': 0, 'Medium': 1, 'High': 2}
    activity_val = activity_map.get(data.Physical_Activity, 0)

    # Needs to match the feature array exactly as trained
    input_features = pd.DataFrame([{
        "Age": data.Age,
        "Sleep_Hours": data.Sleep_Hours,
        "Work_Study_Hours": data.Work_Study_Hours,
        "Social_Media_Usage": data.Social_Media_Usage,
        "Physical_Activity": activity_val,
        "Anxiety": data.Anxiety,
        "Depression": data.Depression,
        "Burnout": data.Burnout
    }])
    
    # Scale input
    scaled_input = scaler.transform(input_features)
    
    # Predict
    predicted_val = model.predict(scaled_input)[0][0]
    
    # Bound the result to 1-10
    predicted_val = max(1, min(10, predicted_val))
    
    return {
        "predicted_stress_level": float(predicted_val),
        "status": "success"
    }

@app.get("/metrics")
async def get_metrics():
    """
    Returns MAE, MSE, R2 Score, Overfitting/Underfitting status, and chart data.
    """
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="Metrics not found. Train the model first.")
        
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
        
    return metrics
