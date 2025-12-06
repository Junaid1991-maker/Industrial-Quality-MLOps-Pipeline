import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
import os
import time

# --- Configuration ---
MODEL_FILENAME = 'anomaly_detector_rf.joblib'
FEATURES_FILENAME = 'model_features.json'
LOG_FILE = 'prediction_log.csv'
# The global model object and its metadata will be stored in this dictionary
MODEL_STATE = {
    "model": None,
    "features": None,
    "last_load_time": 0.0,
    "model_path": MODEL_FILENAME
}

# --- Pydantic Schema for API Input ---
# The API accepts the engineered features directly
class SensorData(BaseModel):
    sensor_1_mean: float
    sensor_2_std: float
    sensor_3_rate: float

# --- FastAPI App Initialization ---
app = FastAPI(title="Industrial Anomaly Detector MLOps")

# --- Utility Functions for Model Management ---

def load_model_artifacts():
    """
    Loads the model and feature list from disk.
    """
    try:
        model = joblib.load(MODEL_STATE["model_path"])
        with open(FEATURES_FILENAME, 'r') as f:
            features = json.load(f)
            
        print(f"✅ Model loaded successfully from {MODEL_STATE['model_path']}")
        
        # Update global state
        MODEL_STATE["model"] = model
        MODEL_STATE["features"] = features
        MODEL_STATE["last_load_time"] = time.time()
        
    except FileNotFoundError as e:
        print(f"❌ ERROR: Model file not found on disk. Run 'python train_model.py'. Error: {e}")
        raise RuntimeError("Model artifacts missing.")
    except Exception as e:
        print(f"❌ ERROR loading model artifacts: {e}")
        raise RuntimeError("Failed to load model artifacts.")

def get_model():
    """
    Checks the model file's modification time and reloads it if a new version exists.
    This implements Model Hot Reloading.
    """
    model_path = MODEL_STATE["model_path"]
    
    # 1. Check if the model has been loaded yet
    if MODEL_STATE["model"] is None:
        print("🟡 Initial model load triggered.")
        load_model_artifacts()
        return MODEL_STATE["model"], MODEL_STATE["features"]

    # 2. Check the disk modification time of the model file
    try:
        current_mod_time = os.path.getmtime(model_path)
    except FileNotFoundError:
        # Handle case where file is temporarily missing (e.g., during overwriting)
        print("❌ Model file temporarily inaccessible. Using existing in-memory model.")
        return MODEL_STATE["model"], MODEL_STATE["features"]
    
    # 3. Compare disk time with last load time
    if current_mod_time > MODEL_STATE["last_load_time"]:
        print(f"🔄 Detected newer model version on disk (Modified: {current_mod_time}). Reloading model...")
        load_model_artifacts()
        print(f"✅ Model successfully reloaded at {MODEL_STATE['last_load_time']}.")
    
    return MODEL_STATE["model"], MODEL_STATE["features"]

# --- Lifecycle Hook ---

# This function runs when FastAPI starts, ensuring the initial model is loaded.
@app.on_event("startup")
async def startup_event():
    """
    On startup, load the initial model immediately.
    """
    try:
        load_model_artifacts()
    except RuntimeError:
        # Allow the API to start even without the model, but it won't predict
        pass

# --- API Endpoint ---

@app.post("/predict_anomaly")
async def predict_anomaly(data: SensorData, machine_id: str):
    """
    Receives engineered sensor data and returns an anomaly prediction (0=Normal, 1=Anomaly).
    """
    # Use get_model() to retrieve the potentially reloaded model and features
    model, features = get_model()
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently unavailable. Run training pipeline first.")

    # 1. Convert input Pydantic model to a DataFrame row
    input_data = data.model_dump()
    df_predict = pd.DataFrame([input_data], columns=features)

    # 2. Make Prediction
    prediction = model.predict(df_predict)[0]
    
    # 3. Log the prediction result
    log_entry = {
        'timestamp': time.time(),
        'machine_id': machine_id,
        **input_data,
        'prediction': int(prediction)
    }
    
    # Check if log file exists to decide whether to write header
    write_header = not os.path.exists(LOG_FILE) or os.path.getsize(LOG_FILE) == 0
    
    # Append the prediction to the production log (used by the drift monitor)
    df_log = pd.DataFrame([log_entry])
    df_log.to_csv(LOG_FILE, mode='a', header=write_header, index=False)

    # 4. Return the result
    priority = "HIGH" if prediction == 1 else "LOW"
    
    print(f"🤖 Prediction for {machine_id} (Model: {'Reloaded' if MODEL_STATE['last_load_time'] > MODEL_STATE['last_load_time'] else 'Initial'}): Prediction={prediction}, Priority={priority}")
    
    return {"machine_id": machine_id, "prediction": int(prediction), "priority": priority}

# --- Run Server (For local execution) ---
if __name__ == "__main__":
    # Note: We use 'app' since the FastAPI instance is named 'app'
    uvicorn.run(app, host="127.0.0.1", port=8000)