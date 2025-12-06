import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from joblib import dump
import json
import os

# --- Configuration ---
MODEL_FILENAME = 'anomaly_detector_rf.joblib'
FEATURES_FILENAME = 'model_features.json'
REFERENCE_DATA_FILENAME = 'reference_data.csv' 
PRODUCTION_LOG_FILE = 'prediction_log.csv' 

# Set a random seed for reproducibility
np.random.seed(42)

# --- 1. Data Simulation and Preparation ---
def simulate_sensor_data(n_samples=2000):
    """
    Simulates raw time-series sensor data for multiple machines.
    Used only for initial training when no production data exists.
    """
    data = []
    
    machines = ['LINE-A-UNIT-04', 'LINE-B-UNIT-77']
    
    for machine_id in machines:
        # Generate baseline data (Normal state)
        cycles = range(n_samples // 2)
        sensor_1 = np.random.normal(loc=50, scale=2, size=len(cycles))
        sensor_2 = np.random.normal(loc=100, scale=5, size=len(cycles))
        sensor_3 = np.random.normal(loc=0, scale=1, size=len(cycles))
        
        # Introduce Anomaly (Defect state)
        cycles_anomaly = range(n_samples // 2, n_samples)
        sensor_1_anomaly = np.random.normal(loc=100, scale=15, size=len(cycles_anomaly))
        sensor_2_anomaly = np.random.normal(loc=120, scale=20, size=len(cycles_anomaly))
        sensor_3_anomaly = np.random.normal(loc=50, scale=10, size=len(cycles_anomaly))
        
        # Combine normal and anomaly
        df_machine = pd.DataFrame({
            'machine_id': machine_id,
            'cycle': np.concatenate([cycles, cycles_anomaly]),
            'sensor_1': np.concatenate([sensor_1, sensor_1_anomaly]),
            'sensor_2': np.concatenate([sensor_2, sensor_2_anomaly]),
            'sensor_3': np.concatenate([sensor_3, sensor_3_anomaly]),
            'target': np.concatenate([np.zeros(len(cycles)), np.ones(len(cycles_anomaly))])
        })
        data.append(df_machine)
        
    full_df = pd.concat(data, ignore_index=True)
    full_df['target'] = full_df['target'].astype(int)
    
    return engineer_features(full_df)

# --- 2. Feature Engineering (Creates Model Inputs) ---
def engineer_features(df):
    """
    Creates time-series features (mean, std dev, rate of change) from raw data.
    """
    WINDOW_SIZE = 5 
    
    if 'sensor_1' in df.columns:
        df['sensor_1_mean'] = df['sensor_1'].rolling(window=WINDOW_SIZE).mean()
        df['sensor_2_std'] = df['sensor_2'].rolling(window=WINDOW_SIZE).std()
        df['sensor_3_rate'] = df['sensor_3'].diff(periods=1)
    
    df = df.dropna()
    
    return df

# --- 3. Training Pipeline ---
def train_and_save_model(is_retraining=False):
    """
    Executes the full training pipeline, either by simulating data (initial)
    or combining production data (re-training).
    """
    TARGET = 'target'
    FEATURES = ['sensor_1_mean', 'sensor_2_std', 'sensor_3_rate']
    
    if is_retraining:
        print("\n--- 🔄 Auto-Triggered Re-training Pipeline Started ---")
        try:
            # Load production data from the log file
            production_df = pd.read_csv(PRODUCTION_LOG_FILE)
            
            # Use 'prediction' column from log as proxy for the target (label) for re-training
            production_df.rename(columns={'prediction': TARGET}, inplace=True)
            production_df[TARGET] = production_df[TARGET].astype(int)
            
            # Filter production logs to only include the features and the target
            X = production_df[FEATURES]
            y = production_df[TARGET]
            
            print(f"✅ Re-training on {len(X)} labeled production samples.")
            
        except FileNotFoundError as e:
            print(f"❌ Re-training failed: Required file not found ({e}). Falling back to initial training logic.")
            is_retraining = False
            
        except KeyError as e:
             print(f"❌ Re-training failed: Required column not found. Falling back to initial training logic.")
             is_retraining = False
    
    if not is_retraining:
        print("--- 🚀 Initial Model Training Pipeline Started ---")
        # Initial training based on simulation
        feature_data = simulate_sensor_data()
        X = feature_data[FEATURES]
        y = feature_data[TARGET]
        
    # B. Split Data 
    if len(X) < 2:
        print("❌ Cannot train/re-train: Insufficient data samples.")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # C. Model Training (Random Forest Classifier)
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # D. Evaluation (Simple Score)
    score = model.score(X_test, y_test)
    print(f"✅ Model training/re-training complete. Test Accuracy: {score:.4f}")
    
    # E. Persistence (Saving Artifacts)
    
    # 1. Save the Model
    dump(model, MODEL_FILENAME)
    
    # 2. Save the Feature List 
    with open(FEATURES_FILENAME, 'w') as f:
        json.dump(FEATURES, f)

    # 3. Save the Reference Data (only for initial run)
    if not is_retraining:
        X_train.to_csv(REFERENCE_DATA_FILENAME, index=False)
        print(f"✅ Initial Reference Data saved to {REFERENCE_DATA_FILENAME}")
    
    print(f"--- Pipeline Complete. New Model saved to {MODEL_FILENAME} ---")

if __name__ == '__main__':
    train_and_save_model(is_retraining=False)