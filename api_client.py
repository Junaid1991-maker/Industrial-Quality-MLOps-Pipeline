import requests
import json
import time
import random
import os

# --- Configuration ---
API_URL = "http://127.0.0.1:8000/predict_anomaly"

def generate_engineered_data(drift_level=0):
    """
    Generates realistic, engineered sensor data.
    drift_level=0: Normal data
    drift_level=1: Data showing drift
    """
    
    # Baseline for normal data
    mean_s1 = 50.0 + random.uniform(-2, 2)
    std_s2 = 3.0 + random.uniform(-1, 1)
    rate_s3 = 0.0 + random.uniform(-5, 5)

    if drift_level == 1:
        # Introduce a shift to simulate early drift
        mean_s1 += random.uniform(1, 3) 
        std_s2 += random.uniform(0.5, 1.5)
    
    if drift_level == 2:
        # Introduce a significant shift to simulate heavy anomaly
        mean_s1 += random.uniform(5, 10)  # Mean shifts high
        std_s2 += random.uniform(2, 4)    # Std spreads out
        rate_s3 *= 0.5                  # Rate stabilizes/drops (simulated context)


    data = {
        "sensor_1_mean": round(mean_s1, 2),
        "sensor_2_std": round(std_s2, 2),
        "sensor_3_rate": round(rate_s3, 2),
    }
    return data

def send_prediction_request(data: dict, machine_id: str):
    """
    Sends a POST request to the FastAPI server and prints the result.
    """
    # Parameters for the request (query parameters)
    params = {"machine_id": machine_id}

    # Data for the request body (JSON payload)
    headers = {'Content-Type': 'application/json'}
    
    try:
        # Make the request
        response = requests.post(API_URL, params=params, data=json.dumps(data), headers=headers)
        
        # Print status and response
        print(f"\nSending data for {machine_id}: {data}")
        print(f"-> Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            # CORRECTED PRINT STATEMENT: Uses 'prediction' and 'priority' keys, which the server returns.
            print(f"-> Prediction: {'ANOMALY (1)' if result['prediction'] == 1 else 'NORMAL (0)'}")
            print(f"-> Priority: {result['priority']}")
        else:
            print(f"-> Server Error: {response.json().get('detail', 'Unknown error')}")
            
    except requests.exceptions.ConnectionError:
        print("❌ ERROR: Could not connect to the server. Is the FastAPI application running?")

# --- Main execution loop ---

if os.path.exists('prediction_log.csv') and os.path.getsize('prediction_log.csv') > 0:
    # If the log file exists and has content, use the drift mode 
    
    # Simulate data production with drift (most of the data is slightly off)
    drift_level = 1 if random.random() < 0.9 else 2 
    
    if drift_level == 1:
        test_case = "Production Data (Simulated Slight Drift)"
        data_to_send = generate_engineered_data(drift_level=1)
    else:
        test_case = "Production Data (Simulated Heavy Anomaly)"
        data_to_send = generate_engineered_data(drift_level=2)
        
    print(f"--- Test Case: {test_case} ---")
    send_prediction_request(data_to_send, machine_id="LINE-A-UNIT-05")

else:
    # Initial runs: Run test cases
    
    # Test 1: Normal Operation
    print("\n--- Test Case 1: Normal Operation (Expected: LOW Priority) ---")
    normal_data = generate_engineered_data(drift_level=0)
    send_prediction_request(normal_data, machine_id="LINE-B-UNIT-77")

    # Test 2: Clear Anomaly
    print("\n--- Test Case 2: Clear Anomaly (Expected: HIGH Priority) ---")
    anomaly_data = generate_engineered_data(drift_level=2) 
    send_prediction_request(anomaly_data, machine_id="LINE-C-UNIT-12")