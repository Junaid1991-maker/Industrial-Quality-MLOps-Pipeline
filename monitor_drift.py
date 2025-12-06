import pandas as pd
import numpy as np
import os
import subprocess
from scipy import stats
import time

# --- Configuration ---
PRODUCTION_LOG_FILE = 'prediction_log.csv'
TRAINING_DATA_FILE = 'training_data.csv' 
DRIFT_THRESHOLD = 0.05  # p-value threshold for statistical significance
MIN_SAMPLES = 20        # Minimum production samples required to run the check
TRAINING_SCRIPT = 'train_model.py'

# --- Core Drift Check Function ---

def check_data_drift():
    """
    1. Loads reference (training) and production (log) data.
    2. Compares feature distributions using a Two-sample T-test.
    3. Triggers re-training if drift is detected.
    """
    print("=" * 60)
    print(f"📊 Running Data Drift Check (Threshold: p < {DRIFT_THRESHOLD})")
    print("=" * 60)

    # 1. Load Data
    try:
        # Load the production log data
        df_prod = pd.read_csv(PRODUCTION_LOG_FILE)
        
        # Load the reference training data (must be present from initial run)
        df_ref = pd.read_csv(TRAINING_DATA_FILE)
        
    except FileNotFoundError as e:
        print(f"❌ ERROR: Missing required file: {e.filename}. Cannot run drift check.")
        return

    # Filter out non-feature columns (timestamp, machine_id, prediction, priority)
    feature_cols = ['sensor_1_mean', 'sensor_2_std', 'sensor_3_rate']

    # 2. Check Sample Size
    prod_sample_size = len(df_prod)
    if prod_sample_size < MIN_SAMPLES:
        print(f"🟡 Insufficient samples ({prod_sample_size}/{MIN_SAMPLES}). Skipping drift check.")
        return

    ref_sample_size = len(df_ref)
    print(f"Comparing {prod_sample_size} production samples against {ref_sample_size} training samples...")

    # 3. Compare Features
    drift_detected = False
    
    for feature in feature_cols:
        
        # EXTRACT DATA and ENSURE IT IS FLOAT TYPE 
        # FIX: Explicitly cast to float to prevent the 'numpy.object_' error and ensure the T-test works.
        try:
            ref_data = df_ref[feature].astype(float)
            prod_data = df_prod[feature].astype(float)
        except Exception as e:
            print(f"❌ ERROR processing feature '{feature}': Could not convert data to numeric. Details: {e}")
            continue

        # Two-sample T-test (Welch's T-test, assuming unequal variances)
        # We test the null hypothesis that the means are equal.
        t_stat, p_value = stats.ttest_ind(ref_data, prod_data, equal_var=False)

        # Output results
        status = "✅ No Drift"
        if p_value < DRIFT_THRESHOLD:
            status = "🚨 DRIFT DETECTED 🚨"
            drift_detected = True

        print(f"\nFeature: {feature}")
        print(f"  Ref Mean: {ref_data.mean():.3f}")
        print(f"  Prod Mean: {prod_data.mean():.3f}")
        print(f"  P-Value: {p_value:.5f} ({status})")

    # 4. Trigger Re-training if drift is significant
    if drift_detected:
        print("\n" + "=" * 60)
        print("🔴 MAJOR DRIFT EVENT: Retraining Pipeline Triggered!")
        print("  A significant change in production data distribution has occurred.")
        print("=" * 60)
        
        # Execute the training script as a subprocess
        try:
            print(f"Executing: python {TRAINING_SCRIPT}")
            # The stdout/stderr from the subprocess is captured here
            result = subprocess.run(['python', TRAINING_SCRIPT], capture_output=True, text=True, check=True)
            print("--- Retraining Log ---")
            print(result.stdout)
            print("----------------------")
            print("✅ Retraining complete. New model artifacts have been saved.")
            
            # Critical step: Clear the production log after re-training 
            # This ensures the next drift check only compares new data.
            os.remove(PRODUCTION_LOG_FILE)
            print(f"🧹 Cleaned up {PRODUCTION_LOG_FILE} for next cycle.")
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Retraining failed (exit code {e.returncode}):")
            print(e.stderr)
        except FileNotFoundError:
            print(f"❌ Retraining failed: Ensure '{TRAINING_SCRIPT}' exists.")

    else:
        print("\n" + "=" * 60)
        print("🟢 No Significant Drift Detected. Production status is Nominal.")
        print("=" * 60)

if __name__ == "__main__":
    check_data_drift()