
import numpy as np
import pandas as pd
import time
from datetime import datetime
from pathlib import Path

# ==========================================
# AUTOMATIC SENSOR DATA COLLECTION
# MicroAutomation - IC Tester and Handler
# ==========================================

# Create automatic data storage folder
folder = Path(__file__).resolve().parent / "Automatic_Data"
folder.mkdir(exist_ok=True)

file_path = folder / "raw_sensor_data.csv"

# Sampling interval in seconds
SAMPLING_INTERVAL = 2

# Initialize sample counter
sample_count = 0

# Random number generator
rng = np.random.default_rng()


# ==========================================
# AUTOMATIC SENSOR DATA GENERATION
# ==========================================

def collect_sensor_data(sample_count):

    # Normal machine operation
    motor_current = rng.normal(0.8, 0.05)
    vibration = rng.normal(0.15, 0.02)
    vacuum_pressure = rng.normal(-55, 2)
    cycle_time = rng.normal(2.5, 0.2)

    condition = "Normal Operation"

    # Automatically simulate machine faults
    phase = sample_count % 100

    # Motor jam
    if 20 <= phase < 30:

        motor_current = rng.normal(1.8, 0.15)
        vibration = rng.normal(0.5, 0.05)
        cycle_time = rng.normal(5.0, 0.3)

        condition = "Motor Jam"

    # Vacuum leakage
    elif 40 <= phase < 50:

        vacuum_pressure = rng.normal(-18, 3)

        condition = "Vacuum Leakage"

    # Excessive vibration
    elif 60 <= phase < 70:

        vibration = rng.normal(1.2, 0.1)

        condition = "Excessive Vibration"

    # Slow machine cycle
    elif 80 <= phase < 90:

        cycle_time = rng.normal(7.0, 0.5)

        condition = "Slow Cycle"

    # Create sensor data record
    sensor_data = {
        "Timestamp": datetime.now().isoformat(
            timespec="milliseconds"
        ),
        "Motor_Current_A": round(motor_current, 4),
        "Vibration_g": round(vibration, 4),
        "Vacuum_Pressure_kPa": round(vacuum_pressure, 4),
        "Cycle_Time_s": round(cycle_time, 4),
        "Simulated_Condition": condition
    }

    return sensor_data


# ==========================================
# AUTOMATIC DATA STORAGE
# ==========================================

def save_sensor_data(sensor_data):

    df = pd.DataFrame([sensor_data])

    df.to_csv(
        file_path,
        mode="a",
        header=not file_path.exists() or
        file_path.stat().st_size == 0,
        index=False
    )


# ==========================================
# CONTINUOUS AUTOMATIC DATA COLLECTION
# ==========================================

def main():

    sample_count = 0

    print("=" * 60)
    print("MICROAUTOMATION AUTOMATIC DATA COLLECTION")
    print("=" * 60)
    print("System Status: RUNNING")
    print("Data Source: Simulated Sensors")
    print("Sampling Interval: 2 seconds")
    print("Data Storage:", file_path)
    print("Press CTRL + C to stop.")
    print("=" * 60)

    try:

        while True:

            # Automatically collect sensor readings
            sensor_data = collect_sensor_data(sample_count)

            # Automatically save collected data
            save_sensor_data(sensor_data)

            sample_count += 1

            # Display collected readings
            print(f"\nSample Number: {sample_count}")
            print("Time:", sensor_data["Timestamp"])
            print("Motor Current:",
                  sensor_data["Motor_Current_A"], "A")
            print("Vibration:",
                  sensor_data["Vibration_g"], "g")
            print("Vacuum Pressure:",
                  sensor_data["Vacuum_Pressure_kPa"], "kPa")
            print("Cycle Time:",
                  sensor_data["Cycle_Time_s"], "s")
            print("Simulated Condition:",
                  sensor_data["Simulated_Condition"])
            print("Data Saved Successfully")
            print("-" * 60)

            # Wait before collecting next reading
            time.sleep(SAMPLING_INTERVAL)

    except KeyboardInterrupt:

        print("\nAutomatic Data Collection Stopped.")
        print("Total Samples Collected:", sample_count)
        print("Data saved to:", file_path)


if __name__ == "__main__":
    main()
