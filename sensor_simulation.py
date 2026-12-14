
import numpy as np
import pandas as pd

# Generate simulated sensor data
np.random.seed(42)

number_of_samples = 500

data = pd.DataFrame({
    "Motor_Current_A": np.random.normal(0.8, 0.05, number_of_samples),
    "Vibration_g": np.random.normal(0.15, 0.02, number_of_samples),
    "Vacuum_Pressure_kPa": np.random.normal(-55, 2, number_of_samples),
    "Cycle_Time_s": np.random.normal(2.5, 0.2, number_of_samples)
})

# Save the dataset
data.to_csv("sensor_data.csv", index=False)

print("Sensor data generated successfully!")
print("Total samples:", len(data))
print(data.head(10))
