
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# Load simulated sensor dataset
data = pd.read_csv("sensor_data.csv")

# Create AI anomaly detection model
model = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42
)

# Train AI model
model.fit(data)

# Save trained model
joblib.dump(model, "anomaly_model.pkl")

print("AI model trained successfully!")
print("Training samples:", len(data))

# Simulate different machine conditions
test_data = pd.DataFrame([
    [0.8, 0.15, -55, 2.5],
    [1.8, 0.50, -55, 5.0],
    [0.8, 0.15, -18, 2.5],
    [0.8, 1.20, -55, 2.5],
    [0.8, 0.15, -55, 7.0]
], columns=data.columns)

conditions = [
    "Normal Operation",
    "Motor Jam",
    "Vacuum Leakage",
    "Excessive Vibration",
    "Slow Cycle"
]

# AI anomaly prediction
predictions = model.predict(test_data)

print("\nAI ANOMALY DETECTION RESULTS")
print("----------------------------")

for condition, prediction in zip(
    conditions, predictions
):
    status = "NORMAL" if prediction == 1 else "ANOMALY"
    print(condition, ":", status)

print("\nAI model saved successfully!")

