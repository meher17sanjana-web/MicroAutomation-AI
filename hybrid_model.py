
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import os

# Load training data
data = pd.read_csv("sensor_data.csv")

# Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42
)

model.fit(data)

# Calculate statistical thresholds
mean = data.mean()
std = data.std()

lower_limit = mean - 3 * std
upper_limit = mean + 3 * std

# Simulated test conditions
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

# Isolation Forest predictions
ai_predictions = model.predict(test_data)

# Statistical anomaly detection
violations = (
    (test_data < lower_limit) |
    (test_data > upper_limit)
)

stat_predictions = violations.any(axis=1)

# Combine both detection methods
results = []

print("HYBRID ANOMALY DETECTION RESULTS")
print("--------------------------------")

for i, condition in enumerate(conditions):

    if ai_predictions[i] == -1 or stat_predictions.iloc[i]:
        status = "ANOMALY"
    else:
        status = "NORMAL"

    print(condition, ":", status)

    results.append({
        "Condition": condition,
        "Hybrid_Prediction": status
    })

# Save results
os.makedirs("Results", exist_ok=True)

pd.DataFrame(results).to_csv(
    "Results/hybrid_test_results.csv",
    index=False
)

# Save hybrid model and thresholds
joblib.dump({
    "model": model,
    "lower_limit": lower_limit,
    "upper_limit": upper_limit
}, "hybrid_model.pkl")

print("\nHybrid model saved successfully!")
print("Test results saved successfully!")
