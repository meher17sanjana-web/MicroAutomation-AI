
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

# Create results folder
os.makedirs("Results", exist_ok=True)

# Load trained models
ai_model = joblib.load("anomaly_model.pkl")
hybrid = joblib.load("hybrid_model.pkl")

model = hybrid["model"]
lower_limit = hybrid["lower_limit"]
upper_limit = hybrid["upper_limit"]

# Generate independent simulated test data
rng = np.random.default_rng(100)

columns = [
    "Motor_Current_A",
    "Vibration_g",
    "Vacuum_Pressure_kPa",
    "Cycle_Time_s"
]

def generate_samples(n, condition):
    data = pd.DataFrame({
        "Motor_Current_A": rng.normal(0.8, 0.05, n),
        "Vibration_g": rng.normal(0.15, 0.02, n),
        "Vacuum_Pressure_kPa": rng.normal(-55, 2, n),
        "Cycle_Time_s": rng.normal(2.5, 0.2, n)
    })

    if condition == "Motor Jam":
        data["Motor_Current_A"] = rng.normal(1.8, 0.15, n)
        data["Vibration_g"] = rng.normal(0.5, 0.05, n)
        data["Cycle_Time_s"] = rng.normal(5, 0.3, n)

    elif condition == "Vacuum Leakage":
        data["Vacuum_Pressure_kPa"] = rng.normal(-18, 3, n)

    elif condition == "Excessive Vibration":
        data["Vibration_g"] = rng.normal(1.2, 0.1, n)

    elif condition == "Slow Cycle":
        data["Cycle_Time_s"] = rng.normal(7, 0.5, n)

    data["Condition"] = condition
    data["Actual_Label"] = (
        0 if condition == "Normal Operation" else 1
    )

    return data

# Generate 1000 test samples
test_data = pd.concat([
    generate_samples(500, "Normal Operation"),
    generate_samples(125, "Motor Jam"),
    generate_samples(125, "Vacuum Leakage"),
    generate_samples(125, "Excessive Vibration"),
    generate_samples(125, "Slow Cycle")
], ignore_index=True)

test_data.to_csv(
    "Results/test_dataset.csv",
    index=False
)

X_test = test_data[columns]
y_true = test_data["Actual_Label"]

# Isolation Forest predictions
ai_predictions = (
    ai_model.predict(X_test) == -1
).astype(int)

# Hybrid model predictions
hybrid_ai = model.predict(X_test) == -1

stat_anomaly = (
    (X_test < lower_limit) |
    (X_test > upper_limit)
).any(axis=1)

hybrid_predictions = (
    hybrid_ai | stat_anomaly
).astype(int)

# Calculate performance metrics
def evaluate(name, predictions):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_true, predictions, zero_division=0
        )
    }

metrics = pd.DataFrame([
    evaluate("Isolation Forest", ai_predictions),
    evaluate("Hybrid Model", hybrid_predictions)
])

print("\nAI PERFORMANCE EVALUATION")
print("-----------------------------")
print("Total test samples:", len(test_data))
print(metrics.to_string(index=False))

# Save performance metrics
metrics.to_csv(
    "Results/performance_metrics.csv",
    index=False
)

# Save individual predictions
test_data["Isolation_Forest_Prediction"] = ai_predictions
test_data["Hybrid_Prediction"] = hybrid_predictions

test_data.to_csv(
    "Results/evaluation_results.csv",
    index=False
)

# Generate confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(
    y_true,
    ai_predictions,
    labels=[0, 1],
    display_labels=["Normal", "Anomaly"],
    cmap="Blues",
    ax=axes[0]
)

axes[0].set_title("Isolation Forest")

ConfusionMatrixDisplay.from_predictions(
    y_true,
    hybrid_predictions,
    labels=[0, 1],
    display_labels=["Normal", "Anomaly"],
    cmap="Greens",
    ax=axes[1]
)

axes[1].set_title("Hybrid Model")

plt.tight_layout()
plt.savefig(
    "Results/confusion_matrix.png",
    dpi=300
)
plt.close()

# Generate model comparison graph
ax = metrics.set_index("Model").mul(100).T.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "seagreen"]
)

ax.set_title("AI Model Performance Comparison")
ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 110)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "Results/model_comparison.png",
    dpi=300
)

print("\nEvaluation completed successfully!")
print("Performance metrics saved!")
print("Confusion matrices saved!")
print("Model comparison graph saved!")

plt.show()
