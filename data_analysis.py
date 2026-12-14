
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load sensor data
data = pd.read_csv("sensor_data.csv")

# Create results folder
os.makedirs("Results", exist_ok=True)

# Statistical analysis
summary = data.describe()
print("SENSOR DATA ANALYSIS")
print(summary)

# Save statistical results
summary.to_csv("Results/statistical_summary.csv")

# Generate four sensor graphs
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

titles = [
    "Motor Current (A)",
    "Vibration (g)",
    "Vacuum Pressure (kPa)",
    "Cycle Time (s)"
]

for ax, column, title in zip(
    axes.flatten(), data.columns, titles
):
    ax.plot(data[column], color="blue")
    ax.axhline(
        data[column].mean(),
        color="red",
        linestyle="--",
        label="Mean"
    )
    ax.set_title(title)
    ax.set_xlabel("Sample Number")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("MicroAutomation Sensor Data Analysis")
plt.tight_layout()

# Save graphs
plt.savefig("Results/sensor_graphs.png", dpi=300)

print("Statistical summary saved!")
print("Sensor graphs saved!")

plt.show()
