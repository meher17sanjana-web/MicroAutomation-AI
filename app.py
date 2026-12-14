
import streamlit as st
import pandas as pd
import joblib

# Dashboard configuration
st.set_page_config(
    page_title="MicroAutomation Digital Twin",
    layout="wide"
)

# Load trained hybrid AI model
saved_model = joblib.load("hybrid_model.pkl")

model = saved_model["model"]
lower_limit = saved_model["lower_limit"]
upper_limit = saved_model["upper_limit"]

# Load historical sensor data
data = pd.read_csv("sensor_data.csv")

# Dashboard title
st.title("MicroAutomation Digital Twin")
st.subheader("Automated IC Tester and Handler")
st.caption("EEGP1 - AI Machine Health Monitoring")

# Simulated machine conditions
scenarios = {
    "Normal Operation": [0.8, 0.15, -55, 2.5],
    "Motor Jam": [1.8, 0.50, -55, 5.0],
    "Vacuum Leakage": [0.8, 0.15, -18, 2.5],
    "Excessive Vibration": [0.8, 1.20, -55, 2.5],
    "Slow Cycle": [0.8, 0.15, -55, 7.0]
}

# Sidebar control
st.sidebar.header("Machine Simulation")

condition = st.sidebar.selectbox(
    "Select Machine Condition",
    list(scenarios.keys())
)

values = scenarios[condition]

current_data = pd.DataFrame(
    [values],
    columns=data.columns
)

# Isolation Forest anomaly detection
ai_prediction = model.predict(current_data)[0]

# Statistical anomaly detection
violations = (
    (current_data < lower_limit) |
    (current_data > upper_limit)
)

stat_anomaly = violations.any(axis=1).iloc[0]

# Hybrid anomaly detection decision
anomaly = ai_prediction == -1 or stat_anomaly

# Display current sensor readings
st.header("Current Sensor Readings")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Motor Current", f"{values[0]:.2f} A")
c2.metric("Vibration", f"{values[1]:.2f} g")
c3.metric("Vacuum Pressure", f"{values[2]:.1f} kPa")
c4.metric("Cycle Time", f"{values[3]:.2f} s")

# Display machine health status
st.header("AI Machine Health Status")

if anomaly:
    st.error("ANOMALY DETECTED")
else:
    st.success("NORMAL OPERATION")

# Display fault detection details
st.subheader("Fault Detection Details")

abnormal = violations.columns[
    violations.iloc[0]
].tolist()

if abnormal:
    for sensor in abnormal:
        st.warning(f"Abnormal parameter: {sensor}")
elif anomaly:
    st.warning("Unusual multivariable sensor pattern")
else:
    st.info("All sensor parameters within statistical limits")

# Display historical sensor graphs
st.header("Historical Sensor Data")

g1, g2 = st.columns(2)

with g1:
    st.subheader("Motor Current (A)")
    st.line_chart(data["Motor_Current_A"])

    st.subheader("Vacuum Pressure (kPa)")
    st.line_chart(data["Vacuum_Pressure_kPa"])

with g2:
    st.subheader("Vibration (g)")
    st.line_chart(data["Vibration_g"])

    st.subheader("Cycle Time (s)")
    st.line_chart(data["Cycle_Time_s"])

# Display current sensor data table
st.header("Current Sensor Data")
st.dataframe(current_data)

# Display statistical operating limits
st.header("Statistical Operating Limits")

limits = pd.DataFrame({
    "Lower Limit": lower_limit,
    "Upper Limit": upper_limit
})

st.dataframe(limits)

# Footer
st.divider()
st.caption("MicroAutomation | EEGP1 Project")
st.caption("Detection Method: Isolation Forest + 3-Sigma")
st.caption("Data Source: Simulated Sensor Data")
