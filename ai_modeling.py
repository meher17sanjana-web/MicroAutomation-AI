
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import IsolationForest

# Dashboard configuration
st.set_page_config(
    page_title="MicroAutomation AI Modeling",
    page_icon="🤖",
    layout="wide"
)

# Sensor parameters
columns = [
    "Motor_Current_A",
    "Vibration_g",
    "Vacuum_Pressure_kPa",
    "Cycle_Time_s"
]

# Load existing trained model
@st.cache_resource
def load_model():
    return joblib.load("hybrid_model.pkl")

if "active_model" not in st.session_state:
    st.session_state.active_model = load_model()
    st.session_state.model_name = "Original Hybrid Model"

# Dashboard title
st.title("MicroAutomation AI Modeling System")
st.subheader("Automated IC Tester and Handler")
st.caption("EEGP1 - AI Training and Anomaly Prediction")

# Sidebar
st.sidebar.header("AI Model Control")

st.sidebar.info(
    "Active Model: " + st.session_state.model_name
)

if st.sidebar.button("Restore Original Model"):
    st.session_state.active_model = load_model()
    st.session_state.model_name = "Original Hybrid Model"
    st.rerun()

# Validate uploaded sensor data
def validate_data(data):

    missing = [
        col for col in columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    clean = data[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    if clean.empty:
        raise ValueError("Dataset is empty.")

    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError(
            "Dataset contains missing or invalid values."
        )

    if (clean[
        ["Motor_Current_A", "Vibration_g", "Cycle_Time_s"]
    ] < 0).any().any():
        raise ValueError(
            "Current, vibration and cycle time "
            "cannot be negative."
        )

    return clean

# Hybrid anomaly prediction
def predict_data(data):

    hybrid = st.session_state.active_model

    model = hybrid["model"]
    lower = hybrid["lower_limit"]
    upper = hybrid["upper_limit"]

    ai_prediction = model.predict(data)

    violations = (
        (data < lower) | (data > upper)
    )

    stat_anomaly = violations.any(axis=1)

    anomaly = (
        (ai_prediction == -1) | stat_anomaly
    )

    results = data.copy()

    results["AI_Status"] = np.where(
        anomaly, "ANOMALY", "NORMAL"
    )

    results["Abnormal_Parameters"] = violations.apply(
        lambda row: ", ".join(
            row.index[row].tolist()
        ),
        axis=1
    )

    mask = (
        anomaly &
        (results["Abnormal_Parameters"] == "")
    )

    results.loc[
        mask, "Abnormal_Parameters"
    ] = "Unusual multivariable pattern"

    return results

# Create four  main tabs
tab1, tab2, tab3,tab4 = st.tabs([
    "Manual Data Input",
    "CSV Dataset Upload",
    "AI Model Training",
    "Automatic AI Monitoring"
])

# =====================================
# TAB 1: MANUAL DATA INPUT
# =====================================

with tab1:

    st.header("Enter Sensor Data")

    with st.form("manual_input"):

        c1, c2 = st.columns(2)

        with c1:

            current = st.number_input(
                "Motor Current (A)",
                min_value=0.0,
                value=0.80,
                step=0.01
            )

            vibration = st.number_input(
                "Vibration (g)",
                min_value=0.0,
                value=0.15,
                step=0.01
            )

        with c2:

            vacuum = st.number_input(
                "Vacuum Pressure (kPa)",
                value=-55.0,
                step=1.0
            )

            cycle = st.number_input(
                "Cycle Time (s)",
                min_value=0.0,
                value=2.50,
                step=0.10
            )

        submitted = st.form_submit_button(
            "Run AI Prediction"
        )

    if submitted:

        input_data = pd.DataFrame(
            [[current, vibration, vacuum, cycle]],
            columns=columns
        )

        results = predict_data(input_data)

        status = results["AI_Status"].iloc[0]

        st.subheader("AI Prediction Result")

        if status == "ANOMALY":

            st.error("ANOMALY DETECTED")

            st.warning(
                "Abnormal parameters: " +
                results["Abnormal_Parameters"].iloc[0]
            )

        else:

            st.success("NORMAL OPERATION")

        st.dataframe(results)

        st.download_button(
            "Download Prediction Result",
            results.to_csv(index=False),
            "manual_prediction.csv",
            "text/csv"
        )

# =====================================
# TAB 2: CSV DATASET UPLOAD
# =====================================

with tab2:

    st.header("Upload Sensor Dataset")

    st.write(
        "Upload a CSV file containing "
        "the four required sensor parameters."
    )

    template = pd.DataFrame([
        [0.8, 0.15, -55, 2.5],
        [1.8, 0.50, -55, 5.0],
        [0.8, 0.15, -18, 2.5]
    ], columns=columns)

    st.download_button(
        "Download Sample CSV Template",
        template.to_csv(index=False),
        "sensor_template.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Sensor CSV File",
        type=["csv"],
        key="prediction_file"
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)
            data = validate_data(data)

            st.success("Dataset uploaded successfully!")

            st.write("Dataset preview")
            st.dataframe(data.head(10))

            st.write("Total samples:", len(data))

            if st.button("Analyze Dataset"):

                results = predict_data(data)

                total = len(results)

                abnormal = int(
                    (results["AI_Status"] == "ANOMALY").sum()
                )

                normal = total - abnormal

                a, b, c, d = st.columns(4)

                a.metric("Total Samples", total)
                b.metric("Normal", normal)
                c.metric("Anomalies", abnormal)
                d.metric(
                    "Anomaly Rate",
                    f"{abnormal / total * 100:.1f}%"
                )

                st.subheader("AI Prediction Results")
                st.dataframe(results)

                st.subheader("Classification Summary")

                st.bar_chart(
                    results["AI_Status"].value_counts()
                )

                st.download_button(
                    "Download AI Analysis Results",
                    results.to_csv(index=False),
                    "uploaded_data_predictions.csv",
                    "text/csv"
                )

        except Exception as e:

            st.error(str(e))

# =====================================
# TAB 3: AI MODEL TRAINING
# =====================================

with tab3:

    st.header("Train a New AI Model")

    st.warning(
        "Upload only verified normal operating data "
        "for baseline model training."
    )

    training_file = st.file_uploader(
        "Upload Training Dataset",
        type=["csv"],
        key="training_file"
    )

    trees = st.slider(
        "Number of Trees",
        min_value=100,
        max_value=500,
        value=200,
        step=50
    )

    contamination = st.slider(
        "Contamination Setting",
        min_value=0.01,
        max_value=0.20,
        value=0.10,
        step=0.01
    )

    sigma = st.slider(
        "Statistical Threshold Multiplier",
        min_value=2.0,
        max_value=5.0,
        value=3.0,
        step=0.5
    )

    confirmed = st.checkbox(
        "I confirm that the training dataset "
        "represents normal machine operation."
    )

    if training_file is not None:

        try:

            training_data = pd.read_csv(training_file)
            training_data = validate_data(training_data)

            st.write(
                "Training samples:", len(training_data)
            )

            st.dataframe(training_data.head(10))

            if st.button(
                "Train AI Model",
                disabled=not confirmed
            ):

                if len(training_data) < 100:

                    st.error(
                        "Please provide at least "
                        "100 training samples."
                    )

                elif (training_data.std() == 0).any():

                    st.error(
                        "Each sensor column must contain "
                        "varying readings."
                    )

                else:

                    with st.spinner("Training AI model..."):

                        new_model = IsolationForest(
                            n_estimators=trees,
                            contamination=contamination,
                            random_state=42
                        )

                        new_model.fit(training_data)

                        mean = training_data.mean()
                        std = training_data.std()

                        new_hybrid = {
                            "model": new_model,
                            "lower_limit": mean - sigma * std,
                            "upper_limit": mean + sigma * std
                        }

                        st.session_state.active_model = (
                            new_hybrid
                        )

                        st.session_state.model_name = (
                            "Custom Trained Hybrid Model"
                        )

                    st.rerun()

        except Exception as e:

            st.error(str(e))

    if st.session_state.model_name == (
        "Custom Trained Hybrid Model"
    ):

        st.success("Custom AI model is trained and active!")

        active = st.session_state.active_model

        limits = pd.DataFrame({
            "Lower Limit": active["lower_limit"],
            "Upper Limit": active["upper_limit"]
        })

        st.subheader("Learned Operating Limits")
        st.dataframe(limits)

        buffer = io.BytesIO()

        joblib.dump(active, buffer)

        st.download_button(
            "Download Trained AI Model",
            buffer.getvalue(),
            "custom_hybrid_model.pkl",
            "application/octet-stream"
        )

        st.info(
            "Use the Manual Data Input or CSV Upload "
            "tab to test your newly trained model."
        )

# Footer
st.divider()
st.caption("MicroAutomation | EEGP1 Project")
st.caption("Hybrid AI: Isolation Forest + Statistical Thresholds")
st.caption("Machine Health Monitoring and AI Modeling")
