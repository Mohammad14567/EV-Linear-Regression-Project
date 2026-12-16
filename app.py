"""
EV Battery Range Predictor - website
Run:  streamlit run app.py
"""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="EV Range Predictor", page_icon="🔋", layout="centered")

@st.cache_resource
def load():
    return joblib.load("ev_range_model.joblib"), json.load(open("model_info.json"))

model, info = load()

st.title("🔋 EV Battery Range Predictor")
st.write("Enter the battery, driving and weather conditions, then press **Predict** "
         "to see how many kilometres the car can still drive.")

with st.form("ev_form"):
    st.subheader("Battery")
    c1, c2 = st.columns(2)
    soc = c1.slider("Battery level (SOC %)", 0.0, 100.0, 60.0, 0.5)
    health = c2.slider("Battery health (%)", 70.0, 100.0, 85.0, 0.5)

    st.subheader("Driving")
    c1, c2, c3 = st.columns(3)
    speed = c1.number_input("Speed (km/h)", 0.0, 120.0, 60.0, 1.0)
    power = c2.number_input("Power consumption (kW)", 0.0, 25.0, 13.0, 0.5)
    style = c3.selectbox("Driving style", info["options"]["driving_style"])
    c1, c2, c3 = st.columns(3)
    gradient = c1.number_input("Road gradient (%)", -5.0, 8.0, 1.0, 0.5)
    traffic = c2.selectbox("Traffic density", info["options"]["traffic_density"])
    load_kg = c3.number_input("Vehicle load (kg)", 50.0, 400.0, 225.0, 5.0)
    regen = st.slider("Regenerative braking (%)", 0.0, 50.0, 25.0, 0.5)

    st.subheader("Weather")
    c1, c2, c3 = st.columns(3)
    temp = c1.number_input("Temperature (°C)", 15.0, 45.0, 30.0, 0.5)
    hum = c2.number_input("Humidity (%)", 30.0, 90.0, 60.0, 1.0)
    wind = c3.number_input("Wind speed (km/h)", 0.0, 20.0, 10.0, 0.5)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "battery_soc": soc, "battery_health": health, "speed": speed,
        "power_consumption": power, "road_gradient": gradient, "temperature": temp,
        "humidity": hum, "wind_speed": wind, "vehicle_load": load_kg,
        "regen_braking": regen, "traffic_density": traffic, "driving_style": style,
    }])
    km = max(0.0, float(model.predict(row)[0]))
    st.success(f"## Predicted remaining range: {km:.0f} km")
    st.caption(f"Average error on unseen data: ±{info['mae']:.1f} km (MAE)")

with st.expander("Model performance (30% test set)"):
    a, b, c = st.columns(3)
    a.metric("MAE", f"{info['mae']:.2f} km")
    b.metric("RMSE", f"{info['rmse']:.2f} km")
    c.metric("R²", f"{info['r2']:.3f}")
    st.caption(f"Linear Regression trained on {info['n_train']} rows, tested on {info['n_test']} rows.")
