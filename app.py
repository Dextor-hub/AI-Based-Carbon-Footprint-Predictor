import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load trained model and encoders
model = pickle.load(open("carbon_model.pkl", "rb"))
fuel_encoder = pickle.load(open("fuel_encoder.pkl", "rb"))
renewable_encoder = pickle.load(open("renewable_encoder.pkl", "rb"))

# App title
st.title("🌱 AI-Based Carbon Footprint & Energy Predictor")

st.markdown(
    "This application predicts **carbon footprint** based on energy consumption and transport usage."
)

st.header("🔢 Enter Your Details")

# User inputs
electricity_kwh = st.slider(
    "Monthly Electricity Consumption (kWh)", 50, 300, 120
)

vehicles_km = st.slider(
    "Monthly Vehicle Distance (km)", 0, 500, 150
)

fuel_type = st.selectbox(
    "Fuel Type", ["Petrol", "Diesel", "Electric"]
)

renewable_usage = st.selectbox(
    "Do you use Renewable Energy?", ["Yes", "No"]
)

st.info("Click the button below to predict your carbon footprint.")

# Predict button
if st.button("🌍 Predict Carbon Footprint"):

    # Encode categorical inputs
    fuel_encoded = fuel_encoder.transform([fuel_type])[0]
    renewable_encoded = renewable_encoder.transform([renewable_usage])[0]

    # Prepare input array
    input_data = np.array([
        [electricity_kwh, vehicles_km, fuel_encoded, renewable_encoded]
    ])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Display result
    st.success(f"🌱 Estimated Carbon Footprint: {prediction:.2f} kg CO₂")

    # Visualization
    st.subheader("📊 Carbon Footprint Visualization")

    fig, ax = plt.subplots()
    ax.bar(
        ["Electricity (kWh)", "Vehicle Distance (km)", "Predicted CO₂"],
        [electricity_kwh, vehicles_km, prediction]
    )

    ax.set_ylabel("Value")
    ax.set_title("Energy Usage vs Carbon Footprint")

    st.pyplot(fig)

    # Sustainability tips
    st.subheader("♻️ Sustainability Suggestions")

    suggestions = False

    if electricity_kwh > 150:
        st.write("• Reduce electricity usage by switching to energy-efficient appliances.")
        suggestions = True

    if vehicles_km > 200:
        st.write("• Reduce vehicle usage or use public transport.")
        suggestions = True

    if renewable_usage == "No":
        st.write("• Consider switching to renewable energy sources like solar power.")
        suggestions = True

    if not suggestions:
        st.write("✅ Your energy usage is currently efficient. Keep up the sustainable practices!")
