import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Crop Predictor", layout="centered")

@st.cache_resource
def load_saved_files():
    with open('best_logistic_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('scaler.pkl', 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler

try:
    best_model, mm = load_saved_files()
except FileNotFoundError:
    st.error("Error: Files not found.")
    st.stop()

st.title("Crop Class Prediction Web App")
st.write("Enter the environmental parameters below.")
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    temperature = st.number_input("Temperature", value=0.0, step=0.01)

with col2:
    pressure = st.number_input("Pressure", value=0.0, step=0.01)

with col3:
    soil_moisture = st.number_input("Soil Moisture", value=0.0, step=0.01)

st.markdown("---")

if st.button("Predict Crop Class", use_container_width=True):
    user_data = np.array([[temperature, pressure, soil_moisture]])
    scaled_data = mm.transform(user_data)
    
    prediction = best_model.predict(scaled_data)
    prediction_proba = best_model.predict_proba(scaled_data)
    
    st.success("Prediction Completed")
    st.metric(label="Predicted Crop Class", value=str(prediction[0]))
    
