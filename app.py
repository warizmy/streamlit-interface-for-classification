import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Klasifikasi Obesitas AI", layout="centered")

# --- LOAD MODELS ---
@st.cache_resource
def load_all_assets():
    model = load_model('models/model_mlp.keras')
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/label_encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, scaler, encoders

try:
    model, scaler, encoders = load_all_assets()
except Exception as e:
    st.error(f"Gagal memuat model. Error: {e}")
    st.stop()  # ← prevent crash below

# --- UI ---
st.title("Klasifikasi Risiko Obesitas")
st.markdown("Prediksi risiko obesitas menggunakan model Deep Learning (MLP).")
st.divider()

# --- FORM ---
with st.form("prediction_form"):
    st.subheader("Input Data Antropometri")
    col1, col2 = st.columns(2)
    with col1:
        jk = st.selectbox("Jenis Kelamin", options=["Laki-laki", "Perempuan"])
        umur = st.number_input("Umur (bulan)", min_value=0, max_value=240, value=24)
        stunting = st.selectbox("Status Stunting", options=["Tidak Stunting", "Stunting"])
    with col2:
        tinggi = st.number_input("Tinggi Badan (cm)", min_value=30.0, max_value=200.0, value=85.0)
        berat = st.number_input("Berat Badan (kg)", min_value=1.0, max_value=150.0, value=12.0)
    submit = st.form_submit_button("Analisis Risiko")

# --- PREDICTION ---
if submit:
    jk_encoded = 0 if jk == "Laki-laki" else 1
    stunting_encoded = 1 if stunting == "Stunting" else 0

    features = np.array([[jk_encoded, umur, tinggi, berat, stunting_encoded]])
    features_scaled = scaler.transform(features)

    prediction_prob = model.predict(features_scaled)[0][0]
    prediction_label = 1 if prediction_prob > 0.5 else 0

    st.divider()
    if prediction_label == 1:
        st.error("### Hasil: Risiko Obesitas/Overweight")
        st.write(f"Confidence Score: {prediction_prob:.2%}")
    else:
        st.success("### Hasil: Normal")
        st.write(f"Confidence Score: {(1 - prediction_prob):.2%}")
    
    st.info("Catatan: Hasil ini adalah prediksi model AI. Konsultasikan dengan tenaga kesehatan.")