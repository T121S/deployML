import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load model dan label encoder
# Pastikan file .pkl ini berada di folder yang sama dengan app.py
try:
    model = joblib.load('random_forest_model_80_20.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
except Exception as e:
    st.error(f"Gagal memuat model atau encoder: {e}")

# 2. Konfigurasi Halaman
st.set_page_config(page_title='Prediksi Tingkat Obesitas', layout='centered')
st.title('Aplikasi Prediksi Tingkat Obesitas')
st.markdown('Aplikasi ini memprediksi kategori obesitas berdasarkan penelitian Machine Learning Anda.')

# 3. Form Input Pengguna
with st.form("obesity_form"):
    st.subheader("Data Personal")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input('Usia', min_value=1.0, max_value=100.0, value=25.0)
        height = st.number_input('Tinggi Badan (m)', min_value=1.0, max_value=2.5, value=1.70)
    
    with col2:
        weight = st.number_input('Berat Badan (kg)', min_value=10.0, max_value=250.0, value=70.0)
        ncp = st.slider('Jumlah Makan Utama per Hari (NCP)', 1, 4, 3)

    st.subheader("Kebiasaan & Riwayat")
    family_history = st.radio('Riwayat Obesitas di Keluarga?', ['yes', 'no'])
    caec = st.selectbox('Konsumsi Cemilan di Antara Jam Makan (CAEC)', 
                        ['Sometimes', 'Frequently', 'Always', 'no'])

    submit_button = st.form_submit_button("Prediksi Sekarang")

# 4. Pemrosesan Data & Prediksi
if submit_button:
    # A. Feature Engineering: Hitung BMI
    bmi = weight / (height ** 2)

    # B. One-Hot Encoding Manual (Sesuai dengan kolom saat training)
    # List kolom ini harus SAMA PERSIS dengan model.feature_names_in_
    input_data = {
        'Age': age,
        'Weight': weight,
        'NCP': ncp,
        'BMI': bmi,
        'family_history_no': 1 if family_history == 'no' else 0,
        'family_history_yes': 1 if family_history == 'yes' else 0,
        'CAEC_Always': 1 if caec == 'Always' else 0,
        'CAEC_Frequently': 1 if caec == 'Frequently' else 0,
        'CAEC_Sometimes': 1 if caec == 'Sometimes' else 0,
        'CAEC_no': 1 if caec == 'no' else 0
    }

    input_df = pd.DataFrame([input_data])

    # C. Prediksi
    try:
        prediction_encoded = model.predict(input_df)
        prediction_label = label_encoder.inverse_transform(prediction_encoded)

        # Tampilkan Hasil
        st.success(f'Hasil Prediksi: **{prediction_label[0]}**')
        st.info(f'Nilai BMI Anda: **{bmi:.2f}**')
    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")

st.markdown("---")
st.caption("Dibuat untuk keperluan Tugas Skripsi/Penelitian Machine Learning.")