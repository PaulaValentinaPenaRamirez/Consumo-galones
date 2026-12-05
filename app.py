import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Predicción de Consumo MPG", layout="centered", page_icon="🚗")

st.title("🚗 Predicción de Consumo de Combustible (MPG)")
st.write("Introduce las especificaciones del vehículo para estimar su rendimiento en millas por galón (MPG).")

# Cargar modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mpg.joblib")

model = cargar_modelo()

# Formulario de entrada
with st.form("pred_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        cylinders = st.selectbox("Cilindros", [3, 4, 5, 6, 8], index=1)
        displacement = st.slider("Desplazamiento (Displacement)", 68.0, 455.0, 193.0, step=1.0)
        horsepower = st.slider("Caballos de Fuerza (Horsepower)", 46.0, 230.0, 104.0, step=1.0)
        
    with col2:
        weight = st.number_input("Peso en Libras (Weight)", min_value=1500, max_value=5200, value=2970, step=10)
        acceleration = st.slider("Aceleración (0 a 60 mph)", 8.0, 25.0, 15.5, step=0.1)
        model_year = st.slider("Año del Modelo (70 - 82)", 70, 82, 76, step=1)
        
    origin = st.selectbox("Origen", ["usa", "japan", "europe"])
    
    submitted = st.form_submit_button("Estimar Consumo")

if submitted:
    # Crear DataFrame de entrada con las columnas que el preprocesador del pipeline espera
    input_data = pd.DataFrame([{
        "cylinders": cylinders,
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year,
        "origin": origin
    }])
    
    try:
        prediction = model.predict(input_data)[0]
        st.success(f"### El consumo estimado es de **{prediction:.2f} MPG**")
        
        # Conversión a litros por 100 km para conveniencia
        l_100km = 235.215 / prediction
        st.info(f"Equivale aproximadamente a **{l_100km:.2f} L/100km**")
    except Exception as e:
        st.error(f"Ocurrió un error al procesar la predicción: {e}")
