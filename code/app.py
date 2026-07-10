"""
Frontend de prueba - Clasificador de generos de peliculas (NLP)
"""

import faulthandler
faulthandler.enable()

import re
import sys
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

_BASE_DIR = Path(__file__).resolve().parent

def normalize_text(text: str) -> str:
    """Normaliza texto igual que en el notebook (minusculas + solo alfanumericos)."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_data
def load_test_data():
    """Carga el CSV con las peliculas del conjunto de test como diccionarios."""
    try:
        df = pd.read_csv(_BASE_DIR / "datos_test.csv")
        return df.to_dict('records')
    except FileNotFoundError:
        return None

def predict_genre_via_subprocess(text_norm: str) -> str:
    """
    Ejecuta la prediccion en un subproceso aislado.
    Esto soluciona el problema de que el modelo LinearSVC (que usa la libreria en C liblinear)
    genere cierres abruptos (Segmentation Fault / código 139) al correr dentro
    de los hilos de Streamlit usando Python 3.14.
    """
    script = f"""
import sys
import joblib
import warnings
warnings.filterwarnings('ignore')

model_path = '{_BASE_DIR}/modelo_nlp.pkl'
try:
    model = joblib.load(model_path)
    text = sys.stdin.read()
    pred = model.predict([text])[0]
    print(pred)
except Exception as e:
    print("ERROR:", e)
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=text_norm,
            text=True,
            capture_output=True,
            check=True
        )
        return proc.stdout.strip()
    except subprocess.CalledProcessError as e:
        return f"Error en predicción: {e.stderr}"

# ---------------------------------------------------------------------------
# Configuracion general de la pagina
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Predictor de Generos",
    layout="centered",
)

st.title("Clasificador de géneros de películas")
st.markdown(
    "Interfaz de prueba para el modelo **LinearSVC + TF-IDF** entrenado "
    "en el proyecto. Permite verificar las predicciones del modelo sobre "
    "datos de test o ingresar sinopsis nuevas."
)
st.divider()

# ---------------------------------------------------------------------------
# Carga de recursos
# ---------------------------------------------------------------------------

test_data = load_test_data()

if test_data is None:
    st.error("No se encontró el archivo datos_test.csv. Ejecuta la última celda del notebook para exportarlo.")
    st.stop()

if not (_BASE_DIR / "modelo_nlp.pkl").exists():
    st.error("No se encontró el modelo modelo_nlp.pkl. Ejecuta la última celda del notebook para exportarlo.")
    st.stop()

# ---------------------------------------------------------------------------
# Seccion 1 - Predicciones con datos de test
# ---------------------------------------------------------------------------

st.header("1. Predicciones con datos de test")
st.markdown(
    "Las películas listadas a continuación pertenecen al conjunto de prueba "
    "(**X_test**). Selecciona una para ver qué género predice el modelo y "
    "compararlo con el género real."
)

titles = sorted(list(set(str(r["title"]) for r in test_data if pd.notna(r.get("title")))))
selected_title = st.selectbox(
    "Selecciona una pelicula:",
    titles,
    index=None,
    placeholder="Escribe o busca un titulo...",
)

if selected_title:
    row = next(r for r in test_data if str(r.get("title")) == selected_title)

    st.markdown(f"**Género real:** `{row['genero_real']}`")

    with st.expander("Ver texto procesado usado por el modelo"):
        st.text(row["texto_modelo"])

    if st.button("Predecir género", key="btn_test"):
        with st.spinner("Analizando..."):
            text_norm = normalize_text(row["texto_modelo"])
            prediction = predict_genre_via_subprocess(text_norm)

        st.markdown(f"**Género predicho:** `{prediction}`")

        if prediction == row["genero_real"]:
            st.success(f"Acierto: el modelo predijo correctamente **{prediction}**.")
        else:
            st.warning(f"Fallo: el modelo predijo **{prediction}**, pero el género real es **{row['genero_real']}**.")

st.divider()

# ---------------------------------------------------------------------------
# Seccion 2 - Clasificar sinopsis nueva
# ---------------------------------------------------------------------------

st.header("2. Clasificar una sinopsis nueva")
st.markdown(
    "Escribe en inglés la sinopsis, palabras clave o descripción de "
    "cualquier película y el modelo intentará predecir su género."
)

new_text = st.text_area(
    "Sinopsis o descripción (en inglés):",
    height=120,
    placeholder="Ej: A detective investigates a violent robbery while a criminal organization hides evidence...",
)

if st.button("Clasificar", key="btn_new"):
    cleaned = new_text.strip()
    if not cleaned:
        st.warning("Ingresa un texto antes de clasificar.")
    else:
        with st.spinner("Analizando..."):
            text_norm = normalize_text(cleaned)
            prediction = predict_genre_via_subprocess(text_norm)
            st.success(f"Género predicho: **{prediction}**")