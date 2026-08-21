import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# -----------------------------------------------------------------------
# Configuración de página
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Predictor de compra de seguro",
    page_icon="🛡️",
    layout="wide",
)

# -----------------------------------------------------------------------
# Carga del modelo entrenado (parámetros exportados desde el Colab)
# -----------------------------------------------------------------------
MODELO_PATH = Path(__file__).parent / "modelo_logistico_seguro.json"


@st.cache_data
def cargar_modelo(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


modelo = cargar_modelo(MODELO_PATH)
w = np.array(modelo["w"])
b = modelo["b"]
scaler_mean = np.array(modelo["scaler_mean"])
scaler_scale = np.array(modelo["scaler_scale"])
features = modelo["features"]  # ['edad', 'ingreso_mm', 'num_dependientes', 'vivienda_propia']

# Métricas de referencia del modelo (del notebook, set de prueba)
METRICAS = {"accuracy": 0.84, "precision_compra": 0.80, "recall_compra": 0.77, "C": modelo["C"]}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predecir_probabilidad(edad, ingreso_mm, num_dependientes, vivienda_propia):
    x = np.array([edad, ingreso_mm, num_dependientes, vivienda_propia], dtype=float)
    x_std = (x - scaler_mean) / scaler_scale
    z = x_std @ w + b
    return sigmoid(z), x_std


# -----------------------------------------------------------------------
# Sidebar — datos del cliente
# -----------------------------------------------------------------------
st.sidebar.header("Datos del cliente")

edad = st.sidebar.slider("Edad", min_value=18, max_value=75, value=40, step=1)
ingreso_mm = st.sidebar.slider(
    "Ingreso mensual (millones de $)", min_value=0.8, max_value=12.0, value=3.5, step=0.1
)
num_dependientes = st.sidebar.slider("Número de dependientes", min_value=0, max_value=5, value=1, step=1)
vivienda_propia_label = st.sidebar.radio("¿Tiene vivienda propia?", options=["No", "Sí"], horizontal=True)
vivienda_propia = 1 if vivienda_propia_label == "Sí" else 0

st.sidebar.divider()
umbral = st.sidebar.slider(
    "Umbral de decisión",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Probabilidad mínima para clasificar al cliente como 'Compra'. Bajarlo detecta más "
    "compradores potenciales (mejor recall) a costa de más falsas alarmas (peor precision).",
)

# -----------------------------------------------------------------------
# Predicción
# -----------------------------------------------------------------------
prob, x_std = predecir_probabilidad(edad, ingreso_mm, num_dependientes, vivienda_propia)
clasificacion = "Compra" if prob >= umbral else "No compra"

st.title("🛡️ Predictor de compra de seguro")
st.caption(
    "Modelo de regresión logística entrenado sobre un dataset sintético de clientes "
    "(edad, ingreso, dependientes, vivienda propia)."
)

col_izq, col_der = st.columns([1, 1.3])

with col_izq:
    st.subheader("Resultado")

    color = "#E63946" if clasificacion == "Compra" else "#2E86AB"
    st.markdown(
        f"""
        <div style="padding: 1.2rem; border-radius: 0.6rem; background-color: {color}22;
                    border: 2px solid {color}; text-align: center;">
            <div style="font-size: 1rem; color: #555;">Predicción</div>
            <div style="font-size: 2rem; font-weight: 700; color: {color};">{clasificacion}</div>
            <div style="font-size: 1.1rem; color: #333; margin-top: 0.3rem;">
                Probabilidad de compra: <b>{prob*100:.1f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(float(prob))
    st.caption(f"Umbral activo: {umbral:.2f} — la línea de corte que decide la clasificación.")

    st.divider()
    st.subheader("¿Qué está pesando en esta predicción?")

    contribuciones = w * x_std
    df_contrib = pd.DataFrame({"Variable": features, "Contribución": contribuciones}).sort_values(
        "Contribución"
    )

    fig, ax = plt.subplots(figsize=(5, 3))
    colores_barras = ["#E63946" if v > 0 else "#2E86AB" for v in df_contrib["Contribución"]]
    ax.barh(df_contrib["Variable"], df_contrib["Contribución"], color=colores_barras)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Contribución al logit (z)")
    ax.set_title("Aporte de cada variable para este cliente")
    st.pyplot(fig)
    st.caption(
        "Barras rojas empujan hacia 'Compra'; barras azules empujan hacia 'No compra'. "
        "El tamaño depende de qué tan lejos está el valor del cliente respecto al promedio "
        "del dataset de entrenamiento."
    )

with col_der:
    st.subheader("Frontera de decisión (edad vs. ingreso)")
    st.caption(
        "Simplificación en 2D: fija `num_dependientes` y `vivienda_propia` en su promedio para "
        "poder graficar. El punto negro marca al cliente actual."
    )

    edad_grid = np.linspace(18, 75, 200)
    ingreso_grid = np.linspace(0.8, 12.0, 200)
    xx, yy = np.meshgrid(edad_grid, ingreso_grid)

    edad_z_grid = (xx - scaler_mean[0]) / scaler_scale[0]
    ingreso_z_grid = (yy - scaler_mean[1]) / scaler_scale[1]
    # dependientes y vivienda fijos en su promedio -> su versión estandarizada es 0
    z_grid = w[0] * edad_z_grid + w[1] * ingreso_z_grid + b
    prob_grid = sigmoid(z_grid)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    cf = ax2.contourf(xx, yy, prob_grid, levels=25, cmap="RdBu_r", alpha=0.55, vmin=0, vmax=1)
    cs = ax2.contour(xx, yy, prob_grid, levels=[umbral], colors="black", linewidths=2)
    ax2.clabel(cs, fmt={umbral: f"p={umbral:.2f}"})
    ax2.scatter([edad], [ingreso_mm], color="black", s=140, edgecolor="white", zorder=5, marker="*")
    ax2.set_xlabel("Edad")
    ax2.set_ylabel("Ingreso (millones $)")
    fig2.colorbar(cf, ax=ax2, label="Probabilidad de compra")
    st.pyplot(fig2)

    st.divider()
    with st.expander("ℹ️ Sobre el modelo"):
        st.markdown(
            f"""
            - **Variables usadas:** {", ".join(features)}
            - **Regularización (C):** {METRICAS['C']}
            - **Accuracy (set de prueba):** {METRICAS['accuracy']*100:.0f}%
            - **Precision "Compra":** {METRICAS['precision_compra']*100:.0f}%
            - **Recall "Compra":** {METRICAS['recall_compra']*100:.0f}%

            Modelo educativo entrenado sobre un dataset **sintético** — no representa clientes
            reales. Los parámetros vienen del notebook de regresión logística (descenso de
            gradiente *from scratch*, validado contra `scikit-learn`).
            """
        )
