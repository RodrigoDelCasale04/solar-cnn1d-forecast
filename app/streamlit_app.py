import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import SolarCNN1D

FEATURE_NAMES = [
    "AC_POWER", "DC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE", "TEMP_DIFF", "HOUR_SIN", "HOUR_COS",
]


@st.cache_resource
def load_model():
    tuning = json.loads((ROOT / "artifacts/tuning.json").read_text(encoding="utf-8"))
    params = tuning["params"]
    model = SolarCNN1D(base_filters=params["base_filters"], dropout=params["dropout"])
    checkpoint = torch.load(ROOT / "artifacts/best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, params


@st.cache_data
def load_data():
    with np.load(ROOT / "data/processed/solar_windows.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    audit = json.loads((ROOT / "artifacts/audit.json").read_text(encoding="utf-8"))
    return data, audit


def inverse_ac(value):
    scaler = joblib.load(ROOT / "artifacts/scaler.joblib")
    return value * scaler.scale_[0] + scaler.mean_[0]


st.set_page_config(page_title="Solar CNN1D Forecast", layout="wide")
st.title("Pronóstico solar a 1 hora - CNN 1D")

if not (ROOT / "artifacts/best_model.pt").exists():
    st.error("No existe el modelo entrenado. Ejecuta primero `uv run python -m src.pipeline`.")
    st.stop()

model, params = load_model()
data, audit = load_data()
X, y, inv, times = data["X"], data["y"], data["inverter_ids"], data["test_times"] if "test_times" in data else data["window_times"]
test_mask = data["test_mask"]
test_indices = np.flatnonzero(test_mask)

tab_forecast, tab_audit, tab_upload = st.tabs([
    "Pronóstico", "Auditoría y Exploración M1", "CSV propio",
])

with tab_forecast:
    col1, col2 = st.columns([1, 2])
    with col1:
        inverter_name = st.selectbox("Inversor", audit["inverters"])
        inverter_id = audit["inverters"].index(inverter_name)
        candidate_indices = [i for i in test_indices if inv[i] == inverter_id]
        if not candidate_indices:
            st.warning("No hay ventanas de test para este inversor.")
            st.stop()
        date_options = sorted(set(pd.to_datetime(times[candidate_indices].astype("datetime64[ns]")).date))
        selected_date = st.selectbox("Fecha del test", date_options)
        same_date = [
            i for i in candidate_indices
            if pd.to_datetime(times[i].astype("datetime64[ns]")).date() == selected_date
        ]
        selected_offset = st.slider("Ventana del día", 0, len(same_date) - 1, 0)
        local_index = same_date[selected_offset]

    window_x = torch.from_numpy(X[local_index:local_index + 1])
    window_inv = torch.from_numpy(inv[local_index:local_index + 1])
    with torch.no_grad():
        cnn_pred = model(window_x, window_inv).numpy()[0]
    real = y[local_index]
    persistence = np.repeat(inverse_ac(window_x[0, 0, -1].item()), 4)
    cnn_pred_kw = cnn_pred
    real_kw = real
    history = inverse_ac(window_x[0, 0].numpy())
    horizon = np.arange(24, 28) * 0.25
    past = np.arange(-24, 0) * 0.25

    mae = float(np.mean(np.abs(cnn_pred_kw - real_kw)))
    rmse = float(np.sqrt(np.mean((cnn_pred_kw - real_kw) ** 2)))
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("MAE ventana", f"{mae:.2f} kW")
    metric_col2.metric("RMSE ventana", f"{rmse:.2f} kW")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=past, y=history, mode="lines", name="Histórico 6 h"))
    fig.add_trace(go.Scatter(x=horizon, y=cnn_pred_kw, mode="lines+markers", name="SolarCNN1D"))
    fig.add_trace(go.Scatter(x=horizon, y=persistence, mode="lines", name="Persistencia"))
    fig.add_trace(go.Scatter(x=horizon, y=real_kw, mode="lines+markers", name="Real"))
    fig.update_layout(
        title=f"Ventana {pd.to_datetime(times[local_index].astype('datetime64[ns]'))}",
        xaxis_title="Horas respecto al final de la historia",
        yaxis_title="AC_POWER (kW)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("XAI - Integrated Gradients")
    xai_path = ROOT / "artifacts/xai.npz"
    if xai_path.exists():
        xai = np.load(xai_path)
        importance = xai["channel_importance"]
        heatmap = xai["heatmap"]
        xfig = go.Figure(go.Bar(
            x=importance, y=FEATURE_NAMES, orientation="h",
        ))
        xfig.update_layout(title="Importancia por variable (3 peores casos)")
        st.plotly_chart(xfig, use_container_width=True)
        hfig = go.Figure(go.Heatmap(
            z=heatmap, x=[f"{-i/4:.2f} h" for i in range(24, 0, -1)],
            y=FEATURE_NAMES, colorscale="Magma",
        ))
        hfig.update_layout(title="Mapa temporal medio de atenciones (Integrated Gradients)")
        st.plotly_chart(hfig, use_container_width=True)

with tab_audit:
    col1, col2 = st.columns(2)
    col1.metric("Filas generación", f"{audit['generation_rows']:,}")
    col1.metric("Filas meteorología", f"{audit['weather_rows']:,}")
    col1.metric("Huecos meteorológicos", audit["weather_missing_timestamps"])
    col2.metric("Fallos de inversor", audit["inverter_failure_events"])
    col2.metric("Fracción nocturna", f"{audit['night_fraction']:.1%}")
    col2.metric("Ratio mediano AC/DC", f"{audit['ac_dc_median_ratio']:.6f}")
    st.write("Huecos por inversor:")
    st.dataframe(pd.DataFrame(
        {"inversor": list(audit["missing_by_inverter"]),
         "huecos": list(audit["missing_by_inverter"].values())}
    ))
    image = ROOT / "artifacts/m1_preprocessing_before_after.png"
    if image.exists():
        st.image(str(image), caption="Comparación antes/después del preprocesado")

with tab_upload:
    st.markdown("Sube un CSV con al menos `DATE_TIME`, `SOURCE_KEY` y `AC_POWER`.")
    uploaded = st.file_uploader("CSV propio", type=["csv"])
    if uploaded:
        try:
            with st.spinner("Validando CSV y generando pronóstico..."):
                frame = pd.read_csv(uploaded)
                required = {"DATE_TIME", "SOURCE_KEY", "AC_POWER"}
                missing = required - set(frame.columns)
                if missing:
                    raise ValueError("Faltan columnas: " + ", ".join(sorted(missing)))
                frame["DATE_TIME"] = pd.to_datetime(frame["DATE_TIME"], dayfirst=True, errors="coerce")
                if frame["DATE_TIME"].isna().all():
                    raise ValueError("DATE_TIME no se pudo interpretar.")
                ac = pd.to_numeric(frame["AC_POWER"], errors="coerce").dropna()
                if len(ac) < 24:
                    raise ValueError("Se requieren al menos 24 registros históricos.")
                values = ac.tail(24).to_numpy(np.float32)
                last_ac = float(values[-1])
                st.success(f"CSV válido: {len(frame)} filas; último AC_POWER={last_ac:.2f} kW")
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=values, mode="lines", name="AC_POWER subido"))
                fig.add_trace(go.Scatter(y=[last_ac] * 4, mode="lines", name="Persistencia 1 h"))
                fig.update_layout(title="Validación visual del CSV propio", yaxis_title="kW")
                st.plotly_chart(fig, use_container_width=True)
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
