import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import os
import pickle
from datetime import date, timedelta
import plotly.graph_objects as go
import plotly.express as px
from geopy.geocoders import Nominatim

from ml_pipeline import WeatherMLPipeline

st.set_page_config(
    page_title="🌧️ Прогноз опадів",
    page_icon="🌧️",
    layout="wide"
)

st.title("🌧️ Прогноз опадів — Open-Meteo + ML")
st.markdown("---")

# ─── helpers ──────────────────────────────────────────────────────────────────

def geocode_city(city_name: str):
    """Return (lat, lon) for a city name, or None."""
    try:
        geolocator = Nominatim(user_agent="weather_precipitation_app")
        location = geolocator.geocode(city_name, timeout=10)
        if location:
            return round(location.latitude, 4), round(location.longitude, 4)
    except Exception:
        pass
    return None


def fetch_historical(lat, lon, start_date, end_date):
    """Download daily historical weather from Open-Meteo."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "daily": [
            "precipitation_sum",
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "apparent_temperature_max",
            "apparent_temperature_min",
            "wind_speed_10m_max",
            "wind_gusts_10m_max",
            "wind_direction_10m_dominant",
            "shortwave_radiation_sum",
            "et0_fao_evapotranspiration",
            "precipitation_hours",
            "daylight_duration",
            "sunshine_duration",
            "rain_sum",
            "snowfall_sum",
            "relative_humidity_2m_max",
            "relative_humidity_2m_min",
            "dew_point_2m_max",
            "dew_point_2m_min",
            "surface_pressure_max",
            "surface_pressure_min",
        ],
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    daily = data["daily"]
    df = pd.DataFrame(daily)
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_forecast(lat, lon, days=7):
    """Download daily forecast from Open-Meteo (up to 16 days)."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "apparent_temperature_max",
            "apparent_temperature_min",
            "wind_speed_10m_max",
            "wind_gusts_10m_max",
            "wind_direction_10m_dominant",
            "shortwave_radiation_sum",
            "et0_fao_evapotranspiration",
            "precipitation_hours",
            "daylight_duration",
            "sunshine_duration",
            "rain_sum",
            "snowfall_sum",
            "relative_humidity_2m_max",
            "relative_humidity_2m_min",
            "dew_point_2m_max",
            "dew_point_2m_min",
            "surface_pressure_max",
            "surface_pressure_min",
        ],
        "forecast_days": min(days, 16),
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    daily = data["daily"]
    df = pd.DataFrame(daily)
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ─── Session state init ────────────────────────────────────────────────────────
for key in ("df_hist", "lat", "lon", "pipeline", "df_forecast"):
    if key not in st.session_state:
        st.session_state[key] = None

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 — Data loading
# ══════════════════════════════════════════════════════════════════════════════
st.header("📥 Блок 1: Завантаження даних")

col1, col2 = st.columns([1, 1])
with col1:
    input_mode = st.radio("Спосіб задання місця:", ["Назва міста", "Координати"])
    if input_mode == "Назва міста":
        city = st.text_input("Місто", value="Kyiv")
    else:
        lat_in = st.number_input("Широта", value=50.45)
        lon_in = st.number_input("Довгота", value=30.52)

with col2:
    start_date = st.date_input("Дата початку", value=date(2015, 1, 1))
    end_date = st.date_input("Дата кінця", value=date(2024, 12, 31))

if st.button("⬇️ Завантажити дані", type="primary"):
    with st.spinner("Завантаження..."):
        # resolve coordinates
        if input_mode == "Назва міста":
            coords = geocode_city(city)
            if coords is None:
                st.error(f"Не вдалося знайти координати для '{city}'.")
                st.stop()
            lat, lon = coords
        else:
            lat, lon = lat_in, lon_in

        st.session_state.lat = lat
        st.session_state.lon = lon

        try:
            df = fetch_historical(lat, lon, start_date, end_date)
            df.to_csv("weather_daily.csv", index=False)
            st.session_state.df_hist = df
            st.success(f"✅ Завантажено {len(df)} записів  (lat={lat}, lon={lon})")
        except Exception as e:
            st.error(f"Помилка завантаження: {e}")

# Show data preview
if st.session_state.df_hist is not None:
    with st.expander("🔍 Переглянути дані"):
        st.dataframe(st.session_state.df_hist.head(50), use_container_width=True)
    st.download_button(
        "💾 Зберегти CSV",
        st.session_state.df_hist.to_csv(index=False).encode("utf-8"),
        file_name="weather_daily.csv",
        mime="text/csv",
    )

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 2 — ML training
# ══════════════════════════════════════════════════════════════════════════════
st.header("🤖 Блок 2: Навчання моделей")

# Allow loading from file if not in session
if st.session_state.df_hist is None and os.path.exists("weather_daily.csv"):
    st.info("Завантаження даних із файлу weather_daily.csv...")
    st.session_state.df_hist = pd.read_csv("weather_daily.csv", parse_dates=["date"])

if st.session_state.df_hist is None:
    st.warning("Спочатку завантажте дані у Блоці 1.")
else:
    if st.button("🚀 Навчити моделі", type="primary"):
        with st.spinner("Навчання моделей, зачекайте..."):
            pipeline = WeatherMLPipeline()
            pipeline.fit(st.session_state.df_hist)
            st.session_state.pipeline = pipeline

            # Save pipeline
            with open("pipeline.pkl", "wb") as f:
                pickle.dump(pipeline, f)

    # Load saved pipeline if exists
    if st.session_state.pipeline is None and os.path.exists("pipeline.pkl"):
        with open("pipeline.pkl", "rb") as f:
            st.session_state.pipeline = pickle.load(f)

    if st.session_state.pipeline is not None:
        pipeline = st.session_state.pipeline
        st.success(f"✅ Найкраща модель: **{pipeline.best_model_name}**")

        # Metrics table
        st.subheader("📊 Метрики всіх моделей")
        metrics_df = pd.DataFrame(pipeline.results).T
        metrics_df = metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc"]]
        metrics_df.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        st.dataframe(metrics_df.style.highlight_max(axis=0, color="#d4edda"), use_container_width=True)

        # Feature importance
        st.subheader("🔑 Важливість ознак (фінальна модель)")
        fi = pipeline.get_feature_importance()
        if fi is not None:
            fig = px.bar(
                fi.head(15),
                x="importance", y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Blues",
                title="Топ-15 ознак",
            )
            fig.update_layout(yaxis={"autorange": "reversed"}, height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Confusion matrix (visual)
        st.subheader("📉 Confusion Matrix")
        cm = pipeline.confusion
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Передбачено", y="Фактично", color="К-сть"),
            x=["Без опадів", "Опади"],
            y=["Без опадів", "Опади"],
            text_auto=True,
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 — Forecast
# ══════════════════════════════════════════════════════════════════════════════
st.header("🌤️ Блок 3: Прогноз опадів")

if st.session_state.pipeline is None:
    st.warning("Спочатку навчіть модель у Блоці 2.")
else:
    if st.session_state.lat is None:
        # try to read coordinates from a meta file
        if os.path.exists("meta.json"):
            with open("meta.json") as f:
                meta = json.load(f)
            st.session_state.lat = meta.get("lat")
            st.session_state.lon = meta.get("lon")

    forecast_days = st.slider("Кількість днів прогнозу", 1, 14, 7)

    if st.button("🔮 Отримати прогноз", type="primary"):
        if st.session_state.lat is None:
            st.error("Координати невідомі. Поверніться до Блоку 1 та завантажте дані.")
        else:
            with st.spinner("Отримання прогнозних даних..."):
                try:
                    df_fc = fetch_forecast(
                        st.session_state.lat,
                        st.session_state.lon,
                        days=forecast_days,
                    )
                    st.session_state.df_forecast = df_fc
                    # Save coords
                    with open("meta.json", "w") as f:
                        json.dump({"lat": st.session_state.lat, "lon": st.session_state.lon}, f)
                except Exception as e:
                    st.error(f"Помилка: {e}")

    if st.session_state.df_forecast is not None:
        pipeline = st.session_state.pipeline
        df_fc = st.session_state.df_forecast.copy()

        preds, probas = pipeline.predict(df_fc)

        df_fc["Прогноз"] = ["🌧️ Очікуються опади" if p == 1 else "☀️ Опадів не очікується" for p in preds]
        df_fc["Ймовірність опадів, %"] = (probas * 100).round(1)

        st.subheader("📅 Результати прогнозу")
        display_cols = {
            "date": "Дата",
            "temperature_2m_max": "T max °C",
            "temperature_2m_min": "T min °C",
            "wind_speed_10m_max": "Вітер км/г",
            "Прогноз": "Прогноз",
            "Ймовірність опадів, %": "Ймовірність, %",
        }
        existing = [c for c in display_cols if c in df_fc.columns]
        df_show = df_fc[existing].rename(columns=display_cols)

        def highlight_rain(row):
            if "Очікуються" in str(row.get("Прогноз", "")):
                return ["background-color: #cce5ff"] * len(row)
            return [""] * len(row)

        st.dataframe(df_show.style.apply(highlight_rain, axis=1), use_container_width=True)

        # Probability chart
        fig_prob = go.Figure()
        fig_prob.add_bar(
            x=df_fc["date"].dt.strftime("%d.%m"),
            y=df_fc["Ймовірність опадів, %"],
            marker_color=[
                "#3498db" if p == 1 else "#f39c12" for p in preds
            ],
            text=df_fc["Ймовірність опадів, %"].astype(str) + "%",
            textposition="outside",
        )
        fig_prob.update_layout(
            title="Ймовірність опадів по днях",
            xaxis_title="Дата",
            yaxis_title="Ймовірність, %",
            yaxis_range=[0, 115],
            height=380,
        )
        st.plotly_chart(fig_prob, use_container_width=True)

        # Temperature chart
        if "temperature_2m_max" in df_fc.columns and "temperature_2m_min" in df_fc.columns:
            fig_temp = go.Figure()
            fig_temp.add_scatter(
                x=df_fc["date"].dt.strftime("%d.%m"),
                y=df_fc["temperature_2m_max"],
                mode="lines+markers",
                name="T max",
                line=dict(color="red"),
            )
            fig_temp.add_scatter(
                x=df_fc["date"].dt.strftime("%d.%m"),
                y=df_fc["temperature_2m_min"],
                mode="lines+markers",
                name="T min",
                line=dict(color="blue"),
            )
            fig_temp.update_layout(
                title="Температура (прогноз)",
                xaxis_title="Дата",
                yaxis_title="°C",
                height=320,
            )
            st.plotly_chart(fig_temp, use_container_width=True)

st.markdown("---")
st.caption("Дані: Open-Meteo API (archive & forecast) • Модель навчена на исторических щоденних даних")
