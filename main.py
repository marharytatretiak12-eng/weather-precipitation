"""
main.py
Console script (Variant B): download data → train models → forecast.

Usage:
  python main.py
  python main.py --city "Lviv" --start 2015-01-01 --end 2024-12-31 --forecast-days 7
"""

import argparse
import os
import pickle
import json
import requests
import pandas as pd
import numpy as np
from datetime import date
from geopy.geocoders import Nominatim

from ml_pipeline import WeatherMLPipeline


DAILY_HISTORICAL = [
    "precipitation_sum", "temperature_2m_max", "temperature_2m_min",
    "temperature_2m_mean", "apparent_temperature_max", "apparent_temperature_min",
    "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration", "precipitation_hours",
    "daylight_duration", "sunshine_duration", "rain_sum", "snowfall_sum",
    "relative_humidity_2m_max", "relative_humidity_2m_min",
    "dew_point_2m_max", "dew_point_2m_min", "surface_pressure_max", "surface_pressure_min",
]

DAILY_FORECAST = [c for c in DAILY_HISTORICAL if c not in ("precipitation_sum", "rain_sum", "snowfall_sum")]


def geocode(city):
    g = Nominatim(user_agent="weather_main_script")
    loc = g.geocode(city, timeout=10)
    if loc is None:
        raise ValueError(f"Cannot geocode '{city}'")
    return round(loc.latitude, 4), round(loc.longitude, 4)


def fetch_historical(lat, lon, start, end):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "daily": DAILY_HISTORICAL, "timezone": "auto",
    }, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["daily"])
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_forecast(lat, lon, days=7):
    params = {
        "latitude": lat, "longitude": lon,
        "daily": DAILY_FORECAST,
        "forecast_days": min(days, 16),
        "timezone": "auto",
    }
    # Add precipitation_sum to get actual forecast precipitation for comparison
    params["daily"] = DAILY_FORECAST + ["precipitation_sum"]
    r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["daily"])
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def print_separator(char="═", width=65):
    print(char * width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default="Kyiv")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--csv", default="weather_daily.csv")
    parser.add_argument("--forecast-days", type=int, default=7)
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download if CSV already exists")
    args = parser.parse_args()

    print_separator()
    print("  🌧️  ПРОГНОЗ ОПАДІВ — Open-Meteo + ML")
    print_separator()

    # ── 1. Coordinates ────────────────────────────────────────────────────────
    if args.lat and args.lon:
        lat, lon = args.lat, args.lon
        location_name = f"lat={lat}, lon={lon}"
    else:
        print(f"\n📍 Геокодування '{args.city}'...")
        lat, lon = geocode(args.city)
        location_name = args.city
        print(f"   → lat={lat}, lon={lon}")

    # ── 2. Download historical data ───────────────────────────────────────────
    if args.skip_download and os.path.exists(args.csv):
        print(f"\n📂 Читання даних із '{args.csv}'...")
        df_hist = pd.read_csv(args.csv, parse_dates=["date"])
    else:
        print(f"\n⬇️  Завантаження даних {args.start} → {args.end}...")
        df_hist = fetch_historical(lat, lon, args.start, args.end)
        df_hist.to_csv(args.csv, index=False)
        print(f"   Збережено {len(df_hist)} рядків у '{args.csv}'")

    rain_days = (df_hist["precipitation_sum"].fillna(0) > 0).sum()
    print(f"   Днів з опадами: {rain_days}/{len(df_hist)} ({rain_days/len(df_hist)*100:.1f}%)")

    # ── 3. Train models ────────────────────────────────────────────────────────
    print("\n🤖 Навчання моделей...")
    pipeline = WeatherMLPipeline()
    pipeline.fit(df_hist)

    print(f"\n{'Модель':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
    print("-" * 73)
    for name, m in pipeline.results.items():
        marker = " ✅" if name == pipeline.best_model_name else ""
        print(f"{name:<25} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>9.4f}{marker}")

    print(f"\n🏆 Найкраща модель: {pipeline.best_model_name}")

    fi = pipeline.get_feature_importance()
    if fi is not None:
        print("\n🔑 Топ-10 важливих ознак:")
        for _, row in fi.head(10).iterrows():
            bar = "█" * int(row["importance"] * 40)
            print(f"   {row['feature']:<40} {bar}  {row['importance']:.4f}")

    # Save pipeline + meta
    with open("pipeline.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    with open("meta.json", "w") as f:
        json.dump({"lat": lat, "lon": lon}, f)

    # ── 4. Forecast ────────────────────────────────────────────────────────────
    print(f"\n🔮 Прогноз на {args.forecast_days} днів для '{location_name}'...")
    df_fc = fetch_forecast(lat, lon, days=args.forecast_days)

    preds, probas = pipeline.predict(df_fc)

    print_separator()
    print(f"  {'Дата':<12} {'Прогноз':<28} {'Ймов.%':>7}  {'T max':>6}  {'T min':>6}  {'Вітер':>6}")
    print_separator("─")
    for i, row in df_fc.iterrows():
        label = "🌧️  Очікуються опади  " if preds[i] == 1 else "☀️  Опадів не очікується"
        prob = f"{probas[i]*100:.1f}%"
        tmax = f"{row.get('temperature_2m_max', float('nan')):.1f}°" if pd.notna(row.get('temperature_2m_max')) else "—"
        tmin = f"{row.get('temperature_2m_min', float('nan')):.1f}°" if pd.notna(row.get('temperature_2m_min')) else "—"
        wind = f"{row.get('wind_speed_10m_max', float('nan')):.0f}" if pd.notna(row.get('wind_speed_10m_max')) else "—"
        date_str = pd.to_datetime(row["date"]).strftime("%d.%m.%Y")
        print(f"  {date_str:<12} {label:<28} {prob:>7}  {tmax:>6}  {tmin:>6}  {wind:>5} км/г")
    print_separator()
    print("Готово! Запустіть 'streamlit run app.py' для візуального інтерфейсу.")


if __name__ == "__main__":
    main()
