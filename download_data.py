"""
download_data.py
CLI script: download historical weather data from Open-Meteo and save to CSV.

Usage examples:
  python download_data.py --city "Kyiv" --start 2015-01-01 --end 2024-12-31
  python download_data.py --lat 50.45 --lon 30.52 --start 2015-01-01 --end 2024-12-31 --out weather_daily.csv
"""

import argparse
import sys
import requests
import pandas as pd
from geopy.geocoders import Nominatim


DAILY_VARIABLES = [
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
]


def geocode(city: str):
    geolocator = Nominatim(user_agent="weather_dl_script")
    loc = geolocator.geocode(city, timeout=10)
    if loc is None:
        raise ValueError(f"Cannot geocode '{city}'")
    return round(loc.latitude, 4), round(loc.longitude, 4)


def download(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": DAILY_VARIABLES,
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    daily = r.json()["daily"]
    df = pd.DataFrame(daily)
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def main():
    parser = argparse.ArgumentParser(description="Download daily weather data from Open-Meteo.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--city", help="City name (geocoded automatically)")
    group.add_argument("--lat", type=float, help="Latitude")
    parser.add_argument("--lon", type=float, help="Longitude (required with --lat)")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--out", default="weather_daily.csv", help="Output CSV file")
    args = parser.parse_args()

    if args.city:
        print(f"Geocoding '{args.city}'...")
        lat, lon = geocode(args.city)
        print(f"  → lat={lat}, lon={lon}")
    else:
        if args.lon is None:
            parser.error("--lon is required when using --lat")
        lat, lon = args.lat, args.lon

    print(f"Downloading data {args.start} → {args.end}...")
    df = download(lat, lon, args.start, args.end)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to '{args.out}'")

    # Quick stats
    rain_days = (df["precipitation_sum"].fillna(0) > 0).sum()
    print(f"Rain days: {rain_days} / {len(df)}  ({rain_days/len(df)*100:.1f}%)")


if __name__ == "__main__":
    main()
