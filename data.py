"""Загрузка и подготовка исторических погодных данных Москвы."""
from pathlib import Path
from datetime import date, timedelta
import requests
import pandas as pd

LATITUDE = 55.7558
LONGITUDE = 37.6173
START_DATE = "2016-01-01"
# Open-Meteo archive data can be published with a short delay; use the latest
# reliably available day rather than requesting incomplete current-day data.
END_DATE = (date.today() - timedelta(days=5)).isoformat()
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_PATH = DATA_DIR / "moscow_weather_2016_present.csv"


def download_weather(force: bool = False) -> pd.DataFrame:
    """Получает архив Open-Meteo и сохраняет ежедневный CSV локально."""
    if DATA_PATH.exists() and not force:
        return pd.read_csv(DATA_PATH, parse_dates=["date"])

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join([
            "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
            "precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours",
            "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
            "shortwave_radiation_sum"
        ]),
        "hourly": "relative_humidity_2m,cloud_cover,pressure_msl",
        "timezone": "Europe/Moscow",
    }
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()

    daily = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    hourly = pd.DataFrame(payload["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.date
    hourly_daily = hourly.groupby("date").agg(
        humidity_mean=("relative_humidity_2m", "mean"),
        cloud_cover_mean=("cloud_cover", "mean"),
        pressure_mean=("pressure_msl", "mean"),
    ).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    hourly_daily["date"] = pd.to_datetime(hourly_daily["date"])
    df = daily.merge(hourly_daily, on="date", how="left")
    df = df.rename(columns={
        "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min",
        "temperature_2m_mean": "temp_mean",
        "precipitation_sum": "precipitation_mm",
        "rain_sum": "rain_mm",
        "snowfall_sum": "snowfall_cm",
        "precipitation_hours": "precipitation_hours",
        "wind_speed_10m_max": "wind_speed_max",
        "wind_gusts_10m_max": "wind_gusts_max",
        "wind_direction_10m_dominant": "wind_direction",
        "shortwave_radiation_sum": "solar_radiation",
    })
    df = df.dropna(subset=["temp_mean", "humidity_mean", "cloud_cover_mean", "pressure_mean", "precipitation_mm"])
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def load_weather() -> pd.DataFrame:
    return download_weather(force=False)
