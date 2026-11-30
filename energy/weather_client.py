"""
Client Open-Meteo : température nationale pondérée (8 grandes agglomérations).
Logique identique à la version précédente du projet (déjà testée en détail).
Données Open-Meteo.com, licence CC BY 4.0.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

CITIES = [
    ("Paris", 48.8566, 2.3522, 13.1),
    ("Lyon", 45.7640, 4.8357, 2.3),
    ("Marseille", 43.2965, 5.3698, 1.9),
    ("Toulouse", 43.6047, 1.4442, 1.4),
    ("Lille", 50.6292, 3.0573, 1.2),
    ("Bordeaux", 44.8378, -0.5792, 1.4),
    ("Nantes", 47.2184, -1.5536, 1.0),
    ("Strasbourg", 48.5734, 7.7521, 0.8),
]
WEIGHTS = np.array([c[3] for c in CITIES], dtype=float)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 30
RETRIES = 3
HISTORY_CHUNK_DAYS = 31


class WeatherError(RuntimeError):
    pass


def _base_params() -> dict:
    return {
        "latitude": ",".join(str(c[1]) for c in CITIES),
        "longitude": ",".join(str(c[2]) for c in CITIES),
        "hourly": "temperature_2m",
        "timezone": "GMT",
        "timeformat": "unixtime",
    }


def _request(url: str, params: dict):
    last_error = None
    for attempt in range(RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
            if resp.status_code == 400:
                try:
                    reason = resp.json().get("reason", resp.text[:200])
                except ValueError:
                    reason = resp.text[:200]
                raise WeatherError(f"Open-Meteo a refusé la requête : {reason}")
            resp.raise_for_status()
            return resp.json()
        except WeatherError:
            raise
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < RETRIES - 1:
                time.sleep(2**attempt)
    raise WeatherError(f"Open-Meteo injoignable après {RETRIES} essais : {last_error}")


def parse_payload(payload, weights: np.ndarray = WEIGHTS) -> pd.Series:
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(weights):
        raise WeatherError(f"Réponse inattendue : {len(locations)} localisations reçues, {len(weights)} attendues")

    columns = []
    for loc in locations:
        try:
            hourly = loc["hourly"]
            index = pd.to_datetime(hourly["time"], unit="s")
            values = pd.Series(hourly["temperature_2m"], index=index, dtype=float)
        except (KeyError, TypeError) as exc:
            raise WeatherError(f"Réponse inattendue (champ manquant : {exc})") from exc
        columns.append(values[~values.index.duplicated(keep="last")])

    frame = pd.concat(columns, axis=1).sort_index()
    valid = frame.notna().to_numpy()
    numerator = np.nansum(frame.to_numpy() * weights, axis=1)
    denominator = (valid * weights).sum(axis=1)
    national = pd.Series(
        np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1), np.nan),
        index=frame.index,
        name="temperature_c",
    )
    return national.dropna()


def fetch_historical(start: date, end: date) -> pd.Series:
    pieces = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=HISTORY_CHUNK_DAYS - 1), end)
        params = {**_base_params(), "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat()}
        pieces.append(parse_payload(_request(HISTORICAL_URL, params)))
        cursor = chunk_end + timedelta(days=1)
    if not pieces:
        return pd.Series(dtype=float, name="temperature_c")
    series = pd.concat(pieces)
    return series[~series.index.duplicated(keep="last")].sort_index()


def fetch_recent_and_forecast(past_days: int = 7, forecast_days: int = 3) -> pd.Series:
    params = {**_base_params(), "past_days": past_days, "forecast_days": forecast_days}
    try:
        return parse_payload(_request(FORECAST_URL, params))
    except WeatherError as exc:
        if past_days > 2 and "past_days" in str(exc):
            params["past_days"] = 2
            return parse_payload(_request(FORECAST_URL, params))
        raise
