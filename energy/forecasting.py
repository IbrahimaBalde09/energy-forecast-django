"""
Prévision de la consommation électrique à 24 h (gradient boosting).

Logique identique à celle validée dans la version précédente du projet
(pipeline Kafka/Docker) : mêmes features, même protocole de backtest, mêmes
garde-fous contre la fuite de données. Seule la lecture des données change :
ici via l'ORM Django (QuerySet) au lieu de psycopg2 brut.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

STEP_MINUTES = 15
STEP = pd.Timedelta(minutes=STEP_MINUTES)
PPD = 24 * 60 // STEP_MINUTES  # points par jour (96)
MAX_HORIZON_POINTS = PPD

FEATURES = ["hour", "dow", "is_weekend", "lag_24h", "lag_48h", "lag_168h", "lag_336h", "mean_prev_day"]
WEATHER_FEATURES = ["temp", "temp_delta_24h"]
FEATURES_WEATHER = FEATURES + WEATHER_FEATURES
MODEL_PARAMS = dict(max_iter=300, learning_rate=0.06, max_depth=6, random_state=0)
MIN_RELATIVE_GAIN = 0.02
MIN_WEATHER_COVERAGE = 0.90


# --------------------------------------------------------------------------
# Chargement des données depuis l'ORM
# --------------------------------------------------------------------------
def to_grid(df: pd.DataFrame, value_col: str, ts_col: str = "ds") -> pd.Series:
    """DataFrame(ts_col, value_col) -> Series sur une grille régulière de 15 min (NaN si trou)."""
    d = df[[ts_col, value_col]].dropna().copy()
    ts = pd.to_datetime(d[ts_col], utc=True).dt.tz_localize(None)
    d[ts_col] = ts.dt.round(f"{STEP_MINUTES}min")
    s = d.drop_duplicates(ts_col, keep="last").set_index(ts_col)[value_col].astype(float).sort_index()
    if s.empty:
        return s
    idx = pd.date_range(s.index.min(), s.index.max(), freq=f"{STEP_MINUTES}min")
    return s.reindex(idx)


def series_from_measurements(queryset=None) -> pd.Series:
    """Consommation mesurée, depuis le modèle Measurement (toutes les lignes avec consommation connue)."""
    from .models import Measurement

    qs = (queryset or Measurement.objects).exclude(consommation__isnull=True).values("timestamp", "consommation")
    if not qs:
        return pd.Series(dtype=float)
    df = pd.DataFrame.from_records(qs).rename(columns={"timestamp": "ds"})
    return to_grid(df, "consommation")


def temperature_series_from_db() -> pd.Series:
    """Température horaire (passé + prévisions à venir), depuis WeatherHourly."""
    from .models import WeatherHourly

    qs = WeatherHourly.objects.values("timestamp", "temperature_c")
    if not qs:
        return pd.Series(dtype=float)
    df = pd.DataFrame.from_records(qs).rename(columns={"timestamp": "ds"})
    s = df.set_index(pd.to_datetime(df["ds"], utc=True).dt.tz_localize(None))["temperature_c"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def rte_forecast_series_from_db() -> pd.Series:
    """Prévision OFFICIELLE de RTE à J-1 (colonne `prevision_j1`, publiée par RTE elle-même
    la veille), sur la même grille de 15 min que `series_from_measurements`. Sert de référence
    pour juger objectivement notre propre modèle : "on bat RTE" n'a de sens que comparé ainsi."""
    from .models import Measurement

    qs = Measurement.objects.exclude(prevision_j1__isnull=True).values("timestamp", "prevision_j1")
    if not qs:
        return pd.Series(dtype=float)
    df = pd.DataFrame.from_records(qs).rename(columns={"timestamp": "ds"})
    return to_grid(df, "prevision_j1")


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def temperature_grid(temperature: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    t = temperature.dropna()
    t = t[~t.index.duplicated(keep="last")].sort_index()
    if t.empty:
        return pd.Series(np.nan, index=index)
    merged = t.reindex(t.index.union(index)).interpolate(method="time", limit_area="inside")
    return merged.reindex(index)


def make_features(y: pd.Series, temp: pd.Series | None = None) -> pd.DataFrame:
    idx = y.index
    f = pd.DataFrame({"y": y})
    f["hour"] = idx.hour + idx.minute / 60
    f["dow"] = idx.dayofweek
    f["is_weekend"] = (f["dow"] >= 5).astype(int)
    f["lag_24h"] = y.shift(PPD)
    f["lag_48h"] = y.shift(2 * PPD)
    f["lag_168h"] = y.shift(7 * PPD)
    f["lag_336h"] = y.shift(14 * PPD)
    f["mean_prev_day"] = y.shift(PPD).rolling(PPD, min_periods=PPD // 2).mean()
    if temp is not None:
        f["temp"] = temp.reindex(idx)
        f["temp_delta_24h"] = f["temp"] - f["temp"].shift(PPD)
    return f


def _fit(y: pd.Series, temp: pd.Series | None = None, until: pd.Timestamp | None = None):
    f = make_features(y, temp)
    train = f[f["y"].notna() & f["lag_168h"].notna()]
    if temp is not None:
        train = train[train["temp"].notna()]
    if until is not None:
        train = train[train.index < until]
    if len(train) < PPD * 3:
        raise ValueError(f"Pas assez de données pour entraîner ({len(train)} points)")
    cols = FEATURES_WEATHER if temp is not None else FEATURES
    return HistGradientBoostingRegressor(**MODEL_PARAMS).fit(train[cols], train["y"])


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def backtest(
    y: pd.Series,
    days: int = 7,
    temp: pd.Series | None = None,
    on_progress=None,
    rte_forecast: pd.Series | None = None,
) -> dict:
    """`on_progress(i, total)` est appelé après chaque jour simulé, si fourni — utile pour
    afficher une progression en ligne de commande (l'entraînement complet peut prendre
    plusieurs dizaines de secondes, surtout avec la météo qui double le nombre de modèles).

    `rte_forecast`, si fourni, calcule AUSSI le MAPE de la prévision officielle RTE sur
    EXACTEMENT les mêmes points de test que notre modèle : seule une comparaison sur les
    mêmes instants a un sens ("on bat RTE" doit porter sur le même jour, pas une moyenne
    glissante différente)."""
    f = make_features(y, temp)
    cols = FEATURES_WEATHER if temp is not None else FEATURES
    last_midnight = y.index.max().normalize()
    origins = [last_midnight - pd.Timedelta(days=d) for d in range(days, 0, -1)]

    actual, predicted, naive, rte = [], [], [], []
    for i, origin in enumerate(origins, start=1):
        model = _fit(y, temp, until=origin)
        if on_progress is not None:
            on_progress(i, len(origins))
        window = f[(f.index >= origin) & (f.index < origin + pd.Timedelta(days=1))]
        window = window[window["y"].notna()]
        if temp is not None:
            window = window[window["temp"].notna()]
        if window.empty:
            continue
        actual.append(window["y"].to_numpy())
        predicted.append(model.predict(window[cols]))
        naive.append(window["lag_168h"].to_numpy())
        if rte_forecast is not None:
            rte.append(rte_forecast.reindex(window.index).to_numpy())

    if not actual:
        raise ValueError("Backtest impossible : pas assez de jours complets")
    a, p, n = np.concatenate(actual), np.concatenate(predicted), np.concatenate(naive)
    ok = ~np.isnan(n)
    rel = (a - p) / p
    result = {
        "mape": mape(a, p),
        "rmse": rmse(a, p),
        "naive_weekly_mape": mape(a[ok], n[ok]) if ok.any() else float("nan"),
        "n_points": int(len(a)),
        "rel_residual_q10": float(np.quantile(rel, 0.10)),
        "rel_residual_q90": float(np.quantile(rel, 0.90)),
    }
    if rte_forecast is not None:
        r = np.concatenate(rte)
        rok = ~np.isnan(r)
        result["rte_mape"] = mape(a[rok], r[rok]) if rok.any() else None
        result["rte_n_points"] = int(rok.sum())
    return result


def _summary(metrics):
    return {k: metrics[k] for k in ("mape", "rmse", "naive_weekly_mape", "n_points")}


def train_bundle(
    y: pd.Series,
    backtest_days: int = 7,
    temperature: pd.Series | None = None,
    on_progress=None,
    rte_forecast: pd.Series | None = None,
) -> tuple[dict, dict]:
    """`on_progress(label, i, total)` : même rôle que dans `backtest`, avec un `label`
    ("sans météo" / "avec météo") pour distinguer les deux phases d'entraînement.

    `rte_forecast` : voir `backtest` — comparaison à la prévision officielle RTE sur les
    mêmes points de test (toujours calculée sur le backtest "sans météo", le seul exécuté
    dans tous les cas, pour que la comparaison existe même quand la météo est indisponible)."""
    base_progress = (lambda i, n: on_progress("sans météo", i, n)) if on_progress else None
    base = backtest(y, days=backtest_days, on_progress=base_progress, rte_forecast=rte_forecast)
    bundle = {
        "model": _fit(y),
        "features": FEATURES,
        "step_minutes": STEP_MINUTES,
        "max_horizon_hours": MAX_HORIZON_POINTS * STEP_MINUTES // 60,
        "rel_residual_q10": base["rel_residual_q10"],
        "rel_residual_q90": base["rel_residual_q90"],
        "trained_until": y.dropna().index.max(),
        "use_weather": False,
        "backtest": _summary(base),
    }
    report = {
        "base": base,
        "weather": None,
        "use_weather": False,
        "weather_coverage": None,
        "weather_skipped_reason": None,
        "rte_mape": base.get("rte_mape"),
        "rte_n_points": base.get("rte_n_points", 0),
    }

    if temperature is None or len(temperature.dropna()) == 0:
        report["weather_skipped_reason"] = "aucune donnée de température"
        return bundle, report

    grid = temperature_grid(temperature, y.index)
    coverage = float(grid[y.notna()].notna().mean())
    report["weather_coverage"] = coverage
    if coverage < MIN_WEATHER_COVERAGE:
        report["weather_skipped_reason"] = f"température disponible sur {coverage:.0%} de l'historique"
        return bundle, report

    weather_progress = (lambda i, n: on_progress("avec météo", i, n)) if on_progress else None
    weather = backtest(y, days=backtest_days, temp=grid, on_progress=weather_progress)
    report["weather"] = weather
    bundle.update(
        {
            "model_weather": _fit(y, grid),
            "features_weather": FEATURES_WEATHER,
            "weather_rel_residual_q10": weather["rel_residual_q10"],
            "weather_rel_residual_q90": weather["rel_residual_q90"],
        }
    )
    if weather["mape"] < base["mape"] * (1 - MIN_RELATIVE_GAIN):
        bundle["use_weather"] = True
        bundle["backtest"] = _summary(weather)
        report["use_weather"] = True
    return bundle, report


# --------------------------------------------------------------------------
# Prévision
# --------------------------------------------------------------------------
def forecast_next(
    bundle: dict,
    history: pd.Series,
    horizon_points: int = MAX_HORIZON_POINTS,
    temperature: pd.Series | None = None,
) -> tuple[pd.DataFrame, bool]:
    if not 1 <= horizon_points <= MAX_HORIZON_POINTS:
        raise ValueError(f"horizon_points doit être compris entre 1 et {MAX_HORIZON_POINTS}")

    y = history.dropna()
    if y.empty:
        raise ValueError("Historique vide")
    y = y.reindex(pd.date_range(y.index.min(), y.index.max(), freq=f"{STEP_MINUTES}min"))
    last = y.index.max()
    if (last - y.index.min()) < pd.Timedelta(days=8):
        raise ValueError("Historique insuffisant : il faut au moins 8 jours de mesures")

    future_idx = pd.date_range(last + STEP, periods=horizon_points, freq=f"{STEP_MINUTES}min")
    extended = pd.concat([y, pd.Series(np.nan, index=future_idx)])

    use_weather = False
    if bundle.get("use_weather") and temperature is not None:
        feats_w = make_features(extended, temperature_grid(temperature, extended.index)).loc[future_idx]
        use_weather = bool(feats_w[WEATHER_FEATURES].notna().all().all())

    if use_weather:
        yhat = bundle["model_weather"].predict(feats_w[bundle["features_weather"]])
        q10, q90 = bundle["weather_rel_residual_q10"], bundle["weather_rel_residual_q90"]
    else:
        feats = make_features(extended).loc[future_idx]
        yhat = bundle["model"].predict(feats[bundle["features"]])
        q10, q90 = bundle["rel_residual_q10"], bundle["rel_residual_q90"]

    return (
        pd.DataFrame(
            {
                "ds": future_idx,
                "yhat": yhat,
                "yhat_lower": yhat * (1 + q10),
                "yhat_upper": yhat * (1 + q90),
            }
        ),
        use_weather,
    )
