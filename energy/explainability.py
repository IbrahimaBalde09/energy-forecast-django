"""
Explicabilité du modèle de prévision (SHAP).

Décompose la prochaine prévision en contributions de chaque variable : à
partir de quoi le modèle arrive-t-il à ce chiffre ? Utilise `shap.TreeExplainer`,
exact et rapide sur les modèles à arbres (aucune donnée de fond nécessaire,
contrairement aux explicateurs génériques type KernelSHAP).

Principe : base_value (la prédiction "moyenne" du modèle) + somme des
contributions de chaque variable = la prédiction exacte pour cette ligne.
Vérifié par `test_contributions_reconstruct_the_exact_prediction` dans les tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import forecasting

# Noms lisibles des variables, pour affichage. Toute variable absente de ce
# dictionnaire s'affiche telle quelle (garde-fou si une feature est ajoutée
# plus tard sans mettre ce fichier à jour).
FEATURE_LABELS = {
    "hour": "Heure de la journée",
    "dow": "Jour de la semaine",
    "is_weekend": "Week-end",
    "lag_24h": "Consommation il y a 24 h",
    "lag_48h": "Consommation il y a 48 h",
    "lag_168h": "Consommation la semaine dernière",
    "lag_336h": "Consommation il y a 2 semaines",
    "mean_prev_day": "Moyenne de la veille",
    "temp": "Température",
    "temp_delta_24h": "Variation de température (24 h)",
}


def _format_value(feature: str, value: float) -> str:
    """Valeur brute de la feature, mise en forme pour l'affichage."""
    if feature == "hour":
        h, m = divmod(round(value * 60), 60)
        return f"{h:02d}h{m:02d}"
    if feature == "dow":
        jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
        return jours[int(value)] if 0 <= int(value) <= 6 else str(value)
    if feature == "is_weekend":
        return "oui" if value else "non"
    if feature.startswith("temp"):
        return f"{value:.1f} °C"
    return f"{value:,.0f} MW".replace(",", " ")


class ExplainabilityError(RuntimeError):
    """La décomposition SHAP n'a pas pu être calculée (modèle absent, historique insuffisant)."""


def explain_next_forecast(
    bundle: dict, history: pd.Series, temperature: pd.Series | None = None, top_n: int = 5
) -> dict:
    """Décompose la TOUTE PROCHAINE prévision (le point juste après la dernière mesure connue)
    en contributions de chaque variable. Réutilise `forecast_next` avec horizon=1 pour être
    certain d'expliquer exactement ce que l'API/le dashboard affichent comme "prochaine valeur",
    jamais un calcul parallèle qui pourrait diverger.

    Renvoie {"base_value": ..., "prediction": ..., "contributions": [...], "used_weather": bool},
    `contributions` triée par importance décroissante (valeur absolue), limitée à `top_n`."""
    try:
        _, used_weather = forecasting.forecast_next(bundle, history, horizon_points=1, temperature=temperature)
    except ValueError as exc:
        raise ExplainabilityError(str(exc)) from exc

    if used_weather:
        model, feature_cols = bundle["model_weather"], bundle["features_weather"]
        temp_grid = forecasting.temperature_grid(
            temperature, history.index.union([history.index.max() + forecasting.STEP])
        )
    else:
        model, feature_cols = bundle["model"], bundle["features"]
        temp_grid = None

    y = history.dropna()
    y = y.reindex(pd.date_range(y.index.min(), y.index.max(), freq=f"{forecasting.STEP_MINUTES}min"))
    future_idx = pd.date_range(y.index.max() + forecasting.STEP, periods=1, freq=f"{forecasting.STEP_MINUTES}min")
    extended = pd.concat([y, pd.Series(np.nan, index=future_idx)])
    feats = forecasting.make_features(extended, temp_grid if used_weather else None).loc[future_idx]
    row = feats[feature_cols]

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(row)).reshape(-1)
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])
    prediction = base_value + float(shap_values.sum())

    contributions = sorted(
        (
            {
                "feature": FEATURE_LABELS.get(col, col),
                "value_display": _format_value(col, row[col].iloc[0]),
                "contribution_mw": round(float(sv), 1),
            }
            for col, sv in zip(feature_cols, shap_values, strict=True)
        ),
        key=lambda c: abs(c["contribution_mw"]),
        reverse=True,
    )[:top_n]

    return {
        "base_value": round(base_value, 1),
        "prediction": round(prediction, 1),
        "used_weather": used_weather,
        "contributions": contributions,
    }
