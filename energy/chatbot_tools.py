"""
Outils de l'assistant conversationnel : chacun lit les VRAIES données du site (base, modèles
entraînés) et renvoie un dictionnaire sérialisable en JSON.

Ils servent aux deux modes du chatbot (voir energy/chatbot.py) :
  - mode IA : Claude choisit lui-même les outils à appeler pour répondre ;
  - mode gratuit : des règles détectent l'intention de la question et appellent le bon outil.
Dans les deux cas, aucun chiffre n'est inventé : tout vient de ces fonctions.
"""

from __future__ import annotations

from django.utils import timezone

from . import explainability, forecasting, longterm_explain, monthly_data, services
from . import longterm as lt
from .model_store import load_active_bundle, load_longterm_bundle
from .models import LongTermModelRun, TrainedModel

MAX_CHAT_MONTHS = 36  # au-delà, la réponse devient illisible dans une bulle de discussion


class ToolError(ValueError):
    """Paramètre invalide ou donnée indisponible : le message est montré tel quel (en français)."""


def _round(x, nd=0):
    return None if x is None else round(float(x), nd)


# --------------------------------------------------------------------------
# Temps réel
# --------------------------------------------------------------------------
def current_situation() -> dict:
    """Dernière mesure de consommation, température, mix de production, fraîcheur des données,
    et précision récente de la prévision 24 h (comparée à celle de RTE)."""
    value, ts = services.last_consumption()
    freshness = services.data_freshness()
    mape, n = services.recent_accuracy()
    mape_rte, _ = services.recent_accuracy_rte()
    temp = services.current_temperature()
    mix = services.current_mix() or {}
    total_mix = sum(v for v in mix.values() if v) or None
    return {
        "date_du_jour": timezone.localdate().isoformat(),
        "derniere_mesure": None if ts is None else {"horodatage": ts.isoformat(), "consommation_mw": _round(value)},
        "donnees_en_retard": freshness["stale"],
        "age_derniere_mesure_minutes": freshness["age_minutes"],
        "temperature_nationale_c": _round(temp, 1),
        "mix_production_mw": {k: _round(v) for k, v in mix.items()},
        "mix_production_parts_pct": (
            {k: _round(v / total_mix * 100, 1) for k, v in mix.items() if v is not None} if total_mix else {}
        ),
        "erreur_prevision_24h_mape_pct": _round(mape, 2),
        "erreur_prevision_officielle_rte_mape_pct": _round(mape_rte, 2),
        "points_evalues": n,
    }


def forecast_24h() -> dict:
    """Prévision de la consommation pour les prochaines 24 h (pic, creux, fourchette) et
    décomposition SHAP de la toute prochaine valeur prévue."""
    now = timezone.now()
    points = services.latest_forecast_points(since=now, until=now + timezone.timedelta(hours=24))
    if not points:
        raise ToolError(
            "Aucune prévision à 24 h disponible pour le moment (modèle pas encore entraîné ou collecte arrêtée)."
        )
    peak = max(points, key=lambda p: p.yhat)
    trough = min(points, key=lambda p: p.yhat)
    first = points[0]
    result = {
        "genere_le": max(p.generated_at for p in points).isoformat(),
        "nombre_de_points": len(points),
        "prochaine_valeur": {
            "heure": first.target.isoformat(),
            "prevision_mw": _round(first.yhat),
            "fourchette_mw": [_round(first.yhat_lower), _round(first.yhat_upper)],
        },
        "pic": {"heure": peak.target.isoformat(), "prevision_mw": _round(peak.yhat)},
        "creux": {"heure": trough.target.isoformat(), "prevision_mw": _round(trough.yhat)},
        "moyenne_mw": _round(sum(p.yhat for p in points) / len(points)),
        "points_horaires": [
            {"heure": p.target.isoformat(), "prevision_mw": _round(p.yhat)} for p in points if p.target.minute == 0
        ],
        "explication_shap": None,
    }
    bundle = load_active_bundle()
    if bundle is not None:
        try:
            history = forecasting.series_from_measurements()
            temperature = forecasting.temperature_series_from_db() if bundle.get("use_weather") else None
            shap = explainability.explain_next_forecast(bundle, history, temperature=temperature)
            result["explication_shap"] = {
                "valeur_de_base_mw": shap["base_value"],
                "prediction_mw": shap["prediction"],
                "utilise_la_meteo": shap["used_weather"],
                "contributions": [
                    {"variable": c["feature"], "valeur": c["value_display"], "effet_mw": c["contribution_mw"]}
                    for c in shap["contributions"]
                ],
            }
        except explainability.ExplainabilityError:
            pass
    return result


# --------------------------------------------------------------------------
# Long terme
# --------------------------------------------------------------------------
def _check_energy(energy: str, bundle: dict) -> str:
    if energy not in bundle["energies"]:
        known = ", ".join(bundle["energies"])
        raise ToolError(f"Énergie inconnue : « {energy} ». Énergies disponibles : {known}.")
    return energy


def longterm_forecast(energy: str, months: int | None = None, year: int | None = None) -> dict:
    """Prévision mensuelle d'une énergie (N prochains mois OU année donnée), avec pour chaque mois
    sa valeur, sa fourchette à 80 %, ses composantes et sa justification rédigée."""
    bundle = load_longterm_bundle()
    if bundle is None:
        raise ToolError("Le modèle long terme n'est pas encore entraîné.")
    _check_energy(energy, bundle)
    if year is None:
        months = months or 12
        if not 1 <= months <= MAX_CHAT_MONTHS:
            raise ToolError(f"Le nombre de mois doit être compris entre 1 et {MAX_CHAT_MONTHS}.")
    else:
        months = None
    try:
        payload = longterm_explain.build_forecast_payload(bundle, [energy], months=months, year=year)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    e = payload["energies"][energy]
    return {
        "energie": e["label"],
        "unite": "GWh par mois",
        "dernier_mois_mesure": payload["history_end"],
        "methode": e["method"],
        "erreur_backtest_pct": None if e["backtest"] is None else _round(e["backtest"]["wape"], 1),
        "erreur_reference_naive_pct": (
            None
            if e["backtest"] is None or e["backtest"]["naive_wape"] is None
            else _round(e["backtest"]["naive_wape"], 1)
        ),
        "synthese": e["summary"]["text"],
        "total_twh": e["summary"]["total_twh"],
        "fourchette_twh": [e["summary"]["lower_twh"], e["summary"]["upper_twh"]],
        "mois": [
            {
                "mois": p["label"],
                "mesure": p["observed"],
                "gwh": p["gwh"],
                "fourchette_gwh": None if p["observed"] else [p["gwh_lower"], p["gwh_upper"]],
                "justification": p["justification"],
            }
            for p in e["points"]
        ],
    }


def monthly_history(energy: str, year: int) -> dict:
    """Valeurs MESURÉES (pas prévues) d'une énergie pour une année passée, mois par mois."""
    frame = monthly_data.monthly_frame_from_db()
    if frame.empty or energy not in frame.columns:
        raise ToolError(f"Pas d'historique mensuel pour « {energy} ».")
    s = frame[energy].dropna()
    s = s[s.index.year == year]
    if s.empty:
        first, last = frame.index.min(), frame.index.max()
        raise ToolError(f"Aucune donnée mesurée en {year} (historique disponible : {first:%m/%Y} à {last:%m/%Y}).")
    months = [{"mois": lt.month_label(ts), "gwh": _round(lt.mw_to_gwh(v, ts), 1)} for ts, v in s.items()]
    total = sum(m["gwh"] for m in months)
    return {
        "energie": lt.ENERGY_LABELS.get(energy, energy),
        "annee": year,
        "mois_mesures": len(months),
        "annee_complete": len(months) == 12,
        "total_twh": _round(total / 1000, 2),
        "mois": months,
    }


# --------------------------------------------------------------------------
# Fiabilité et documentation
# --------------------------------------------------------------------------
def model_performance() -> dict:
    """Qualité mesurée des deux modèles : backtest du modèle 24 h (comparé à RTE et à la méthode
    naïve) et erreur au backtest du modèle long terme, énergie par énergie."""
    last_24h = TrainedModel.objects.filter(promoted=True).first()
    run = LongTermModelRun.objects.first()
    return {
        "modele_24h": (
            None
            if last_24h is None
            else {
                "entraine_le": last_24h.trained_at.isoformat(),
                "mape_backtest_pct": _round(last_24h.mape_percent, 2),
                "rmse_mw": _round(last_24h.rmse_mw),
                "mape_methode_naive_semaine_precedente_pct": _round(last_24h.naive_weekly_mape_percent, 2),
                "mape_prevision_officielle_rte_pct": _round(last_24h.rte_mape_percent, 2),
                "utilise_la_meteo": last_24h.use_weather,
            }
        ),
        "modele_long_terme": (
            None
            if run is None
            else {
                "entraine_le": run.trained_at.isoformat(),
                "historique": f"{run.history_start:%m/%Y} à {run.history_end:%m/%Y}",
                "par_energie": {
                    m["label"]: {
                        "erreur_backtest_pct": m["wape"],
                        "erreur_reference_naive_pct": m["naive_wape"],
                        "methode": m["config"],
                        "tendance_pct_par_an": m["trend_pct_per_year"],
                    }
                    for m in run.metrics.values()
                },
            }
        ),
    }


DOCUMENTATION = {
    "projet": (
        "Application Django de prévision de la consommation électrique française. Deux horizons : "
        "(1) les prochaines 24 h, au pas de 15 min, mises à jour en continu ; (2) les mois et années à "
        "venir, pour la consommation et chaque filière de production (nucléaire, éolien, solaire, "
        "hydraulique, gaz, bioénergies, fioul, charbon). Chaque prévision est expliquée : décomposition "
        "SHAP pour le 24 h, décomposition niveau + tendance + saison + écart récent pour le long terme."
    ),
    "donnees": (
        "Source : RTE éCO2mix via la plateforme ODRÉ (open data) — consommation nationale, prévision "
        "officielle de RTE à J-1, production par filière, échanges. Relevés au pas de 15 min, récupérés "
        "chaque minute. Historique mensuel depuis 2012 (jeu consolidé eco2mix-national-cons-def, complété "
        "par le temps réel). Température : Open-Meteo, moyenne pondérée de 8 grandes agglomérations."
    ),
    "modele_24h": (
        "Gradient boosting (HistGradientBoostingRegressor de scikit-learn). Variables : heure, jour de la "
        "semaine, week-end, consommation 24 h / 48 h / 7 j / 14 j plus tôt, moyenne de la veille, et "
        "température si elle améliore le backtest d'au moins 2 %. Évalué par backtest glissant sur 7 jours "
        "(réentraînement quotidien simulé), jamais par découpage aléatoire. Un modèle n'est déployé que si "
        "son MAPE est ≤ 4 %. Comparé à la prévision officielle de RTE sur exactement les mêmes points."
    ),
    "shap": (
        "SHAP décompose une prévision en contributions de chaque variable : valeur de base (prévision "
        "moyenne du modèle) + somme des contributions = prévision exacte (vérifié par un test). Une "
        "contribution positive pousse la prévision vers le haut, une négative vers le bas."
    ),
    "modele_long_terme": (
        "Pour chaque énergie : prévision = niveau de référence + tendance amortie + effet saisonnier du mois "
        "+ écart récent. 24 variantes (forme additive en MW ou multiplicative en %, fenêtre de 3 ans, 5 ans "
        "ou tout l'historique, avec ou sans tendance, avec ou sans écart récent) sont comparées par backtest "
        "glissant (8 dates passées, 12 mois à chaque fois) ; la meilleure est retenue. La prévision est "
        "exactement la somme de ses composantes, ce qui permet de justifier chaque valeur chiffre par chiffre."
    ),
    "fiabilite": (
        "Fiabilité mesurée, jamais supposée : MAPE (erreur absolue moyenne en %) au backtest pour le 24 h, "
        "WAPE (erreur cumulée rapportée au total mesuré) pour le long terme. Chaque modèle est comparé à une "
        "référence naïve (« même jour la semaine précédente » ou « même mois l'an dernier ») : un modèle utile "
        "doit faire mieux. Les fourchettes à 80 % sont calibrées sur les erreurs réelles du backtest."
    ),
    "limites": (
        "Le long terme suppose une météo normale (un hiver très froid ou une année sans vent peuvent sortir "
        "de la fourchette) et ne connaît pas les décisions futures (nouveaux réacteurs, fermetures, grèves). "
        "Au-delà de 2-3 ans, ce sont des ordres de grandeur. Pour le charbon et le fioul, devenus marginaux, "
        "l'erreur relative est élevée. Le 24 h n'utilise que la température comme variable météo."
    ),
    "utilisation": (
        "Page « Temps réel » : consommation mesurée et prévue sur ±24 h, mix de production, température, "
        "explication SHAP. Page « Mois et années à venir » : choisir une période (N mois ou une année) et des "
        "énergies, chaque mois est justifié. API JSON : /api/forecast, /api/longterm-forecast?year=2028, "
        "/api/longterm-explain?energy=solaire&months=12, /healthz."
    ),
}


def documentation(topic: str) -> dict:
    """Fiche de documentation du projet sur un sujet donné."""
    if topic not in DOCUMENTATION:
        raise ToolError(f"Sujet inconnu : « {topic} ». Sujets : {', '.join(DOCUMENTATION)}.")
    return {"sujet": topic, "contenu": DOCUMENTATION[topic]}
