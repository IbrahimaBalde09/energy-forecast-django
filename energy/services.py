"""
Requêtes partagées entre les vues et les commandes de gestion. Centralise
ici ce qui était avant écrit en SQL brut (vue `latest_forecast`, requête de
MAPE glissant) pour que la logique reste portable entre SQLite (par défaut)
et PostgreSQL (si configuré via DATABASE_URL).
"""

from __future__ import annotations

from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.utils.timezone import is_naive, make_aware

from .models import ForecastPrediction, Measurement, WeatherHourly


def latest_forecast_points(since=None, until=None):
    """Pour chaque instant cible, ne garde que la prévision la plus récemment générée
    (équivalent de la vue SQL `latest_forecast` de la version précédente)."""
    qs = ForecastPrediction.objects.order_by("target", "-generated_at")
    if since is not None:
        qs = qs.filter(target__gte=since)
    if until is not None:
        qs = qs.filter(target__lte=until)

    latest_by_target = {}
    for row in qs:
        if row.target not in latest_by_target:  # premier vu = le plus récent, grâce au tri ci-dessus
            latest_by_target[row.target] = row
    return sorted(latest_by_target.values(), key=lambda r: r.target)


def last_consumption():
    """(valeur, horodatage) de la dernière consommation mesurée, ou (None, None)."""
    row = Measurement.objects.exclude(consommation__isnull=True).order_by("-timestamp").first()
    return (row.consommation, row.timestamp) if row else (None, None)


def recent_accuracy(hours: int = 24, min_points: int = 20, reference=None):
    """MAPE sur les prévisions déjà réalisées des `hours` heures précédant `reference` (maintenant par
    défaut), et le nb de points. MAPE = None si moins de `min_points` (pas encore fiable, voir
    energy.management.commands.check_drift)."""
    reference = reference or timezone.now()
    cutoff = reference - timezone.timedelta(hours=hours)
    points = latest_forecast_points(since=cutoff, until=reference)
    errors = []
    for p in points:
        try:
            actual = Measurement.objects.get(timestamp=p.target).consommation
        except Measurement.DoesNotExist:
            continue
        if actual:
            errors.append(abs(p.yhat - actual) / actual * 100)
    n = len(errors)
    mape = sum(errors) / n if n else None
    return (mape if n >= min_points else None), n


def recent_accuracy_rte(hours: int = 24, min_points: int = 20, reference=None):
    """MAPE de la prévision OFFICIELLE de RTE (colonne `prevision_j1`, déjà présente dans
    chaque relevé) sur les dernières `hours` heures — pour comparer en direct notre modèle
    à la référence du marché, pas seulement au moment de l'entraînement."""
    reference = reference or timezone.now()
    cutoff = reference - timezone.timedelta(hours=hours)
    rows = (
        Measurement.objects.filter(timestamp__gte=cutoff, timestamp__lte=reference)
        .exclude(consommation__isnull=True)
        .exclude(prevision_j1__isnull=True)
        .values_list("consommation", "prevision_j1")
    )
    errors = [abs(forecast - actual) / actual * 100 for actual, forecast in rows if actual]
    n = len(errors)
    return (sum(errors) / n if n >= min_points else None), n


def current_mix():
    row = Measurement.objects.exclude(nucleaire__isnull=True).order_by("-timestamp").first()
    if not row:
        return None
    pairs = [
        ("Nucléaire", row.nucleaire),
        ("Éolien", row.eolien),
        ("Solaire", row.solaire),
        ("Hydraulique", row.hydraulique),
        ("Gaz", row.gaz),
    ]
    return {name: value for name, value in pairs if value is not None}


def current_temperature():
    row = WeatherHourly.objects.filter(timestamp__lte=timezone.now()).order_by("-timestamp").first()
    return row.temperature_c if row else None


# --------------------------------------------------------------------------
# Fraîcheur des données et écriture des relevés RTE
# --------------------------------------------------------------------------
# RTE publie le temps réel avec 15 à 60 min de retard : au-delà de 2 h sans nouvelle mesure,
# ce n'est plus un délai normal mais une collecte arrêtée (planificateur éteint, API en panne…).
STALE_AFTER = timezone.timedelta(hours=2)


def data_freshness(now=None) -> dict:
    """Âge de la dernière mesure, pour signaler clairement une collecte arrêtée au lieu
    d'afficher des graphiques vides sans explication."""
    now = now or timezone.now()
    _, last_ts = last_consumption()
    if last_ts is None:
        return {"last_ts": None, "age_minutes": None, "stale": True}
    age = now - last_ts
    return {
        "last_ts": last_ts.isoformat(),
        "age_minutes": int(age.total_seconds() // 60),
        "stale": age > STALE_AFTER,
    }


MEASUREMENT_FIELDS = [
    "consommation",
    "prevision_j1",
    "prevision_j",
    "fioul",
    "charbon",
    "gaz",
    "nucleaire",
    "eolien",
    "solaire",
    "hydraulique",
    "pompage",
    "bioenergies",
    "ech_physiques",
    "taux_co2",
]


def upsert_measurements(rows: list[dict]) -> tuple[int, int]:
    """Écrit des relevés RTE (format de l'API, clé `date_heure`). Renvoie (créés, mis à jour).
    Partagé par fetch_realtime et fetch_history : une seule correspondance champ API -> modèle."""
    created = updated = 0
    for row in rows:
        ts = parse_datetime(row.get("date_heure") or "")
        if ts is None:
            continue
        if is_naive(ts):
            ts = make_aware(ts)
        fields = {f: row.get(f) for f in MEASUREMENT_FIELDS}
        _, was_created = Measurement.objects.update_or_create(timestamp=ts, defaults=fields)
        created += was_created
        updated += not was_created
    return created, updated
