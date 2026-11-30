"""
Historique MENSUEL national, base de la prévision long terme.

Pourquoi un historique séparé ? Le modèle à 24 h travaille sur quelques semaines au pas de
15 min ; prévoir des mois ou une année entière exige au contraire PLUSIEURS ANNÉES pour
apprendre la saisonnalité (hiver/été) et les tendances (essor du solaire, sortie du charbon…).
Télécharger 10+ ans au pas demi-horaire ligne par ligne prendrait des milliers d'appels :
on demande donc directement à l'API ODRÉ (Opendatasoft Explore v2.1) de faire l'agrégat
mensuel côté serveur (`group_by` + `avg`), soit UN appel par année et par jeu de données.

Sources, par ordre de préférence pour un même mois :
  1. `eco2mix-national-cons-def` : données consolidées puis définitives (depuis 2012) ;
  2. `eco2mix-national-tr` : temps réel, pour les mois pas encore consolidés ;
  3. la table locale `Measurement`, si l'API est injoignable.
"""

from __future__ import annotations

import calendar
from datetime import date

import pandas as pd
import requests

ODRE_BASE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
DATASET_DEF = "eco2mix-national-cons-def"
DATASET_TR = "eco2mix-national-tr"
SOURCE_BY_DATASET = {DATASET_DEF: "cons-def", DATASET_TR: "tr"}
SOURCE_PRIORITY = {"cons-def": 0, "tr": 1, "local": 2}
TIMEOUT_SECONDS = 60

# Séries prévues par le module long terme (consommation totale + production par filière).
ENERGY_FIELDS = [
    "consommation",
    "nucleaire",
    "eolien",
    "solaire",
    "hydraulique",
    "gaz",
    "bioenergies",
    "fioul",
    "charbon",
]

# Un mois n'est utilisé pour l'apprentissage que s'il est suffisamment couvert : un mois à
# moitié mesuré donnerait une moyenne biaisée (ex. seulement les jours froids du début).
MIN_COVERAGE_FOR_TRAINING = 0.80


class MonthlyDataError(RuntimeError):
    pass


def month_start(year: int, month: int) -> date:
    return date(year, month, 1)


def steps_in_month(year: int, month: int, step_minutes: int) -> int:
    return calendar.monthrange(year, month)[1] * 24 * 60 // step_minutes


# --------------------------------------------------------------------------
# API ODRÉ
# --------------------------------------------------------------------------
def available_fields(dataset: str) -> set[str]:
    """Champs réellement présents dans le jeu de données : l'API refuse (HTTP 400) toute
    requête citant un champ inconnu, et les deux jeux RTE n'ont pas exactement le même schéma."""
    try:
        resp = requests.get(f"{ODRE_BASE}/{dataset}", timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise MonthlyDataError(f"Schéma de {dataset} inaccessible : {exc}") from exc
    fields = payload.get("fields") or payload.get("dataset", {}).get("fields") or []
    return {f.get("name") for f in fields if f.get("name")}


def parse_monthly_rows(rows: list[dict], fields: list[str], source: str, step_minutes: int) -> list[dict]:
    """Réponse agrégée de l'API -> liste de dicts {month, source, coverage, <champ>: MW moyen}."""
    out = []
    for row in rows:
        try:
            year = int(row.get("annee", row.get("year(date_heure)")))
            month = int(row.get("mois", row.get("month(date_heure)")))
        except (KeyError, TypeError, ValueError):
            continue
        n = row.get("n") or 0
        expected = steps_in_month(year, month, step_minutes)
        record = {
            "month": month_start(year, month),
            "source": source,
            "coverage": min(1.0, float(n) / expected) if expected else 0.0,
        }
        for f in fields:
            value = row.get(f)
            record[f] = float(value) if value is not None else None
        out.append(record)
    return out


def fetch_monthly_year(dataset: str, year: int, fields: list[str]) -> list[dict]:
    """Moyennes mensuelles (MW) d'une année civile, agrégées côté serveur, en heure de Paris
    (pour que « janvier » corresponde bien au mois civil français)."""
    # Les clés de regroupement sont nommées dans `group_by` (et renvoyées automatiquement) ;
    # `select` ne contient que des agrégats, ce qu'ODSQL accepte sans ambiguïté.
    select = ", ".join(["count(consommation) as n"] + [f"avg({f}) as {f}" for f in fields])
    params = {
        "select": select,
        "where": f"date_heure >= date'{year}-01-01' AND date_heure < date'{year + 1}-01-01' "
        f"AND consommation is not null",
        "group_by": "year(date_heure) as annee, month(date_heure) as mois",
        "limit": 12,
        "timezone": "Europe/Paris",
    }
    try:
        resp = requests.get(f"{ODRE_BASE}/{dataset}/records", params=params, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        rows = resp.json().get("results", [])
    except (requests.RequestException, ValueError) as exc:
        raise MonthlyDataError(f"Agrégat {dataset} {year} indisponible : {exc}") from exc
    # cons-def est au pas de 30 min, tr au pas de 15 min : le taux de couverture en dépend
    step = 30 if dataset == DATASET_DEF else 15
    return parse_monthly_rows(rows, fields, SOURCE_BY_DATASET[dataset], step)


def fetch_monthly_history(start_year: int, end_year: int, on_progress=None) -> list[dict]:
    """Agrégats mensuels des deux jeux RTE sur [start_year, end_year], fusionnés (voir `merge_sources`)."""
    records = []
    for dataset in (DATASET_DEF, DATASET_TR):
        fields_present = available_fields(dataset)
        fields = [f for f in ENERGY_FIELDS if f in fields_present]
        if "consommation" not in fields:
            raise MonthlyDataError(f"{dataset} : champ 'consommation' absent du schéma")
        for year in range(start_year, end_year + 1):
            try:
                rows = fetch_monthly_year(dataset, year, fields)
            except MonthlyDataError:
                rows = []  # année absente de ce jeu (normal : tr ne couvre que le récent)
            records.extend(rows)
            if on_progress is not None:
                on_progress(dataset, year, len(rows))
    return merge_sources(records)


# --------------------------------------------------------------------------
# Repli local + fusion
# --------------------------------------------------------------------------
def aggregate_local_measurements() -> list[dict]:
    """Agrégats mensuels calculés depuis la table Measurement (pas de 15 min)."""
    from .models import Measurement

    qs = Measurement.objects.exclude(consommation__isnull=True).values("timestamp", *ENERGY_FIELDS)
    if not qs:
        return []
    df = pd.DataFrame.from_records(qs)
    ts = pd.to_datetime(df.pop("timestamp"), utc=True).dt.tz_convert("Europe/Paris")
    df["annee"], df["mois"] = ts.dt.year, ts.dt.month
    grouped = df.groupby(["annee", "mois"])
    agg = grouped[ENERGY_FIELDS].mean()
    agg["n"] = grouped["consommation"].count()
    rows = [
        {"annee": a, "mois": m, **{k: (None if pd.isna(v) else v) for k, v in values.items()}}
        for (a, m), values in agg.to_dict("index").items()
    ]
    return parse_monthly_rows(rows, ENERGY_FIELDS, "local", 15)


def merge_sources(records: list[dict]) -> list[dict]:
    """Un seul enregistrement par mois : la source la plus fiable, sauf si elle couvre
    nettement moins le mois qu'une autre (ex. mois en cours absent du consolidé)."""
    best: dict[date, dict] = {}
    for rec in records:
        current = best.get(rec["month"])
        if current is None:
            best[rec["month"]] = rec
            continue
        better_source = SOURCE_PRIORITY[rec["source"]] < SOURCE_PRIORITY[current["source"]]
        much_better_coverage = rec["coverage"] > current["coverage"] + 0.05
        much_worse_coverage = rec["coverage"] < current["coverage"] - 0.05
        if much_better_coverage or (better_source and not much_worse_coverage):
            best[rec["month"]] = rec
    return sorted(best.values(), key=lambda r: r["month"])


def save_monthly(records: list[dict]) -> tuple[int, int]:
    """Écrit les agrégats en base sans jamais remplacer une source plus fiable déjà stockée."""
    from .models import MonthlyEnergy

    existing = {m.month: m for m in MonthlyEnergy.objects.filter(month__in=[r["month"] for r in records])}
    created = updated = 0
    for rec in records:
        current = existing.get(rec["month"])
        if current is not None:
            merged = merge_sources(
                [rec, {"month": current.month, "source": current.source, "coverage": current.coverage}]
            )[0]
            if merged is not rec:
                continue
        fields = {k: rec.get(k) for k in ["source", "coverage", *ENERGY_FIELDS]}
        _, was_created = MonthlyEnergy.objects.update_or_create(month=rec["month"], defaults=fields)
        created += was_created
        updated += not was_created
    return created, updated


def monthly_frame_from_db(min_coverage: float = MIN_COVERAGE_FOR_TRAINING, today: date | None = None) -> pd.DataFrame:
    """DataFrame indexé par mois (Timestamp du 1er du mois), colonnes = MW moyens par énergie.
    Les mois insuffisamment couverts sont exclus (voir MIN_COVERAGE_FOR_TRAINING), ainsi que le
    mois EN COURS : même couvert à 98 % le 30 du mois, il n'est pas terminé, et le compter comme
    « mesuré » le retirerait à tort des mois à prévoir."""
    from .models import MonthlyEnergy

    today = today or date.today()
    qs = MonthlyEnergy.objects.filter(
        coverage__gte=min_coverage, month__lt=month_start(today.year, today.month)
    ).values("month", *ENERGY_FIELDS)
    if not qs:
        return pd.DataFrame(columns=ENERGY_FIELDS, dtype=float)
    df = pd.DataFrame.from_records(qs)
    df.index = pd.to_datetime(df.pop("month"))
    return df.sort_index().astype(float)
