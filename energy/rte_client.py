"""
Client RTE éCO2mix (plateforme ODRÉ). Reprend la logique déjà testée et
corrigée du producteur Kafka de la version précédente (filtre sur les
mesures réelles, rattrapage des créneaux manqués) — sans file d'attente
Kafka au milieu : les relevés sont écrits directement en base par le
management command qui appelle ce module.
"""

from __future__ import annotations

import requests

ODRE_API_URL = "https://odre.opendatasoft.com/api/v2/catalog/datasets/eco2mix-national-tr/records"

FIELDS_TO_KEEP = [
    "date_heure",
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


class RteError(RuntimeError):
    pass


def extract_records(payload: dict) -> list[dict]:
    """Compatible avec les deux formats de réponse connus de l'API opendatasoft."""
    if payload.get("records"):
        raw = [r.get("record", {}).get("fields") for r in payload["records"]]
    elif payload.get("results"):
        raw = payload["results"]
    else:
        return []
    return [{k: rec.get(k) for k in FIELDS_TO_KEEP if k in rec} for rec in raw if rec]


def select_updates(records: list[dict], already_seen: dict) -> list[dict]:
    """Relevés à écrire : nouveaux, ou dont la consommation a changé depuis `already_seen`
    (date_heure -> consommation). Ignore les lignes sans mesure réelle (prévisions seules)."""
    updates = [
        r
        for r in records
        if r.get("date_heure")
        and r.get("consommation") is not None
        and already_seen.get(r["date_heure"]) != r["consommation"]
    ]
    return sorted(updates, key=lambda r: r["date_heure"])


def fetch_recent_records(limit: int) -> list[dict] | None:
    """Les `limit` derniers relevés réellement mesurés. None si l'API est injoignable."""
    params = {"where": "consommation is not null", "order_by": "date_heure desc", "limit": limit}
    try:
        resp = requests.get(ODRE_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise RteError(f"Erreur réseau lors de l'appel à l'API ODRÉ : {exc}") from exc
    return extract_records(payload)


def fetch_history(start_date: str, end_date: str, page_size: int = 100) -> list[dict]:
    """Historique complet (pagination automatique) sur une période, mesures réelles seulement."""
    all_rows, offset = [], 0
    while True:
        params = {
            "where": f"date_heure >= '{start_date}' AND date_heure < '{end_date}' AND consommation is not null",
            "order_by": "date_heure asc",
            "limit": page_size,
            "offset": offset,
        }
        resp = requests.get(ODRE_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        rows = extract_records(resp.json())
        if not rows:
            break
        all_rows.extend(rows)
        offset += page_size
        if len(rows) < page_size:
            break
    return all_rows
