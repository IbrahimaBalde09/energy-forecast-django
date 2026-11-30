"""
Chargement/sauvegarde du modèle de prévision actif (remplace le montage en
volume Docker + MLflow de la version précédente par un simple fichier local,
suivi dans la table TrainedModel pour garder un historique des entraînements).
"""

from __future__ import annotations

import threading

import joblib
from django.conf import settings

_lock = threading.Lock()
_cache = {"bundle": None, "mtime": None}


def active_model_path():
    return settings.MODEL_DIR / "active_model.joblib"


def save_as_active(bundle: dict) -> None:
    path = active_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(path)  # remplacement atomique : jamais de fichier à moitié écrit
    with _lock:
        _cache["bundle"] = None  # force un rechargement au prochain accès


def load_active_bundle() -> dict | None:
    """Charge le modèle actif, avec un cache mémoire invalidé si le fichier a changé
    (utile si un entraînement vient d'être lancé dans un autre processus)."""
    path = active_model_path()
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    with _lock:
        if _cache["bundle"] is not None and _cache["mtime"] == mtime:
            return _cache["bundle"]
        bundle = joblib.load(path)
        _cache["bundle"] = bundle
        _cache["mtime"] = mtime
        return bundle


# --------------------------------------------------------------------------
# Modèle de prévision long terme (mensuel), indépendant du modèle 24 h
# --------------------------------------------------------------------------
_longterm_cache = {"bundle": None, "mtime": None}


def longterm_model_path():
    return settings.MODEL_DIR / "longterm_model.joblib"


def save_longterm(bundle: dict) -> None:
    path = longterm_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(path)
    with _lock:
        _longterm_cache["bundle"] = None


def load_longterm_bundle() -> dict | None:
    path = longterm_model_path()
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    with _lock:
        if _longterm_cache["bundle"] is not None and _longterm_cache["mtime"] == mtime:
            return _longterm_cache["bundle"]
        bundle = joblib.load(path)
        _longterm_cache.update(bundle=bundle, mtime=mtime)
        return bundle
