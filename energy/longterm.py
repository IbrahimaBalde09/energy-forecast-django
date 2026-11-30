"""
Prévision MENSUELLE (mois à venir ou année entière) de chaque énergie, avec explication exacte.

Pourquoi pas le gradient boosting du modèle 24 h ? Pour un horizon de plusieurs mois, les
lags d'hier n'existent plus et l'historique mensuel ne compte que ~150 points : un modèle
d'arbres extrapolerait mal (il ne sait pas prolonger une tendance) et serait dur à justifier.
On utilise ici une DÉCOMPOSITION STRUCTURELLE, estimée par moindres carrés :

    prévision = niveau de référence + tendance + effet saisonnier du mois + écart récent

  - forme additive : les termes s'additionnent en MW ;
  - forme multiplicative : ils s'appliquent en % (log-linéaire), adaptée quand l'amplitude
    saisonnière grandit avec le niveau (ex. solaire : un parc qui double produit deux fois
    plus en juillet ET en janvier).

Chaque prévision est EXACTEMENT la somme de ses composantes (vérifié par les tests), ce qui
permet de justifier chaque valeur chiffre par chiffre — même principe que `base_value + SHAP`
pour le modèle 24 h (voir `explainability.py`).

Le choix de la variante (forme, fenêtre d'apprentissage, tendance, écart récent) est fait
POUR CHAQUE ÉNERGIE par un backtest glissant (on se replace à plusieurs dates passées et on
prévoit les 12 mois suivants sans les voir), jamais sur l'erreur d'apprentissage. Le résultat
est toujours comparé à une référence naïve (« même mois de l'année précédente »).

Hypothèse assumée : climat NORMAL. Les températures futures étant inconnues à plusieurs mois,
l'effet saisonnier appris correspond à un mois « moyen » ; un hiver très froid sortira de la
fourchette basse/haute. C'est dit explicitement dans chaque justification.
"""

from __future__ import annotations

import calendar
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .monthly_data import ENERGY_FIELDS

ENERGY_LABELS = {
    "consommation": "Consommation totale",
    "nucleaire": "Nucléaire",
    "eolien": "Éolien",
    "solaire": "Solaire",
    "hydraulique": "Hydraulique",
    "gaz": "Gaz",
    "bioenergies": "Bioénergies",
    "fioul": "Fioul",
    "charbon": "Charbon",
}

MONTH_NAMES = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]

PHI_TREND = 0.985  # amortissement mensuel de la tendance au-delà des données (asymptote ≈ 5,5 ans)
PHI_RECENT = 0.80  # part de l'écart récent conservée chaque mois supplémentaire
RECENT_MONTHS = 6  # fenêtre de calcul de l'écart récent
MIN_TRAIN_MONTHS = 24  # 2 ans minimum pour estimer 12 effets saisonniers
BACKTEST_HORIZON = 12
BACKTEST_ORIGINS = 8
BACKTEST_STEP = 3
MAX_YEARS_AHEAD = 10
DEFAULT_REL_BAND = (-0.10, 0.10)  # fourchette par défaut si le backtest est impossible
HORIZON_BUCKETS = [(1, 3), (4, 6), (7, 12)]


@dataclass(frozen=True)
class Config:
    form: str  # "add" | "mult"
    window_years: int | None  # None = tout l'historique
    trend: bool
    recent: bool

    @property
    def complexity(self) -> int:
        return int(self.trend) + int(self.recent) + (self.form == "mult") + (self.window_years is not None)

    def describe(self) -> str:
        parts = ["modèle multiplicatif (effets en %)" if self.form == "mult" else "modèle additif (effets en MW)"]
        parts.append(
            f"appris sur les {self.window_years} dernières années"
            if self.window_years
            else "appris sur tout l'historique"
        )
        parts.append("avec tendance amortie" if self.trend else "sans tendance")
        if self.recent:
            parts.append("corrigé de l'écart récent")
        return ", ".join(parts)


CANDIDATES = [
    Config(form, window, trend, recent)
    for form in ("add", "mult")
    for window in (3, 5, None)
    for trend in (True, False)
    for recent in (True, False)
]
FALLBACK_CONFIG = Config("add", None, True, False)


# --------------------------------------------------------------------------
# Outils calendaires
# --------------------------------------------------------------------------
def month_number(ts: pd.Timestamp) -> int:
    """Index entier de mois (continu entre les années), pour mesurer des écarts en mois."""
    return ts.year * 12 + ts.month - 1


def hours_in_month(ts: pd.Timestamp) -> int:
    return calendar.monthrange(ts.year, ts.month)[1] * 24


def mw_to_gwh(mw: float, ts: pd.Timestamp) -> float:
    return mw * hours_in_month(ts) / 1000


def month_label(ts: pd.Timestamp) -> str:
    return f"{MONTH_NAMES[ts.month - 1]} {ts.year}"


def add_months(ts: pd.Timestamp, n: int) -> pd.Timestamp:
    return (ts + pd.DateOffset(months=n)).normalize().replace(day=1)


# --------------------------------------------------------------------------
# Ajustement d'une série
# --------------------------------------------------------------------------
def _design(months: pd.DatetimeIndex, t_mean: float, trend: bool) -> np.ndarray:
    """Constante, [tendance centrée], 11 colonnes saisonnières en codage « effet »
    (décembre = -1 partout) : les 12 effets saisonniers somment à zéro, donc la constante
    est bien le niveau moyen annuel, sans saison — c'est ce qui la rend interprétable."""
    t = np.array([month_number(m) for m in months], dtype=float)
    cols = [np.ones(len(months))]
    if trend:
        cols.append(t - t_mean)
    m = months.month.to_numpy()
    for k in range(1, 12):
        cols.append(np.where(m == k, 1.0, np.where(m == 12, -1.0, 0.0)))
    return np.column_stack(cols)


def fit_series(s: pd.Series, cfg: Config) -> dict:
    s = s.dropna().sort_index()
    if cfg.window_years:
        s = s[s.index > add_months(s.index.max(), -12 * cfg.window_years)]
    if len(s) < MIN_TRAIN_MONTHS:
        raise ValueError(f"{len(s)} mois disponibles, {MIN_TRAIN_MONTHS} requis")
    if s.index.month.nunique() < 12:
        raise ValueError("Les 12 mois de l'année doivent être représentés")
    if cfg.form == "mult" and (s <= 0).any():
        raise ValueError("Forme multiplicative impossible : valeurs nulles ou négatives")

    t = np.array([month_number(m) for m in s.index], dtype=float)
    t_mean = float(t.mean())
    y = np.log(s.to_numpy()) if cfg.form == "mult" else s.to_numpy()
    X = _design(s.index, t_mean, cfg.trend)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)

    k = 2 if cfg.trend else 1
    season = np.zeros(12)
    season[:11] = coef[k : k + 11]
    season[11] = -season[:11].sum()
    residuals = y - X @ coef
    recent = float(residuals[-RECENT_MONTHS:].mean()) if cfg.recent else 0.0

    return {
        "config": cfg,
        "b0": float(coef[0]),
        "slope": float(coef[1]) if cfg.trend else 0.0,
        "season": season,
        "t_mean": t_mean,
        "t_last": int(t.max()),
        "recent": recent,
        "train_start": s.index.min(),
        "train_end": s.index.max(),
        "n_train": len(s),
    }


def damped_steps(h: int) -> float:
    """Somme de PHI^k pour k=1..h : nombre de mois « effectifs » de tendance au-delà des données."""
    if h <= 0:
        return 0.0
    return PHI_TREND * (1 - PHI_TREND**h) / (1 - PHI_TREND)


def predict_components(fit: dict, target: pd.Timestamp) -> dict:
    """Prévision (MW moyens) décomposée. Garantie : somme des composantes == prévision."""
    cfg = fit["config"]
    h = month_number(target) - fit["t_last"]
    tc = (fit["t_last"] - fit["t_mean"]) + damped_steps(h) if h > 0 else month_number(target) - fit["t_mean"]
    trend_term = fit["slope"] * tc
    season_term = float(fit["season"][target.month - 1])
    recent_term = fit["recent"] * PHI_RECENT**h if h > 0 else 0.0

    if cfg.form == "add":
        base = fit["b0"]
        parts = {"base": base, "trend": trend_term, "season": season_term, "recent": recent_term}
    else:
        base = float(np.exp(fit["b0"]))
        after_trend = base * np.exp(trend_term)
        after_season = after_trend * np.exp(season_term)
        final = after_season * np.exp(recent_term)
        parts = {
            "base": base,
            "trend": float(after_trend - base),
            "season": float(after_season - after_trend),
            "recent": float(final - after_season),
        }
    total = sum(parts.values())
    parts["floor"] = -total if total < 0 else 0.0  # une production ne peut pas être négative
    return {"horizon": h, "mw": total + parts["floor"], "parts_mw": parts}


def trend_pct_per_year(fit: dict) -> float:
    if fit["config"].form == "mult":
        return float(np.expm1(fit["slope"] * 12) * 100)
    return float(fit["slope"] * 12 / fit["b0"] * 100) if fit["b0"] else 0.0


def season_pct(fit: dict, month: int) -> float:
    s = fit["season"][month - 1]
    if fit["config"].form == "mult":
        return float(np.expm1(s) * 100)
    return float(s / fit["b0"] * 100) if fit["b0"] else 0.0


def recent_pct(fit: dict) -> float:
    if fit["config"].form == "mult":
        return float(np.expm1(fit["recent"]) * 100)
    return float(fit["recent"] / fit["b0"] * 100) if fit["b0"] else 0.0


# --------------------------------------------------------------------------
# Backtest et sélection
# --------------------------------------------------------------------------
def _scale(pred: float, level: float) -> float:
    """Dénominateur des erreurs relatives, protégé pour les séries proches de zéro (charbon, fioul)."""
    return max(abs(pred), 0.1 * level, 1e-9)


def backtest_series(s: pd.Series, cfg: Config) -> dict | None:
    """Rejoue la prévision depuis BACKTEST_ORIGINS dates passées, 12 mois à chaque fois.
    Renvoie None si l'historique est trop court ou la variante inapplicable."""
    s = s.dropna().sort_index()
    n = len(s)
    level = float(s.iloc[-12:].abs().mean()) if n else 0.0
    rows = []
    for i in range(BACKTEST_ORIGINS):
        p = n - BACKTEST_STEP * (i + 1)
        if p < MIN_TRAIN_MONTHS:
            break
        train, test = s.iloc[:p], s.iloc[p : p + BACKTEST_HORIZON]
        try:
            fit = fit_series(train, cfg)
        except ValueError:
            return None
        for target, actual in test.items():
            pred = predict_components(fit, target)["mw"]
            ref_month = add_months(target, -12)
            naive = train.get(ref_month, np.nan)
            rows.append((pred, actual, naive, month_number(target) - fit["t_last"]))
    if len(rows) < 12:
        return None
    pred, actual, naive, h = (np.array(c, dtype=float) for c in zip(*rows, strict=True))
    abs_sum = np.abs(actual).sum() or 1e-9
    ok = ~np.isnan(naive)
    rel = (actual - pred) / np.array([_scale(p, level) for p in pred])
    return {
        "wape": float(np.abs(actual - pred).sum() / abs_sum * 100),
        "naive_wape": (
            float(np.abs(actual[ok] - naive[ok]).sum() / (np.abs(actual[ok]).sum() or 1e-9) * 100) if ok.any() else None
        ),
        "n_points": len(rows),
        "rel_errors": rel,
        "horizons": h.astype(int),
        "abs_errors": np.abs(actual - pred),
        "actuals": np.abs(actual),
        "level": level,
    }


def _bands(bt: dict | None) -> dict:
    """Quantiles 10 %/90 % des erreurs relatives par tranche d'horizon (intervalle à 80 %)."""
    if bt is None:
        return {f"{a}-{b}": DEFAULT_REL_BAND for a, b in HORIZON_BUCKETS}
    pooled = (float(np.quantile(bt["rel_errors"], 0.10)), float(np.quantile(bt["rel_errors"], 0.90)))
    bands = {}
    for a, b in HORIZON_BUCKETS:
        mask = (bt["horizons"] >= a) & (bt["horizons"] <= b)
        sel = bt["rel_errors"][mask]
        bands[f"{a}-{b}"] = (float(np.quantile(sel, 0.10)), float(np.quantile(sel, 0.90))) if len(sel) >= 5 else pooled
    return bands


def _wape_by_bucket(bt: dict | None) -> dict:
    if bt is None:
        return {}
    out = {}
    for a, b in HORIZON_BUCKETS:
        mask = (bt["horizons"] >= a) & (bt["horizons"] <= b)
        if mask.any():
            out[f"{a}-{b}"] = float(bt["abs_errors"][mask].sum() / (bt["actuals"][mask].sum() or 1e-9) * 100)
    return out


def band_for_horizon(bands: dict, h: int) -> tuple[float, float]:
    """Au-delà de 12 mois (jamais observé au backtest), on élargit la dernière tranche en √(h/12) :
    hypothèse classique d'erreurs qui s'accumulent comme une marche aléatoire."""
    for a, b in HORIZON_BUCKETS:
        if a <= h <= b:
            return bands[f"{a}-{b}"]
    lo, hi = bands["7-12"]
    k = float(np.sqrt(max(h, 12) / 12))
    return lo * k, hi * k


def train_energy(s: pd.Series) -> dict:
    s = s.dropna().sort_index()
    scored = []
    for cfg in CANDIDATES:
        bt = backtest_series(s, cfg)
        if bt is not None:
            scored.append((round(bt["wape"], 2), cfg.complexity, cfg, bt))
    scored.sort(key=lambda x: (x[0], x[1]))  # à erreur égale, la variante la plus simple
    # Le backtest s'arrête quelques mois avant la fin : une variante peut y gagner puis être
    # inapplicable sur l'historique complet (ex. charbon tombé à 0 MW ces derniers mois, ce qui
    # interdit la forme multiplicative). On garde alors la meilleure variante applicable.
    cfg, bt, fit = FALLBACK_CONFIG, None, None
    for _, _, candidate, candidate_bt in scored:
        try:
            fit = fit_series(s, candidate)
        except ValueError:
            continue
        cfg, bt = candidate, candidate_bt
        break
    if fit is None:
        fit = fit_series(s, cfg)
    return {
        "fit": fit,
        "config": asdict(cfg),
        "config_text": cfg.describe(),
        "backtest": (
            None
            if bt is None
            else {
                "wape": bt["wape"],
                "naive_wape": bt["naive_wape"],
                "n_points": bt["n_points"],
                "wape_by_horizon": _wape_by_bucket(bt),
            }
        ),
        "candidates_tested": len(scored),
        "bands": _bands(bt),
        "history": s,
    }


def train_bundle(df: pd.DataFrame, on_progress=None) -> dict:
    """Entraîne un modèle par énergie disponible. `df` : MW moyens, index = 1er du mois."""
    energies = {}
    skipped = {}
    for energy in ENERGY_FIELDS:
        if energy not in df.columns:
            continue
        s = df[energy].dropna()
        try:
            energies[energy] = train_energy(s)
        except ValueError as exc:
            skipped[energy] = str(exc)
        if on_progress is not None:
            on_progress(energy, energies.get(energy), skipped.get(energy))
    if not energies:
        raise ValueError("Aucune énergie n'a assez d'historique mensuel (24 mois minimum)")
    return {
        "energies": energies,
        "skipped": skipped,
        "history_start": df.dropna(how="all").index.min(),
        "history_end": df.dropna(how="all").index.max(),
    }


def metrics_summary(bundle: dict) -> dict:
    """Résumé JSON-sérialisable (stocké dans LongTermModelRun et affiché dans l'interface)."""
    return {
        e: {
            "label": ENERGY_LABELS[e],
            "config": m["config_text"],
            "wape": None if m["backtest"] is None else round(m["backtest"]["wape"], 2),
            "naive_wape": (
                None
                if m["backtest"] is None or m["backtest"]["naive_wape"] is None
                else round(m["backtest"]["naive_wape"], 2)
            ),
            "wape_by_horizon": (
                {} if m["backtest"] is None else {k: round(v, 2) for k, v in m["backtest"]["wape_by_horizon"].items()}
            ),
            "trend_pct_per_year": round(trend_pct_per_year(m["fit"]), 2),
            "history_months": len(m["history"]),
        }
        for e, m in bundle["energies"].items()
    }


# --------------------------------------------------------------------------
# Prévision
# --------------------------------------------------------------------------
def target_months(bundle: dict, *, months: int | None = None, year: int | None = None) -> list[pd.Timestamp]:
    end = pd.Timestamp(bundle["history_end"])
    if year is not None:
        first_year = pd.Timestamp(bundle["history_start"]).year
        if not first_year <= year <= end.year + MAX_YEARS_AHEAD:
            raise ValueError(f"L'année doit être comprise entre {first_year} et {end.year + MAX_YEARS_AHEAD}")
        return [pd.Timestamp(year=year, month=m, day=1) for m in range(1, 13)]
    if months is None or not 1 <= months <= 12 * MAX_YEARS_AHEAD:
        raise ValueError(f"Le nombre de mois doit être compris entre 1 et {12 * MAX_YEARS_AHEAD}")
    return [add_months(end, k) for k in range(1, months + 1)]


def forecast_energy(model: dict, months: list[pd.Timestamp]) -> list[dict]:
    """Un point par mois : valeur MESURÉE si le mois est connu, sinon prévision décomposée."""
    fit, history = model["fit"], model["history"]
    points = []
    for target in months:
        if target in history.index:
            mw = float(history[target])
            points.append({"month": target, "observed": True, "gwh": mw_to_gwh(mw, target), "mw": mw})
            continue
        comp = predict_components(fit, target)
        h = comp["horizon"]
        lo_rel, hi_rel = band_for_horizon(model["bands"], max(h, 1))
        scale = _scale(comp["mw"], float(history.iloc[-12:].abs().mean()))
        lo_mw, hi_mw = max(0.0, comp["mw"] + lo_rel * scale), comp["mw"] + hi_rel * scale
        ref_month = _reference_month(history, target)
        points.append(
            {
                "month": target,
                "observed": False,
                "horizon": h,
                "mw": comp["mw"],
                "gwh": mw_to_gwh(comp["mw"], target),
                "gwh_lower": mw_to_gwh(lo_mw, target),
                "gwh_upper": mw_to_gwh(hi_mw, target),
                "parts_gwh": {k: mw_to_gwh(v, target) for k, v in comp["parts_mw"].items()},
                "reference": (
                    None
                    if ref_month is None
                    else {"month": ref_month, "gwh": mw_to_gwh(float(history[ref_month]), ref_month)}
                ),
            }
        )
    return points


def _reference_month(history: pd.Series, target: pd.Timestamp) -> pd.Timestamp | None:
    """Le même mois calendaire de la dernière année mesurée (base de comparaison concrète)."""
    same = history[history.index.month == target.month]
    same = same[same.index < target]
    return same.index.max() if len(same) else None


def last_full_year_total(history: pd.Series) -> tuple[int, float] | None:
    """(année, GWh) de la dernière année civile mesurée en entier."""
    years = history.groupby(history.index.year).count()
    full = years[years == 12]
    if full.empty:
        return None
    y = int(full.index.max())
    s = history[history.index.year == y]
    return y, float(sum(mw_to_gwh(v, ts) for ts, v in s.items()))
