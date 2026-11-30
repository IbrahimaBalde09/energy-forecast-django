"""
Justification des prévisions long terme : chaque valeur est expliquée chiffre par chiffre.

Deux niveaux, comme pour l'explication du dashboard (`ai_explain.py`) :
  - TOUJOURS (gratuit, déterministe) : pour chaque mois prévu, la décomposition exacte
    (niveau + tendance + saison + écart récent) traduite en phrases, la comparaison au même
    mois mesuré, et la fiabilité observée au backtest à cet horizon ;
  - EN OPTION (payant, `USE_AI_EXPLANATION=true`) : une analyse rédigée par Claude à partir
    de ces mêmes chiffres, sans jamais en inventer. Repli silencieux sur le texte gratuit.
"""

from __future__ import annotations

import hashlib
from decimal import ROUND_HALF_UP, Decimal

from django.conf import settings
from django.core.cache import cache

from . import ai_explain
from . import longterm as lt

# Explication physique HABITUELLE d'un effet saisonnier positif / négatif, par énergie.
# Le signe et l'ampleur viennent toujours des données ; ces phrases n'en donnent que le sens.
SEASON_REASONS = {
    "consommation": (
        "le chauffage électrique et l'éclairage font monter la demande quand il fait froid et sombre",
        "sans besoin de chauffage, et avec les congés et le ralentissement industriel d'été, la demande recule",
    ),
    "nucleaire": (
        "les réacteurs sont mobilisés au maximum pendant la période de forte demande",
        "les arrêts pour maintenance et rechargement du combustible sont programmés aux mois de faible demande",
    ),
    "eolien": (
        "les vents sont en moyenne plus forts et plus réguliers à cette saison",
        "les vents sont en moyenne plus faibles à cette saison",
    ),
    "solaire": (
        "les journées sont longues et l'ensoleillement élevé",
        "les journées sont courtes et le soleil bas sur l'horizon",
    ),
    "hydraulique": (
        "les apports en eau (pluies, fonte des neiges) sont importants à cette période",
        "les débits des cours d'eau sont faibles à cette période (étiage)",
    ),
    "gaz": (
        "les centrales à gaz sont appelées pour couvrir les pointes de demande",
        "la demande est couverte en priorité par le nucléaire et les renouvelables",
    ),
    "bioenergies": (
        "la cogénération (production combinée de chaleur) est plus active à cette saison",
        "la cogénération est moins sollicitée à cette saison",
    ),
    "fioul": (
        "ce moyen de pointe est surtout appelé lors des pics de demande",
        "ce moyen de pointe n'est presque pas sollicité hors des pics de demande",
    ),
    "charbon": (
        "les dernières centrales sont surtout appelées lors des pics de demande",
        "les dernières centrales ne sont presque pas sollicitées hors des pics de demande",
    ),
}

# En dessous de cet écart au mois moyen, on ne donne pas de cause physique : ce serait sur-interpréter.
SEASON_NEUTRAL_PCT = 3.0

COMPONENT_LABELS = {
    "base": "Niveau de référence",
    "trend": "Tendance",
    "season": "Effet saisonnier",
    "recent": "Écart récent",
    "floor": "Plancher physique",
}

AI_SYSTEM_PROMPT = """Tu es analyste du système électrique français. On te fournit, pour UNE énergie,
des prévisions mensuelles issues d'un modèle statistique et leur décomposition EXACTE en
composantes (niveau de référence + tendance + effet saisonnier + écart récent = prévision),
ainsi que la fiabilité mesurée du modèle au backtest.

Rédige en français :
1. une ligne par mois prévu, qui commence par le mois (ex. « Janvier 2027 : »), donne la
   valeur et la justifie en une ou deux phrases à partir des composantes les plus fortes,
   en expliquant leur sens physique (chauffage, ensoleillement, maintenance, vent…) ;
2. puis un court paragraphe de synthèse : tendance de fond, comparaison à l'année de
   référence, et principaux facteurs qui pourraient faire sortir de la fourchette.
Utilise UNIQUEMENT les chiffres fournis, n'en invente aucun. Pas de titres markdown, pas de gras."""
AI_MAX_TOKENS = 1800
AI_CACHE_SECONDS = 24 * 3600


def _fmt(x: float, decimals: int = 0) -> str:
    """Format français, arrondi « au demi supérieur » comme `toLocaleString` côté navigateur :
    le texte et le tableau de l'interface affichent ainsi toujours le même chiffre."""
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{q:,.{decimals}f}".replace(",", " ").replace(".", ",")


def _signed(x: float, decimals: int = 0) -> str:
    return ("+" if x >= 0 else "−") + _fmt(abs(x), decimals)


def _period(fit: dict) -> str:
    return f"{lt.month_label(fit['train_start'])} – {lt.month_label(fit['train_end'])}"


# --------------------------------------------------------------------------
# Explication d'un point
# --------------------------------------------------------------------------
def component_details(energy: str, model: dict, point: dict) -> list[dict]:
    fit, target = model["fit"], point["month"]
    month_name = lt.MONTH_NAMES[target.month - 1]
    sp = lt.season_pct(fit, target.month)
    high, low = SEASON_REASONS.get(energy, ("", ""))
    tp = lt.trend_pct_per_year(fit)
    rp = lt.recent_pct(fit)
    h = point["horizon"]
    kept = lt.PHI_RECENT**h * 100
    details = {
        "base": (
            f"Valeur moyenne d'un mois sur la période d'apprentissage ({_period(fit)}), "
            f"saisons neutralisées, ramenée aux {lt.hours_in_month(target)} heures de {month_name}."
        ),
        "trend": (
            f"Évolution de fond de {_signed(tp, 1)} %/an mesurée sur la période d'apprentissage, "
            "prolongée en s'amortissant progressivement au-delà des dernières données."
            if fit["config"].trend
            else "Aucune tendance retenue : le backtest était meilleur sans."
        ),
        "season": (
            f"{month_name.capitalize()} est en moyenne {_fmt(abs(sp), 1)} % "
            f"{'au-dessus' if sp >= 0 else 'en dessous'} d'un mois moyen : {high if sp >= 0 else low}."
            if abs(sp) >= SEASON_NEUTRAL_PCT
            else f"{month_name.capitalize()} est proche d'un mois moyen ({_signed(sp, 1)} %) : "
            "pas d'effet saisonnier marqué pour cette énergie à cette période."
        ),
        "recent": (
            f"Les {lt.RECENT_MONTHS} derniers mois mesurés étaient {_fmt(abs(rp), 1)} % "
            f"{'au-dessus' if rp >= 0 else 'en dessous'} de ce que le modèle attendait ; "
            f"cet écart est supposé se résorber (il en reste {_fmt(kept)} % à {h} mois)."
            if fit["config"].recent
            else "Non utilisé pour cette énergie : le backtest était meilleur sans."
        ),
        "floor": "Le modèle extrapolait une valeur négative, impossible physiquement : elle est ramenée à zéro.",
    }
    return [
        {"key": k, "label": COMPONENT_LABELS[k], "gwh": round(v, 1), "detail": details[k]}
        for k, v in point["parts_gwh"].items()
        if k in ("base", "season") or abs(v) >= 0.05
    ]


def reliability(model: dict, h: int) -> dict | None:
    bt = model["backtest"]
    if bt is None:
        return None
    bucket = next((f"{a}-{b}" for a, b in lt.HORIZON_BUCKETS if a <= h <= b), None)
    wape = bt["wape_by_horizon"].get(bucket) if bucket else None
    return {
        "horizon_months": h,
        "wape_pct": round(wape if wape is not None else bt["wape"], 2),
        "naive_wape_pct": None if bt["naive_wape"] is None else round(bt["naive_wape"], 2),
        "beyond_backtest": h > lt.BACKTEST_HORIZON,
    }


def justify_point(energy: str, model: dict, point: dict, components: list[dict], rel: dict | None) -> str:
    label = lt.ENERGY_LABELS[energy]
    month = lt.month_label(point["month"])
    s = [
        f"{label} en {month} : {_fmt(point['gwh'])} GWh prévus "
        f"(fourchette à 80 % : {_fmt(point['gwh_lower'])} à {_fmt(point['gwh_upper'])} GWh)."
    ]
    by_key = {c["key"]: c for c in components}
    calc = [f"un niveau de référence de {_fmt(by_key['base']['gwh'])} GWh"]
    if "trend" in by_key:
        calc.append(f"{_signed(by_key['trend']['gwh'])} GWh de tendance de fond")
    calc.append(f"{_signed(by_key['season']['gwh'])} GWh d'effet saisonnier")
    if "recent" in by_key:
        calc.append(f"{_signed(by_key['recent']['gwh'])} GWh d'écart récent")
    if "floor" in by_key:
        calc.append(f"{_signed(by_key['floor']['gwh'])} GWh de plancher physique")
    s.append("Ce chiffre se décompose en " + ", ".join(calc[:-1]) + " et " + calc[-1] + ".")
    s.append(by_key["season"]["detail"])
    if "trend" in by_key and abs(by_key["trend"]["gwh"]) >= 0.02 * max(point["gwh"], 1):
        s.append(by_key["trend"]["detail"])
    if point["reference"]:
        ref = point["reference"]
        delta = (point["gwh"] - ref["gwh"]) / ref["gwh"] * 100 if ref["gwh"] else None
        s.append(
            f"Pour comparaison, {lt.month_label(ref['month'])} a mesuré {_fmt(ref['gwh'])} GWh"
            + (f" ({_signed(delta, 1)} %)." if delta is not None else ".")
        )
    if rel is not None:
        txt = (
            f"Fiabilité : au backtest, à cet horizon ({rel['horizon_months']} mois), l'erreur moyenne du modèle "
            f"était de {_fmt(rel['wape_pct'], 1)} %"
        )
        if rel["naive_wape_pct"] is not None:
            txt += f", contre {_fmt(rel['naive_wape_pct'], 1)} % pour la méthode naïve « même mois l'an dernier »"
        txt += "."
        if rel["beyond_backtest"]:
            txt += " Au-delà de 12 mois, la fourchette a été élargie car cet horizon n'a pas pu être testé."
        s.append(txt)
    s.append("Hypothèse : météo conforme aux normales saisonnières.")
    return " ".join(s)


# --------------------------------------------------------------------------
# Synthèse par énergie et charge utile complète
# --------------------------------------------------------------------------
def summarize_period(energy: str, model: dict, points: list[dict], year: int | None) -> dict:
    total = sum(p["gwh"] for p in points)
    lower = sum(p["gwh"] if p["observed"] else p["gwh_lower"] for p in points)
    upper = sum(p["gwh"] if p["observed"] else p["gwh_upper"] for p in points)
    observed = sum(p["observed"] for p in points)
    predicted = [p for p in points if not p["observed"]]
    trend_sum = sum(p["parts_gwh"]["trend"] for p in predicted)
    recent_sum = sum(p["parts_gwh"]["recent"] for p in predicted)
    label = lt.ENERGY_LABELS[energy]
    period = f"l'année {year}" if year else f"les {len(points)} prochains mois"

    s = [
        f"{label} sur {period} : {_fmt(total / 1000, 1)} TWh "
        f"(fourchette prudente : {_fmt(lower / 1000, 1)} à {_fmt(upper / 1000, 1)} TWh)."
    ]
    if observed:
        s.append(f"{observed} mois sont déjà mesurés, {len(predicted)} sont prévus.")
    ref = lt.last_full_year_total(model["history"])
    ref_payload = None
    if year and ref and ref[0] != year:
        delta = (total - ref[1]) / ref[1] * 100 if ref[1] else 0.0
        s.append(f"C'est {_signed(delta, 1)} % par rapport à {ref[0]} ({_fmt(ref[1] / 1000, 1)} TWh mesurés).")
        ref_payload = {"year": ref[0], "twh": round(ref[1] / 1000, 2), "delta_pct": round(delta, 2)}
    if predicted:
        drivers = [f"la tendance de fond pèse {_signed(trend_sum)} GWh cumulés"]
        if abs(recent_sum) >= 1:
            drivers.append(f"l'écart récent {_signed(recent_sum)} GWh")
        sentence = "Sur les mois prévus, " + " et ".join(drivers)
        if len(predicted) == 12:
            sentence += " ; les effets saisonniers, eux, se compensent sur une année complète"
        s.append(sentence + ".")
    s.append(
        "La fourchette annuelle additionne les bornes mensuelles : "
        "elle suppose que les écarts vont tous dans le même sens."
    )
    return {
        "total_twh": round(total / 1000, 3),
        "lower_twh": round(lower / 1000, 3),
        "upper_twh": round(upper / 1000, 3),
        "observed_months": observed,
        "reference_year": ref_payload,
        "text": " ".join(s),
    }


def build_forecast_payload(
    bundle: dict, energies: list[str], *, months: int | None = None, year: int | None = None
) -> dict:
    targets = lt.target_months(bundle, months=months, year=year)
    out = {}
    for energy in energies:
        model = bundle["energies"].get(energy)
        if model is None:
            continue
        points = lt.forecast_energy(model, targets)
        serialized = []
        for p in points:
            item = {
                "month": p["month"].strftime("%Y-%m"),
                "label": lt.month_label(p["month"]),
                "observed": p["observed"],
            }
            if p["observed"]:
                item.update({"gwh": round(p["gwh"], 1), "justification": "Valeur mesurée par RTE (pas une prévision)."})
            else:
                # arrondi unique à 0,1 GWh, AVANT de rédiger : chiffres du texte == chiffres affichés
                for k in ("gwh", "gwh_lower", "gwh_upper"):
                    p[k] = round(p[k], 1)
                p["parts_gwh"] = {k: round(v, 1) for k, v in p["parts_gwh"].items()}
                comps = component_details(energy, model, p)
                rel = reliability(model, p["horizon"])
                item.update(
                    {
                        "gwh": round(p["gwh"], 1),
                        "gwh_lower": round(p["gwh_lower"], 1),
                        "gwh_upper": round(p["gwh_upper"], 1),
                        "horizon_months": p["horizon"],
                        "components": comps,
                        "reference": (
                            None
                            if p["reference"] is None
                            else {
                                "month": p["reference"]["month"].strftime("%Y-%m"),
                                "gwh": round(p["reference"]["gwh"], 1),
                            }
                        ),
                        "reliability": rel,
                        "justification": justify_point(energy, model, p, comps, rel),
                    }
                )
            serialized.append(item)
        history = model["history"]
        recent = history[history.index >= lt.add_months(history.index.max(), -35)]
        out[energy] = {
            "label": lt.ENERGY_LABELS[energy],
            "method": model["config_text"],
            "backtest": model["backtest"],
            "points": serialized,
            "summary": summarize_period(energy, model, points, year),
            "history": [
                {"month": ts.strftime("%Y-%m"), "gwh": round(lt.mw_to_gwh(v, ts), 1)} for ts, v in recent.items()
            ],
        }
    return {
        "mode": "year" if year else "months",
        "year": year,
        "months": len(targets),
        "history_end": bundle["history_end"].strftime("%Y-%m"),
        "unit": "GWh",
        "energies": out,
    }


# --------------------------------------------------------------------------
# Analyse rédigée par Claude (optionnelle)
# --------------------------------------------------------------------------
def build_ai_prompt(energy_payload: dict) -> str:
    lines = [f"Énergie : {energy_payload['label']}", f"Méthode : {energy_payload['method']}"]
    bt = energy_payload["backtest"]
    if bt:
        naive = "n/d" if bt["naive_wape"] is None else f"{bt['naive_wape']:.1f} %"
        lines.append(f"Backtest : erreur moyenne {bt['wape']:.1f} % (méthode naïve : {naive})")
    for p in energy_payload["points"]:
        if p["observed"]:
            lines.append(f"- {p['label']} : {p['gwh']:.0f} GWh MESURÉS")
            continue
        comps = ", ".join(f"{c['label']} {c['gwh']:+.0f} GWh" for c in p["components"])
        ref = (
            f" ; même mois mesuré ({p['reference']['month']}) : {p['reference']['gwh']:.0f} GWh"
            if p["reference"]
            else ""
        )
        lines.append(f"- {p['label']} : {p['gwh']:.0f} GWh [{p['gwh_lower']:.0f}–{p['gwh_upper']:.0f}] = {comps}{ref}")
        lines.append(f"  contexte saisonnier : {next(c['detail'] for c in p['components'] if c['key'] == 'season')}")
    lines.append(f"Synthèse chiffrée : {energy_payload['summary']['text']}")
    return "\n".join(lines)


def generate_ai_analysis(energy_payload: dict) -> tuple[str, str]:
    """(texte, mode). Mode « ai » si Claude est activé et répond, sinon « template »."""
    if getattr(settings, "USE_AI_EXPLANATION", False) and getattr(settings, "ANTHROPIC_API_KEY", ""):
        prompt = build_ai_prompt(energy_payload)
        key = "longterm-ai-" + hashlib.sha256(prompt.encode()).hexdigest()
        cached = cache.get(key)
        if cached:
            return cached, "ai"
        try:
            text = ai_explain.explain(prompt, system=AI_SYSTEM_PROMPT, max_tokens=AI_MAX_TOKENS)
            cache.set(key, text, AI_CACHE_SECONDS)
            return text, "ai"
        except ai_explain.ExplainError:
            pass
    lines = [p["justification"] for p in energy_payload["points"] if not p["observed"]]
    lines.append(energy_payload["summary"]["text"])
    return "\n\n".join(lines), "template"
