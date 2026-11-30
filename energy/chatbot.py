"""
Assistant conversationnel du site : répond aux questions sur la consommation, les prévisions
(24 h et long terme), la fiabilité des modèles et le fonctionnement du projet.

Deux modes, comme les autres fonctionnalités IA du projet :
  - "ai" (si USE_AI_CHATBOT=true et ANTHROPIC_API_KEY définie) : Claude répond en appelant
    lui-même les outils de energy/chatbot_tools.py (SDK officiel `anthropic`, tool runner) ;
  - "template" (par défaut, gratuit, sans réseau) : des règles détectent l'intention de la
    question (énergie, année, horizon…) et appellent directement le bon outil.
Si l'appel à Claude échoue (quota, clé invalide, réseau…), repli silencieux sur le mode gratuit.
Dans les deux modes, chaque chiffre vient des données du site : rien n'est inventé.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from datetime import date

from django.conf import settings
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from . import chatbot_tools as tools
from . import longterm as lt

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000
MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHARS = 4000
MAX_TOOL_ITERATIONS = 6
AI_TIMEOUT_SECONDS = 90

SYSTEM_PROMPT = """Tu es l'assistant du site « Prévision énergétique », une application qui prévoit la
consommation électrique française et la production de chaque filière (données RTE éCO2mix).

Ton rôle : répondre aux questions des visiteurs sur les données, les prévisions et le fonctionnement
du projet, et EXPLIQUER les chiffres (d'où ils viennent, pourquoi ils ont cette valeur, quelle
confiance leur accorder).

Règles :
- Tout chiffre que tu donnes doit provenir d'un outil appelé pendant cette conversation. Si aucun outil
  ne fournit l'information, dis-le simplement au lieu d'estimer.
- Pour une prévision, explique ce qui la construit (saisonnalité, tendance, écart récent, ou les
  contributions SHAP pour le 24 h) et donne sa fourchette et la fiabilité mesurée du modèle.
- Distingue toujours une valeur MESURÉE d'une valeur PRÉVUE.
- Réponds en français, de façon concise et claire : quelques phrases, ou une courte liste si la
  réponse comporte plusieurs chiffres. Utilise **gras** pour les chiffres clés. Pas de tableau ni de titre.
- Unités : MW pour une puissance instantanée, GWh par mois et TWh par an pour une énergie.
- Si la question sort du sujet (énergie, électricité, ce projet), réponds poliment que tu es
  spécialisé dans ce site et propose une question à laquelle tu peux répondre."""


# --------------------------------------------------------------------------
# Outils exposés à Claude (mêmes fonctions que le mode gratuit)
# --------------------------------------------------------------------------
def _as_json(func, *args, **kwargs) -> str:
    """Exécute un outil et renvoie du JSON ; une erreur métier devient un message lisible par Claude."""
    try:
        return json.dumps(func(*args, **kwargs), ensure_ascii=False)
    except tools.ToolError as exc:
        return json.dumps({"erreur": str(exc)}, ensure_ascii=False)


def _claude_tools():
    from anthropic import beta_tool

    @beta_tool
    def situation_actuelle() -> str:
        """Situation en temps réel : dernière consommation mesurée (MW), température nationale, mix de
        production par filière, fraîcheur des données et précision récente de la prévision 24 h
        comparée à la prévision officielle de RTE. Contient aussi la date du jour."""
        return _as_json(tools.current_situation)

    @beta_tool
    def prevision_24h() -> str:
        """Prévision de la consommation nationale pour les prochaines 24 h : prochaine valeur, pic,
        creux, valeurs horaires, et explication SHAP de la prochaine valeur (contribution de chaque
        variable en MW : heure, jour, consommation passée, température...)."""
        return _as_json(tools.forecast_24h)

    @beta_tool
    def prevision_long_terme(energie: str, mois: int | None = None, annee: int | None = None) -> str:
        """Prévision mensuelle d'une énergie pour les N prochains mois OU pour une année donnée, avec
        pour chaque mois la valeur (GWh), la fourchette à 80 %, et une justification chiffrée
        (niveau, tendance, effet saisonnier, écart récent, comparaison au même mois mesuré, fiabilité).

        Args:
            energie: Clé de l'énergie, parmi : consommation, nucleaire, eolien, solaire, hydraulique, gaz,
                bioenergies, fioul, charbon.
            mois: Nombre de prochains mois à prévoir (1 à 36). Ignoré si `annee` est fourni.
            annee: Année civile à prévoir (ex. 2028). Les mois déjà mesurés de cette année sont signalés.
        """
        return _as_json(tools.longterm_forecast, energie, months=mois, year=annee)

    @beta_tool
    def historique_mensuel(energie: str, annee: int) -> str:
        """Valeurs MESURÉES (et non prévues) d'une énergie pour une année passée, mois par mois (GWh),
        avec le total annuel (TWh). Historique disponible depuis 2012.

        Args:
            energie: Clé de l'énergie, parmi : consommation, nucleaire, eolien, solaire, hydraulique, gaz,
                bioenergies, fioul, charbon.
            annee: Année civile (ex. 2023).
        """
        return _as_json(tools.monthly_history, energie, annee)

    @beta_tool
    def performance_modeles() -> str:
        """Fiabilité mesurée des modèles : MAPE au backtest du modèle 24 h (comparée à la prévision
        officielle de RTE et à une méthode naïve) et erreur au backtest du modèle long terme pour chaque
        énergie, avec la méthode retenue et la tendance annuelle."""
        return _as_json(tools.model_performance)

    @beta_tool
    def documentation_projet(sujet: str) -> str:
        """Documentation du projet sur un sujet : projet (vue d'ensemble), donnees (sources), modele_24h,
        shap (explicabilité), modele_long_terme, fiabilite (comment l'erreur est mesurée), limites,
        utilisation (pages et API du site).

        Args:
            sujet: Un des sujets : projet, donnees, modele_24h, shap, modele_long_terme, fiabilite, limites,
                utilisation.
        """
        return _as_json(tools.documentation, sujet)

    return [
        situation_actuelle,
        prevision_24h,
        prevision_long_terme,
        historique_mensuel,
        performance_modeles,
        documentation_projet,
    ]


def ai_enabled() -> bool:
    return bool(getattr(settings, "USE_AI_CHATBOT", False) and getattr(settings, "ANTHROPIC_API_KEY", ""))


def answer_with_claude(question: str, history: list[dict]) -> tuple[str, list[str]]:
    """Réponse rédigée par Claude, qui appelle les outils dont il a besoin. Lève une exception en
    cas d'échec (l'appelant replie alors sur le mode gratuit)."""
    import anthropic

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY, timeout=AI_TIMEOUT_SECONDS)
    runner = client.beta.messages.tool_runner(
        model=settings.CHATBOT_MODEL,
        max_tokens=16000,
        max_iterations=MAX_TOOL_ITERATIONS,
        # Consigne stable mise en cache ; la date (qui change chaque jour) vient après le point de cache.
        system=[
            {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": f"Date du jour : {date.today():%d/%m/%Y}."},
        ],
        tools=_claude_tools(),
        messages=[*history, {"role": "user", "content": question}],
        output_config={"effort": settings.CHATBOT_EFFORT},
        # Si le modèle décline une demande, l'API la relance automatiquement sur un modèle de repli.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    used_tools: list[str] = []
    final = None
    for message in runner:
        final = message
        used_tools += [b.name for b in message.content if b.type == "tool_use"]
    if final is None or final.stop_reason == "refusal":
        raise RuntimeError("Réponse refusée ou vide")
    text = "".join(b.text for b in final.content if b.type == "text").strip()
    if not text:
        raise RuntimeError("Réponse vide")
    return text, used_tools


# --------------------------------------------------------------------------
# Mode gratuit : détection d'intention + réponses construites par règles
# --------------------------------------------------------------------------
# Motifs (expressions régulières, texte sans accents) ; « consommation » en dernier : une
# filière citée explicitement prime ("consommation de gaz" -> gaz).
ENERGY_PATTERNS = {
    "nucleaire": r"\b(nucleaire|reacteur|atome)",
    "eolien": r"\b(eolien|eolienne|vents?\b)",
    "solaire": r"\b(solaire|photovolta|soleil|panneaux? solaire)",
    "hydraulique": r"\b(hydraulique|hydro|barrage)",
    "gaz": r"\bgaz\b",
    "bioenergies": r"\b(bioenergie|biomasse|biogaz)",
    "fioul": r"\b(fioul|fuel|petrole)",
    "charbon": r"\bcharbon",
    "consommation": r"\b(consommation|conso\b|demande|consomm)",
}

SUGGESTIONS = [
    "Quelle est la consommation en ce moment ?",
    "Quelle consommation est prévue dans les prochaines 24 h ?",
    "Combien de solaire en 2027 ?",
    "Pourquoi cette prévision ?",
    "Le modèle est-il fiable ?",
    "D'où viennent les données ?",
]


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")


def _has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


def _find_energy(q: str) -> str | None:
    return next((key for key, pattern in ENERGY_PATTERNS.items() if re.search(pattern, q)), None)


def _fmt(x: float, nd: int = 0) -> str:
    s = f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def _hour(iso: str) -> str:
    dt = parse_datetime(iso)
    if dt is None:
        return iso
    dt = timezone.localtime(dt)
    jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    return f"{jours[dt.weekday()]} {dt:%H:%M}"


def _help() -> str:
    lines = [
        "Je suis l'assistant du site : je réponds à partir des données RTE et des modèles de prévision du site.",
        "Vous pouvez par exemple me demander :",
    ]
    lines += [f"- {s}" for s in SUGGESTIONS]
    return "\n".join(lines)


def _say_situation() -> str:
    d = tools.current_situation()
    if d["derniere_mesure"] is None:
        return "Aucune mesure de consommation n'est encore disponible."
    m = d["derniere_mesure"]
    out = [f"La consommation nationale mesurée ({_hour(m['horodatage'])}) est de **{_fmt(m['consommation_mw'])} MW**."]
    if d["donnees_en_retard"]:
        out.append(
            f"Attention : cette mesure date de {d['age_derniere_mesure_minutes']} min, la collecte est en retard."
        )
    if d["temperature_nationale_c"] is not None:
        out.append(f"Température nationale : **{_fmt(d['temperature_nationale_c'], 1)} °C**.")
    if d["mix_production_parts_pct"]:
        parts = sorted(d["mix_production_parts_pct"].items(), key=lambda kv: -kv[1])
        out.append("Mix de production : " + ", ".join(f"{k} {_fmt(v, 0)} %" for k, v in parts) + ".")
    if d["erreur_prevision_24h_mape_pct"] is not None:
        rte = d["erreur_prevision_officielle_rte_mape_pct"]
        out.append(
            "Sur les dernières 24 h, la prévision du site s'est trompée de "
            f"**{_fmt(d['erreur_prevision_24h_mape_pct'], 2)} %**"
            + (f" en moyenne (prévision officielle RTE : {_fmt(rte, 2)} %)." if rte is not None else " en moyenne.")
        )
    return " ".join(out)


def _say_forecast_24h(why: bool) -> str:
    d = tools.forecast_24h()
    nxt, pic, creux = d["prochaine_valeur"], d["pic"], d["creux"]
    out = [
        f"Prochaine valeur prévue ({_hour(nxt['heure'])}) : **{_fmt(nxt['prevision_mw'])} MW** "
        f"(fourchette {_fmt(nxt['fourchette_mw'][0])} – {_fmt(nxt['fourchette_mw'][1])} MW).",
        f"Sur les prochaines 24 h : pic à **{_fmt(pic['prevision_mw'])} MW** ({_hour(pic['heure'])}), "
        f"creux à **{_fmt(creux['prevision_mw'])} MW** ({_hour(creux['heure'])}).",
    ]
    shap = d["explication_shap"]
    if shap:
        lines = [
            f"- {c['variable']} ({c['valeur']}) : {'+' if c['effet_mw'] >= 0 else ''}{_fmt(c['effet_mw'])} MW"
            for c in shap["contributions"]
        ]
        intro = (
            f"Pourquoi ce chiffre ? Le modèle part d'une valeur moyenne de {_fmt(shap['valeur_de_base_mw'])} MW, "
            "puis chaque variable la pousse vers le haut ou vers le bas (décomposition SHAP) :"
        )
        if why:
            out = out[:1] + [intro, *lines]
        else:
            out.append(intro)
            out += lines
    return "\n".join(out)


def _say_longterm(energy: str, months: int | None, year: int | None, why: bool, month: int | None = None) -> str:
    d = tools.longterm_forecast(energy, months=months, year=year)
    if month is not None and year is not None:
        # Question sur UN mois précis : sa valeur et sa justification, sans le reste de l'année.
        target = d["mois"][month - 1]
        if target["mesure"]:
            return f"{d['energie']} en {target['mois']} : **{_fmt(target['gwh'])} GWh**, valeur mesurée par RTE."
        return target["justification"]
    out = [d["synthese"]]
    predicted = [m for m in d["mois"] if not m["mesure"]]
    if why or len(d["mois"]) <= 3:
        out += [f"- {m['justification']}" for m in predicted[:6]]
        if len(predicted) > 6:
            out.append(f"(justification des {len(predicted) - 6} autres mois sur la page « Mois et années à venir »)")
    else:
        out.append("Mois par mois :")
        out += [
            f"- {m['mois']} : **{_fmt(m['gwh'], 0)} GWh**"
            + (" (mesuré)" if m["mesure"] else f" ({_fmt(m['fourchette_gwh'][0])} – {_fmt(m['fourchette_gwh'][1])})")
            for m in d["mois"]
        ]
        out.append("Demandez « pourquoi » pour la justification de chaque valeur.")
    if d["erreur_backtest_pct"] is not None:
        naive = d["erreur_reference_naive_pct"]
        out.append(
            f"Fiabilité : erreur moyenne de {_fmt(d['erreur_backtest_pct'], 1)} % au backtest"
            + (f" (méthode naïve : {_fmt(naive, 1)} %)." if naive is not None else ".")
        )
    return "\n".join(out)


def _say_history(energy: str, year: int) -> str:
    d = tools.monthly_history(energy, year)
    head = f"{d['energie']} mesurée en {year} : **{_fmt(d['total_twh'], 1)} TWh**" + (
        "." if d["annee_complete"] else f" sur {d['mois_mesures']} mois mesurés (année incomplète)."
    )
    best = max(d["mois"], key=lambda m: m["gwh"])
    low = min(d["mois"], key=lambda m: m["gwh"])
    return (
        f"{head}\nMois le plus élevé : {best['mois']} ({_fmt(best['gwh'])} GWh) ; "
        f"le plus bas : {low['mois']} ({_fmt(low['gwh'])} GWh). Ce sont des valeurs mesurées par RTE."
    )


def _say_performance() -> str:
    d = tools.model_performance()
    out = []
    m24 = d["modele_24h"]
    if m24:
        line = (
            f"Modèle 24 h : erreur moyenne (MAPE) de **{_fmt(m24['mape_backtest_pct'], 2)} %** au backtest sur 7 jours"
        )
        if m24["mape_prevision_officielle_rte_pct"] is not None:
            line += (
                f", contre {_fmt(m24['mape_prevision_officielle_rte_pct'], 2)} % pour la prévision officielle de RTE"
            )
        line += f" et {_fmt(m24['mape_methode_naive_semaine_precedente_pct'], 2)} % pour la méthode naïve."
        out.append(line)
    lt_m = d["modele_long_terme"]
    if lt_m:
        out.append("Modèle long terme (erreur au backtest, puis référence naïve « même mois l'an dernier ») :")
        for label, m in lt_m["par_energie"].items():
            if m["erreur_backtest_pct"] is None:
                continue
            verdict = (
                ""
                if m["erreur_reference_naive_pct"] is None
                else (
                    " — meilleur que le naïf"
                    if m["erreur_backtest_pct"] < m["erreur_reference_naive_pct"]
                    else " — pas meilleur que le naïf"
                )
            )
            naive = "?" if m["erreur_reference_naive_pct"] is None else _fmt(m["erreur_reference_naive_pct"], 1)
            out.append(f"- {label} : {_fmt(m['erreur_backtest_pct'], 1)} % (naïf {naive} %){verdict}")
    return "\n".join(out) or "Aucun modèle n'a encore été entraîné."


def _word(q: str, *words: str) -> bool:
    """Comme `_has`, mais sur des mots entiers : « api » ne doit pas trouver « capitale »."""
    return any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)


DOC_QUESTION = ("comment fonctionne", "comment marche", "comment est", "comment sont", "c'est quoi", "qu'est")


def _doc_topic(q: str) -> str | None:
    if _has(q, "shap", "contribution"):
        return "shap"
    if _has(q, "source", "donnee", "odre", "open data", "eco2mix", "meteo") or _word(q, "rte"):
        return "donnees"
    if _has(q, "limite", "incertitude", "faiblesse"):
        return "limites"
    if _word(q, "api", "page", "pages") or _has(q, "utiliser", "utilisation", "comment marche le site"):
        return "utilisation"
    if _has(q, "modele", "methode", "algorithme", "fonctionne", "calcul", "machine learning", "intelligence"):
        return "modele_long_terme" if _has(q, "mois", "annee", "long terme", "an ") else "modele_24h"
    if _has(q, "projet", "application", "ce site", "c'est quoi", "a quoi sert"):
        return "projet"
    return None


def answer_offline(question: str) -> tuple[str, list[str]]:
    """Mode gratuit : (réponse, outils utilisés). Ne lève jamais d'exception métier."""
    q = _norm(question)
    today = date.today()
    energy = _find_energy(q)
    year_match = re.search(r"\b(20\d\d)\b", q)
    year = int(year_match.group(1)) if year_match else None
    months_match = re.search(r"\b(\d{1,2})\s*(?:prochains\s+)?mois\b", q)
    why = _has(q, "pourquoi", "explique", "justifi", "comment ce chiffre")
    month = next((i for i, name in enumerate(lt.MONTH_NAMES, start=1) if _word(q, _norm(name))), None)
    try:
        if not q.strip() or re.fullmatch(r"\W*(bonjour|salut|hello|aide|help|merci)\W*", q):
            return _help(), []
        if _has(q, "fiable", "fiabilite", "precis", "precision", "erreur", "mape", "wape", "backtest", "performan"):
            if _has(q, "comment", "c'est quoi", "qu'est"):
                return tools.documentation("fiabilite")["contenu"], ["documentation_projet"]
            return _say_performance(), ["performance_modeles"]
        # « Comment fonctionne… », « c'est quoi… » : question sur le projet, pas demande de chiffres
        if year is None and _has(q, *DOC_QUESTION) and (topic := _doc_topic(q)):
            return tools.documentation(topic)["contenu"], ["documentation_projet"]
        if year is not None and energy is None and not _has(q, "prevision", "prevu", "prevoi"):
            energy = "consommation"
        if year is not None and energy:
            if year < today.year:
                return _say_history(energy, year), ["historique_mensuel"]
            return _say_longterm(energy, None, year, why, month), ["prevision_long_terme"]
        if _has(q, "an prochain", "annee prochaine"):
            return _say_longterm(energy or "consommation", None, today.year + 1, why), ["prevision_long_terme"]
        if months_match or _has(q, "mois prochain", "long terme", "prochains mois", "a venir"):
            months = int(months_match.group(1)) if months_match else (1 if "mois prochain" in q else 12)
            return _say_longterm(energy or "consommation", months, None, why), ["prevision_long_terme"]
        if _has(q, "demain", "24 h", "24h", "prochaines heures", "ce soir", "cette nuit", "pic", "heure"):
            return _say_forecast_24h(why), ["prevision_24h"]
        if why and _has(q, "prevision", "ce chiffre", "cette valeur") and energy in (None, "consommation"):
            return _say_forecast_24h(True), ["prevision_24h"]
        if _has(
            q, "maintenant", "actuel", "en ce moment", "en direct", "instant", "derniere mesure", "mix", "temperature"
        ):
            return _say_situation(), ["situation_actuelle"]
        topic = _doc_topic(q)
        if topic:
            return tools.documentation(topic)["contenu"], ["documentation_projet"]
        if energy and energy != "consommation" or _has(q, "prevision", "prevoi", "futur"):
            return _say_longterm(energy or "consommation", 12, None, why), ["prevision_long_terme"]
        if energy == "consommation":
            return _say_situation(), ["situation_actuelle"]
    except tools.ToolError as exc:
        return str(exc), []
    return (
        "Je ne suis pas sûr de comprendre : je réponds uniquement sur l'électricité en France et sur ce site. "
        + _help().split("\n", 1)[1],
        [],
    )


# --------------------------------------------------------------------------
# Point d'entrée
# --------------------------------------------------------------------------
def clean_history(raw) -> list[dict]:
    """Garde un historique sûr : rôles user/assistant alternés, commençant par user, texte seul, borné."""
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if out and out[-1]["role"] == item["role"]:
            continue
        if not out and item["role"] != "user":
            continue
        out.append({"role": item["role"], "content": content[:MAX_HISTORY_CHARS]})
    if out and out[-1]["role"] == "user":
        out.pop()  # la question courante est ajoutée à part : l'historique doit finir par une réponse
    return out


def answer(question: str, history=None) -> dict:
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if ai_enabled():
        try:
            text, used = answer_with_claude(question, clean_history(history))
            return {"answer": text, "mode": "ai", "tools": used}
        except Exception:  # noqa: BLE001 — toute panne de l'API IA doit retomber sur le mode gratuit
            logger.exception("Assistant IA indisponible, repli sur le mode gratuit")
    text, used = answer_offline(question)
    return {"answer": text, "mode": "template", "tools": used}
