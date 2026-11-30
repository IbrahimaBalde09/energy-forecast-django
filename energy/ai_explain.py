"""
Explication en langage naturel du dashboard. Deux modes :
  - "template" (par défaut, GRATUIT) : règles Python, sans appel réseau.
  - "ai" (optionnel, PAYANT) : résumé envoyé à l'API Claude. Actif seulement
    si settings.USE_AI_EXPLANATION=True ET settings.ANTHROPIC_API_KEY définie.
Repli automatique et silencieux vers "template" si le mode "ai" échoue.
"""

from __future__ import annotations

import requests
from django.conf import settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
TIMEOUT_SECONDS = 30
MAX_TOKENS = 400

SYSTEM_PROMPT = """Tu es l'assistant d'un dashboard de prévision de consommation électrique française.
On te donne un résumé chiffré (déjà calculé) de la situation actuelle. Rédige une
explication en français, 3 à 5 phrases, sans liste à puces ni titre, en reliant les
chiffres entre eux. N'invente aucun chiffre qui ne t'est pas donné."""


class ExplainError(RuntimeError):
    pass


def build_summary(
    *,
    last_consumption,
    last_measured_at,
    forecast_points,
    mape_24h,
    evaluated_points,
    temperature_c,
    mix,
    used_weather,
) -> str:
    lines = []
    if last_consumption is not None:
        lines.append(f"Consommation nationale mesurée à l'instant {last_measured_at} : {last_consumption:.0f} MW.")
    else:
        lines.append("Consommation mesurée : indisponible.")

    if forecast_points:
        now_p = forecast_points[0]
        horizon = min(24, len(forecast_points) - 1)
        in_6h = forecast_points[horizon]
        lines.append(
            f"Prévision : {now_p['yhat']:.0f} MW maintenant, {in_6h['yhat']:.0f} MW dans 6 h "
            f"(intervalle de confiance : {now_p['yhat_lower']:.0f} à {now_p['yhat_upper']:.0f} MW)."
        )
    else:
        lines.append("Prévision : indisponible.")

    if mape_24h is not None:
        lines.append(
            f"Erreur moyenne de la prévision sur les dernières 24 h : {mape_24h:.1f} %, "
            f"mesurée sur {evaluated_points} points."
        )
    else:
        lines.append(f"Erreur récente : pas encore mesurable ({evaluated_points} points, il en faut au moins 20).")

    if temperature_c is not None:
        lines.append(f"Température nationale actuelle : {temperature_c:.1f} °C.")
    if used_weather is not None:
        lines.append(
            "La prévision "
            + ("prend en compte la météo" if used_weather else "n'utilise pas la météo")
            + " dans son calcul."
        )
    if mix:
        parts = ", ".join(f"{n} {v:.0f} MW" for n, v in mix.items() if v is not None)
        if parts:
            lines.append(f"Mix énergétique actuel : {parts}.")
    return "\n".join(lines)


def template_explain(
    *, last_consumption, forecast_points, mape_24h, evaluated_points, temperature_c, mix, used_weather
) -> str:
    """Génération gratuite, sans appel réseau, par règles Python."""
    sentences = []

    if last_consumption is None:
        sentences.append("Aucune mesure de consommation récente n'est pas disponible pour le moment.")
    else:
        level = (
            "particulièrement élevé"
            if last_consumption > 55000
            else "élevé" if last_consumption > 48000 else "modéré" if last_consumption > 38000 else "bas"
        )
        sentences.append(
            f"La consommation électrique nationale s'établit actuellement à "
            f"{last_consumption:.0f} MW, un niveau {level} pour cette heure."
        )
        if forecast_points:
            horizon = min(24, len(forecast_points) - 1)
            change = forecast_points[horizon]["yhat"] - last_consumption
            if abs(change) > 1500:
                direction = "augmenter" if change > 0 else "diminuer"
                sentences.append(
                    f"Le modèle prévoit qu'elle va {direction} d'environ "
                    f"{abs(change):.0f} MW dans les 6 prochaines heures."
                )
            else:
                sentences.append("Elle devrait rester à peu près stable dans les 6 prochaines heures.")

    if mape_24h is None:
        sentences.append(
            f"L'erreur du modèle n'est pas encore mesurable de façon fiable "
            f"({evaluated_points} prévisions déjà réalisées sur les 20 minimum requises)."
        )
    elif mape_24h <= 3:
        sentences.append(
            f"Sur les dernières 24 h, la prévision s'est révélée fiable, "
            f"avec un écart moyen de seulement {mape_24h:.1f} %."
        )
    elif mape_24h <= 6:
        sentences.append(f"Sur les dernières 24 h, l'écart moyen est de {mape_24h:.1f} %, correct mais à surveiller.")
    else:
        sentences.append(
            f"Sur les dernières 24 h, l'écart moyen atteint {mape_24h:.1f} %, nettement plus élevé "
            f"qu'à l'habitude : un réentraînement peut être nécessaire."
        )

    if temperature_c is not None:
        qualif = (
            "une forte chaleur"
            if temperature_c > 28
            else (
                "un temps doux"
                if temperature_c > 18
                else "des températures fraîches" if temperature_c > 8 else "un froid marqué"
            )
        )
        sentences.append(f"Il fait {temperature_c:.1f} °C en moyenne dans le pays ({qualif}).")
        if used_weather is True:
            sentences.append("La prévision tient compte de cette température.")
        elif used_weather is False:
            sentences.append("La prévision ne s'appuie pas sur la météo pour l'instant.")

    if mix:
        top = max(mix.items(), key=lambda kv: kv[1])
        total = sum(mix.values())
        share = top[1] / total * 100 if total else 0
        sentences.append(
            f"Côté production, le {top[0].lower()} domine le mix actuel "
            f"avec {top[1]:.0f} MW (environ {share:.0f} % du total affiché)."
        )
    return " ".join(sentences)


def explain(
    summary: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    system: str | None = None,
    max_tokens: int | None = None,
) -> str:
    api_key = api_key or getattr(settings, "ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ExplainError("ANTHROPIC_API_KEY n'est pas configurée.")

    body = {
        "model": model or getattr(settings, "ANTHROPIC_MODEL", "claude-haiku-4-5"),
        "max_tokens": max_tokens or MAX_TOKENS,
        "system": system or SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": summary}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    try:
        resp = requests.post(ANTHROPIC_API_URL, json=body, headers=headers, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise ExplainError(f"API Claude injoignable : {exc}") from exc
    if resp.status_code != 200:
        try:
            detail = resp.json().get("error", {}).get("message", resp.text[:200])
        except ValueError:
            detail = resp.text[:200]
        raise ExplainError(f"API Claude a refusé la requête (HTTP {resp.status_code}) : {detail}")
    try:
        text = "".join(b["text"] for b in resp.json()["content"] if b.get("type") == "text").strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise ExplainError(f"Réponse inattendue : {exc}") from exc
    if not text:
        raise ExplainError("Réponse vide de l'API Claude.")
    return text


def generate_explanation(**kwargs) -> tuple[str, str]:
    """Choisit le mode "ai" ou "template" et renvoie (texte, mode)."""
    use_ai = getattr(settings, "USE_AI_EXPLANATION", False)
    api_key = getattr(settings, "ANTHROPIC_API_KEY", "")
    if use_ai and api_key:
        summary = build_summary(**kwargs)
        try:
            return explain(summary), "ai"
        except ExplainError:
            pass
    return (
        template_explain(
            last_consumption=kwargs["last_consumption"],
            forecast_points=kwargs["forecast_points"],
            mape_24h=kwargs["mape_24h"],
            evaluated_points=kwargs["evaluated_points"],
            temperature_c=kwargs["temperature_c"],
            mix=kwargs["mix"],
            used_weather=kwargs["used_weather"],
        ),
        "template",
    )
