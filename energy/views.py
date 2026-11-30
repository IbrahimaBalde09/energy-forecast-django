"""
Vues : le dashboard (remplace Grafana) et deux endpoints JSON (remplacent
l'API Flask) conservés pour qu'un script externe ou un futur front séparé
puisse encore interroger le modèle sans repasser par les templates.
"""

import json

from django.conf import settings
from django.core.cache import cache
from django.http import JsonResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.http import require_POST

from . import chatbot, explainability, forecasting, longterm, longterm_explain, services
from .model_store import load_active_bundle, load_longterm_bundle
from .models import AIExplanation, LongTermModelRun, Measurement, WeatherHourly


def _dashboard_payload() -> dict:
    """Construit toutes les données du dashboard (KPI + séries des graphiques).

    Centralisé ici pour que le rendu initial (vue `dashboard`, via le template)
    et le rafraîchissement automatique en JavaScript (vue `api_dashboard_data`)
    utilisent exactement la même logique — jamais deux calculs qui divergent."""
    now = timezone.now()
    freshness = services.data_freshness(now)
    # Collecte arrêtée : on centre la fenêtre sur la DERNIÈRE MESURE plutôt que sur maintenant,
    # sinon tous les graphiques sont vides alors que les données existent (bandeau d'alerte en plus).
    anchor = now
    if freshness["stale"] and freshness["last_ts"]:
        _, anchor = services.last_consumption()
    window_start, window_end = anchor - timezone.timedelta(hours=24), anchor + timezone.timedelta(hours=24)

    measurements = (
        Measurement.objects.filter(timestamp__gte=window_start, timestamp__lte=window_end)
        .exclude(consommation__isnull=True)
        .order_by("timestamp")
        .values("timestamp", "consommation", "nucleaire", "eolien", "solaire", "hydraulique", "gaz")
    )

    forecast_points = services.latest_forecast_points(since=window_start, until=window_end)

    temperatures = (
        WeatherHourly.objects.filter(timestamp__gte=window_start, timestamp__lte=window_end)
        .order_by("timestamp")
        .values("timestamp", "temperature_c")
    )

    last_value, last_ts = services.last_consumption()
    mape_24h, evaluated_points = services.recent_accuracy(reference=anchor)
    mape_24h_rte, evaluated_points_rte = services.recent_accuracy_rte(reference=anchor)
    current_temp = services.current_temperature()

    try:
        explanation = AIExplanation.objects.get(pk=1)
    except AIExplanation.DoesNotExist:
        explanation = None

    shap_explanation = None
    bundle = load_active_bundle()
    if bundle is not None:
        try:
            history = forecasting.series_from_measurements()
            temperature = forecasting.temperature_series_from_db() if bundle.get("use_weather") else None
            shap_explanation = explainability.explain_next_forecast(bundle, history, temperature=temperature)
            max_abs = max((abs(c["contribution_mw"]) for c in shap_explanation["contributions"]), default=1) or 1
            for c in shap_explanation["contributions"]:
                c["bar_pct"] = round(abs(c["contribution_mw"]) / max_abs * 100, 1)
        except explainability.ExplainabilityError:
            shap_explanation = None  # historique insuffisant : le reste du dashboard fonctionne quand même

    return {
        "generated_at": now.isoformat(),
        "freshness": freshness,
        "kpis": {
            "last_value": last_value,
            "last_ts": last_ts.isoformat() if last_ts else None,
            "mape_24h": round(mape_24h, 2) if mape_24h is not None else None,
            "evaluated_points": evaluated_points,
            "mape_24h_rte": round(mape_24h_rte, 2) if mape_24h_rte is not None else None,
            "current_temp": round(current_temp, 1) if current_temp is not None else None,
        },
        "explanation": (
            {
                "text": explanation.explanation,
                "mode": explanation.mode,
                "generated_at": explanation.generated_at.isoformat(),
            }
            if explanation
            else None
        ),
        "shap": shap_explanation,
        "chart_data": {
            "consumption": [{"t": m["timestamp"].isoformat(), "y": m["consommation"]} for m in measurements],
            "forecast": [
                {"t": p.target.isoformat(), "yhat": p.yhat, "lo": p.yhat_lower, "hi": p.yhat_upper}
                for p in forecast_points
            ],
            "mix": [
                {
                    "t": m["timestamp"].isoformat(),
                    "nucleaire": m["nucleaire"],
                    "eolien": m["eolien"],
                    "solaire": m["solaire"],
                    "hydraulique": m["hydraulique"],
                    "gaz": m["gaz"],
                }
                for m in measurements
            ],
            "temperature": [{"t": t["timestamp"].isoformat(), "y": t["temperature_c"]} for t in temperatures],
        },
    }


def dashboard(request):
    payload = _dashboard_payload()
    context = {
        "chart_data_json": json.dumps(payload["chart_data"]),
        "last_value": payload["kpis"]["last_value"],
        "last_ts": payload["kpis"]["last_ts"],
        "mape_24h": payload["kpis"]["mape_24h"],
        "evaluated_points": payload["kpis"]["evaluated_points"],
        "mape_24h_rte": payload["kpis"]["mape_24h_rte"],
        "current_temp": payload["kpis"]["current_temp"],
        "explanation": AIExplanation.objects.filter(pk=1).first(),
        "shap": payload["shap"],
        "freshness": payload["freshness"],
        "freshness_json": json.dumps(payload["freshness"]),
    }
    return render(request, "energy/dashboard.html", context)


def api_dashboard_data(request):
    """Mêmes données que le dashboard, en JSON — utilisé par le rafraîchissement
    automatique en JavaScript (toutes les 60 s) pour mettre à jour les graphiques
    et les indicateurs sans recharger toute la page."""
    return JsonResponse(_dashboard_payload())


def api_forecast(request):
    bundle = load_active_bundle()
    if bundle is None:
        return JsonResponse({"error": "Aucun modèle actif. Lance 'python manage.py train_model'."}, status=503)

    max_hours = bundle["max_horizon_hours"]
    try:
        horizon_hours = int(request.GET.get("horizon_hours", max_hours))
        interval_minutes = int(request.GET.get("interval_minutes", bundle["step_minutes"]))
    except ValueError:
        return JsonResponse({"error": "paramètres invalides"}, status=400)

    step = bundle["step_minutes"]
    if not (1 <= horizon_hours <= max_hours):
        return JsonResponse({"error": f"horizon_hours doit être entre 1 et {max_hours}"}, status=400)
    if interval_minutes < step or interval_minutes > 60 or interval_minutes % step != 0:
        return JsonResponse({"error": f"interval_minutes doit être un multiple de {step}"}, status=400)

    history = forecasting.series_from_measurements()
    temperature = forecasting.temperature_series_from_db() if bundle.get("use_weather") else None
    try:
        prediction, used_weather = forecasting.forecast_next(
            bundle, history, horizon_points=horizon_hours * 60 // step, temperature=temperature
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=503)

    prediction = prediction.iloc[:: interval_minutes // step]
    points = [
        {
            "ds": r.ds.isoformat(),
            "yhat": round(float(r.yhat), 1),
            "yhat_lower": round(float(r.yhat_lower), 1),
            "yhat_upper": round(float(r.yhat_upper), 1),
        }
        for r in prediction.itertuples()
    ]
    return JsonResponse(
        {
            "generated_at": timezone.now().isoformat(),
            "horizon_hours": horizon_hours,
            "interval_minutes": interval_minutes,
            "used_weather": used_weather,
            "points": points,
        }
    )


def api_explain(request):
    try:
        explanation = AIExplanation.objects.get(pk=1)
    except AIExplanation.DoesNotExist:
        return JsonResponse(
            {"error": "Pas encore d'explication générée. " "Lance 'python manage.py update_explanation'."},
            status=503,
        )
    return JsonResponse(
        {
            "explanation": explanation.explanation,
            "mode": explanation.mode,
            "generated_at": explanation.generated_at.isoformat(),
        }
    )


# --------------------------------------------------------------------------
# Prévision long terme (mois à venir / année n), avec justification de chaque valeur
# --------------------------------------------------------------------------
NO_LONGTERM_MODEL = (
    "Aucun modèle long terme. Lance 'python manage.py fetch_monthly_history' puis 'python manage.py train_longterm'."
)


def _longterm_params(request, bundle):
    """Lit ?months=N ou ?year=AAAA, et ?energies=a,b,c (toutes par défaut). Lève ValueError si invalide."""
    year, months = request.GET.get("year"), request.GET.get("months")
    if year and months:
        raise ValueError("Préciser soit 'months', soit 'year', pas les deux")
    try:
        year = int(year) if year else None
        months = int(months) if months else (None if year else 12)
    except ValueError:
        raise ValueError("'months' et 'year' doivent être des entiers")
    requested = [e for e in request.GET.get("energies", "").split(",") if e]
    unknown = [e for e in requested if e not in bundle["energies"]]
    if unknown:
        raise ValueError(f"Énergie(s) inconnue(s) ou sans modèle : {', '.join(unknown)}")
    return months, year, requested or list(bundle["energies"])


def api_longterm_forecast(request):
    """GET /api/longterm-forecast?months=12  ou  ?year=2028  [&energies=consommation,solaire]"""
    bundle = load_longterm_bundle()
    if bundle is None:
        return JsonResponse({"error": NO_LONGTERM_MODEL}, status=503)
    try:
        months, year, energies = _longterm_params(request, bundle)
        payload = longterm_explain.build_forecast_payload(bundle, energies, months=months, year=year)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    payload["generated_at"] = timezone.now().isoformat()
    return JsonResponse(payload)


def api_longterm_explain(request):
    """GET /api/longterm-explain?energy=solaire&months=12 (ou &year=2028) : analyse rédigée d'UNE énergie,
    par Claude si activé (USE_AI_EXPLANATION), sinon assemblage gratuit des justifications."""
    bundle = load_longterm_bundle()
    if bundle is None:
        return JsonResponse({"error": NO_LONGTERM_MODEL}, status=503)
    energy = request.GET.get("energy", "")
    if energy not in bundle["energies"]:
        return JsonResponse({"error": "Paramètre 'energy' manquant ou inconnu"}, status=400)
    try:
        months, year, _ = _longterm_params(request, bundle)
        payload = longterm_explain.build_forecast_payload(bundle, [energy], months=months, year=year)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    text, mode = longterm_explain.generate_ai_analysis(payload["energies"][energy])
    return JsonResponse({"energy": energy, "mode": mode, "analysis": text})


RELIABILITY_SCALE_PCT = 30.0  # échelle des jauges d'erreur : 30 % et plus = jauge pleine


def _gauge(value):
    return None if value is None else round(min(value, RELIABILITY_SCALE_PCT) / RELIABILITY_SCALE_PCT * 100, 1)


def _reliability_rows(metrics: dict) -> list[dict]:
    """Lignes du tableau de fiabilité : erreur du modèle, référence naïve, jauges et niveau de confiance."""
    rows = []
    for key, m in metrics.items():
        wape, naive = m.get("wape"), m.get("naive_wape")
        rows.append(
            {
                **m,
                "key": key,
                "wape_gauge": _gauge(wape),
                "naive_gauge": _gauge(naive),
                "level": None if wape is None else ("ok" if wape <= 5 else "warn" if wape <= 15 else "bad"),
                "gain_pct": None if wape is None or not naive else round((naive - wape) / naive * 100),
            }
        )
    return rows


def longterm_page(request):
    bundle = load_longterm_bundle()
    last_run = LongTermModelRun.objects.first()
    energies = (
        [{"key": e, "label": longterm.ENERGY_LABELS[e]} for e in bundle["energies"]] if bundle is not None else []
    )
    context = {
        "has_model": bundle is not None,
        "energies": energies,
        "metrics": _reliability_rows(last_run.metrics) if last_run else [],
        "last_run": last_run,
        "history_end": bundle["history_end"] if bundle is not None else None,
        "min_year": bundle["history_start"].year if bundle is not None else None,
        "max_year": bundle["history_end"].year + longterm.MAX_YEARS_AHEAD if bundle is not None else None,
        "default_year": bundle["history_end"].year + 1 if bundle is not None else None,
        "ai_enabled": bool(
            getattr(settings, "USE_AI_EXPLANATION", False) and getattr(settings, "ANTHROPIC_API_KEY", "")
        ),
    }
    return render(request, "energy/longterm.html", context)


def healthz(request):
    """Sonde de santé (hébergeur, supervision) : la base répond-elle, les données sont-elles
    fraîches, les modèles sont-ils chargés ? Toujours 200 si la base répond : des données en
    retard ne doivent pas faire redémarrer le service, seulement être signalées."""
    freshness = services.data_freshness()
    return JsonResponse(
        {
            "status": "ok",
            "last_measurement": freshness["last_ts"],
            "data_age_minutes": freshness["age_minutes"],
            "data_stale": freshness["stale"],
            "model_24h_loaded": load_active_bundle() is not None,
        }
    )


# --------------------------------------------------------------------------
# Assistant conversationnel
# --------------------------------------------------------------------------
CHAT_RATE_WINDOW_SECONDS = 600


def _client_ip(request) -> str:
    # Derrière le proxy de l'hébergeur, la vraie adresse est la première de X-Forwarded-For.
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR", "")
    return forwarded.split(",")[0].strip() or request.META.get("REMOTE_ADDR", "inconnue")


def _chat_rate_limited(request) -> bool:
    """Limite le nombre de questions par adresse IP (le mode IA est payant et le site est public)."""
    key = f"chat-rate-{_client_ip(request)}"
    cache.add(key, 0, CHAT_RATE_WINDOW_SECONDS)
    try:
        count = cache.incr(key)
    except ValueError:  # clé expirée entre add et incr
        cache.set(key, 1, CHAT_RATE_WINDOW_SECONDS)
        count = 1
    return count > settings.CHATBOT_RATE_LIMIT


@require_POST
def api_chat(request):
    """POST /api/chat  {"question": "...", "history": [{"role": "user"|"assistant", "content": "..."}]}
    -> {"answer": "...", "mode": "ai"|"template", "tools": [...]}"""
    try:
        body = json.loads(request.body or b"{}")
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Corps JSON invalide."}, status=400)
    if not isinstance(body, dict):
        return JsonResponse({"error": "Corps JSON invalide."}, status=400)
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        return JsonResponse({"error": "Question vide."}, status=400)
    if len(question) > chatbot.MAX_QUESTION_CHARS:
        return JsonResponse(
            {"error": f"Question trop longue ({chatbot.MAX_QUESTION_CHARS} caractères maximum)."}, status=400
        )
    if _chat_rate_limited(request):
        return JsonResponse(
            {"error": "Trop de questions en peu de temps : réessayez dans quelques minutes."}, status=429
        )
    return JsonResponse(chatbot.answer(question, body.get("history")))
