"""Régénère l'explication en langage naturel du dashboard et l'enregistre.
Remplace scheduler/insight_writer.py de la version précédente (sans appel HTTP intermédiaire)."""

from django.core.management.base import BaseCommand
from django.utils import timezone

from energy import ai_explain, forecasting, services
from energy.model_store import load_active_bundle
from energy.models import AIExplanation


class Command(BaseCommand):
    help = "Régénère l'explication en langage naturel du dashboard."

    def handle(self, *args, **options):
        last_consumption, last_measured_at = services.last_consumption()
        mape_24h, evaluated_points = services.recent_accuracy()
        temperature_c = services.current_temperature()
        mix = services.current_mix()

        forecast_points, used_weather = [], None
        bundle = load_active_bundle()
        if bundle is not None:
            try:
                history = forecasting.series_from_measurements()
                temp = forecasting.temperature_series_from_db() if bundle.get("use_weather") else None
                pred, used_weather = forecasting.forecast_next(bundle, history, temperature=temp)
                forecast_points = pred.to_dict("records")
            except ValueError:
                pass

        text, mode = ai_explain.generate_explanation(
            last_consumption=last_consumption,
            last_measured_at=last_measured_at.isoformat() if last_measured_at else None,
            forecast_points=forecast_points,
            mape_24h=mape_24h,
            evaluated_points=evaluated_points,
            temperature_c=temperature_c,
            mix=mix,
            used_weather=used_weather,
        )

        freshness = services.data_freshness()
        if freshness["stale"] and last_measured_at is not None:
            age_h = freshness["age_minutes"] // 60
            text = (
                f"Attention : aucune nouvelle mesure RTE depuis {age_h} h "
                f"(dernière le {timezone.localtime(last_measured_at):%d/%m à %H:%M}), "
                f"les chiffres ci-après datent de ce moment. " + text
            )

        AIExplanation.objects.update_or_create(
            pk=1, defaults={"generated_at": timezone.now(), "mode": mode, "explanation": text}
        )
        self.stdout.write(self.style.SUCCESS(f"Explication mise à jour (mode={mode}) : {text[:100]}"))
