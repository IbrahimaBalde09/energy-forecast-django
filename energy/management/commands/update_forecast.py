"""Calcule une nouvelle prévision à 24h avec le modèle actif et l'enregistre.
Remplace scheduler/forecast_writer.py (appel à l'API Flask) de la version précédente :
ici tout se passe dans le même processus, pas d'appel HTTP."""

from django.core.management.base import BaseCommand
from django.utils import timezone
from django.utils.timezone import is_naive, make_aware

from energy import forecasting
from energy.model_store import load_active_bundle
from energy.models import ForecastPrediction


class Command(BaseCommand):
    help = "Calcule une nouvelle prévision à 24h et l'enregistre en base."

    def handle(self, *args, **options):
        bundle = load_active_bundle()
        if bundle is None:
            self.stderr.write(self.style.ERROR("Aucun modèle actif. Lance d'abord train_model."))
            return

        history = forecasting.series_from_measurements()
        temperature = forecasting.temperature_series_from_db() if bundle.get("use_weather") else None
        try:
            prediction, used_weather = forecasting.forecast_next(bundle, history, temperature=temperature)
        except ValueError as exc:
            self.stderr.write(self.style.ERROR(str(exc)))
            return

        generated_at = timezone.now()
        rows = []
        for r in prediction.itertuples():
            target = r.ds.to_pydatetime() if hasattr(r.ds, "to_pydatetime") else r.ds
            if is_naive(target):
                target = make_aware(target)
            rows.append(
                ForecastPrediction(
                    generated_at=generated_at,
                    target=target,
                    yhat=r.yhat,
                    yhat_lower=r.yhat_lower,
                    yhat_upper=r.yhat_upper,
                )
            )
        ForecastPrediction.objects.bulk_create(rows, ignore_conflicts=True)

        self.stdout.write(
            self.style.SUCCESS(f"{len(rows)} points de prévision enregistrés (météo utilisée : {used_weather})")
        )
