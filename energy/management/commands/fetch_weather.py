"""Télécharge la température nationale (Open-Meteo) : historique une fois, puis mise à jour continue.
Remplace scheduler/weather_collector.py + data/backfill_weather.py de la version précédente."""

from datetime import date, timedelta

from django.core.management.base import BaseCommand
from django.utils.timezone import is_naive, make_aware

from energy.models import WeatherHourly
from energy.weather_client import WeatherError, fetch_historical, fetch_recent_and_forecast


class Command(BaseCommand):
    help = "Met à jour la température nationale. --full pour (re)charger tout l'historique."

    def add_arguments(self, parser):
        parser.add_argument("--full", action="store_true", help="charge aussi l'historique complet (une fois)")
        parser.add_argument("--days", type=int, default=120, help="nombre de jours d'historique avec --full")

    def handle(self, *args, **options):
        series = None
        if options["full"]:
            today = date.today()
            start = today - timedelta(days=options["days"])
            history = None
            for lag in (1, 3, 5):
                try:
                    history = fetch_historical(start, today - timedelta(days=lag))
                    break
                except WeatherError as exc:
                    self.stdout.write(f"Fin d'historique J-{lag} refusée ({exc}), nouvel essai...")
            if history is None:
                self.stderr.write(self.style.ERROR("Impossible de télécharger l'historique météo."))
                return
            series = history

        try:
            recent = fetch_recent_and_forecast(past_days=7, forecast_days=3)
        except WeatherError as exc:
            self.stderr.write(self.style.ERROR(str(exc)))
            if series is None:
                return
            recent = None

        import pandas as pd

        combined = pd.concat([s for s in (series, recent) if s is not None])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

        n = 0
        for ts, value in combined.items():
            aware_ts = make_aware(ts.to_pydatetime()) if is_naive(ts.to_pydatetime()) else ts.to_pydatetime()
            WeatherHourly.objects.update_or_create(timestamp=aware_ts, defaults={"temperature_c": float(value)})
            n += 1

        self.stdout.write(self.style.SUCCESS(f"{n} valeurs horaires écrites."))
