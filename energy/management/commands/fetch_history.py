"""Télécharge l'historique RTE éCO2mix et le charge dans Measurement.
Équivalent de data/historical_fetch.py + backfill_timescaledb.py de la version précédente, en un seul command.
"""

from datetime import date, timedelta

from django.core.management.base import BaseCommand

from energy import services
from energy.rte_client import fetch_history


class Command(BaseCommand):
    help = "Télécharge l'historique RTE éCO2mix (par défaut 90 jours) et le charge en base."

    def add_arguments(self, parser):
        parser.add_argument("--days", type=int, default=90)

    def handle(self, *args, **options):
        end = date.today() + timedelta(days=1)  # borne exclusive : inclut aujourd'hui
        start = end - timedelta(days=options["days"] + 1)

        self.stdout.write(f"Téléchargement RTE : {start} -> {end} ...")
        rows = fetch_history(start.isoformat(), end.isoformat())
        self.stdout.write(f"{len(rows)} relevés reçus, écriture en base...")

        created, updated = services.upsert_measurements(rows)

        self.stdout.write(self.style.SUCCESS(f"Terminé : {created} créés, {updated} mis à jour."))
