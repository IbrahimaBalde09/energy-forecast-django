"""Charge l'historique MENSUEL national (agrégé côté serveur par l'API ODRÉ) dans MonthlyEnergy.

Usage :
    python manage.py fetch_monthly_history                 # depuis 2012 (tout l'historique RTE)
    python manage.py fetch_monthly_history --since 2024    # rafraîchissement rapide des mois récents
    python manage.py fetch_monthly_history --local-only    # sans réseau : agrège la table Measurement
"""

from datetime import date

from django.core.management.base import BaseCommand

from energy import monthly_data


class Command(BaseCommand):
    help = "Télécharge l'historique mensuel par énergie (RTE éCO2mix) pour la prévision long terme."

    def add_arguments(self, parser):
        parser.add_argument("--since", type=int, default=2012, help="Première année à charger (défaut : 2012)")
        parser.add_argument("--local-only", action="store_true", help="N'utiliser que les mesures déjà en base")

    def handle(self, *args, **options):
        records = []
        if not options["local_only"]:
            start, end = options["since"], date.today().year
            self.stdout.write(f"Agrégats mensuels ODRÉ {start} → {end} (un appel par année et par jeu de données)...")

            def on_progress(dataset, year, n):
                if n:
                    self.stdout.write(f"  {dataset} {year} : {n} mois")

            try:
                records = monthly_data.fetch_monthly_history(start, end, on_progress=on_progress)
            except monthly_data.MonthlyDataError as exc:
                self.stderr.write(self.style.WARNING(f"API ODRÉ indisponible ({exc}) : repli sur les mesures locales."))

        local = monthly_data.aggregate_local_measurements()
        records = monthly_data.merge_sources(records + local)
        created, updated = monthly_data.save_monthly(records)
        usable = sum(r["coverage"] >= monthly_data.MIN_COVERAGE_FOR_TRAINING for r in records)
        self.stdout.write(
            self.style.SUCCESS(
                f"Terminé : {created} mois créés, {updated} mis à jour "
                f"({usable} mois suffisamment couverts pour l'apprentissage)."
            )
        )
        if usable < 24:
            self.stdout.write(
                self.style.WARNING(
                    "Moins de 24 mois exploitables : la prévision long terme a besoin d'au moins 2 ans d'historique."
                )
            )
