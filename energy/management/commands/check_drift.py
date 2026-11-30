"""Compare les prévisions passées au réel ; déclenche un réentraînement si l'erreur dérive.
Remplace mlops/drift_monitor.py de la version précédente."""

from django.core.management import call_command
from django.core.management.base import BaseCommand

from energy import services

DRIFT_MAPE_THRESHOLD = 6.0
MIN_POINTS_FOR_EVALUATION = 20


class Command(BaseCommand):
    help = "Vérifie la dérive du modèle et déclenche un réentraînement si nécessaire."

    def handle(self, *args, **options):
        mape, n = services.recent_accuracy(min_points=MIN_POINTS_FOR_EVALUATION)
        if mape is None:
            self.stdout.write(f"Pas assez de points réalisés pour évaluer le drift ({n}/{MIN_POINTS_FOR_EVALUATION})")
            return

        self.stdout.write(f"MAPE glissant sur {n} points réalisés : {mape:.2f}% (seuil {DRIFT_MAPE_THRESHOLD}%)")
        if mape > DRIFT_MAPE_THRESHOLD:
            self.stdout.write(self.style.WARNING("Seuil dépassé -> réentraînement automatique"))
            try:
                call_command("train_model")
            except ValueError as exc:
                # Ne doit jamais faire planter l'appelant (ex: run_scheduler) : juste signaler l'échec.
                self.stderr.write(self.style.ERROR(f"Réentraînement impossible : {exc}"))
