"""Interroge l'API RTE et écrit les nouveaux relevés (ou révisés) en base.
Reprend la logique de rattrapage déjà testée du producteur Kafka (producer.py), sans Kafka.

Rattrapage AUTOMATIQUE : la commande regarde depuis quand la dernière mesure date et relit
toute la période manquante, quelle que soit sa durée (PC éteint un week-end, planificateur
arrêté…). Avant, le rattrapage était plafonné à 24 h : un arrêt de 3 jours laissait un trou
définitif de 2 jours, qui dégradait aussi le modèle 24 h (il a besoin des valeurs d'il y a
24 h, 48 h et 7 jours).
"""

from datetime import timedelta

import requests
from django.core.management.base import BaseCommand
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.utils.timezone import is_naive, make_aware

from energy import services
from energy.models import Measurement
from energy.rte_client import RteError, fetch_history, fetch_recent_records, select_updates

REFRESH_SLOTS = 12  # 3 h : fonctionnement normal, pour capter aussi un créneau révisé par RTE
MAX_RECENT_SLOTS = 100  # plafond d'une requête simple sur l'API ODRÉ ; au-delà, on pagine
OVERLAP = timedelta(hours=3)  # on relit un peu avant la dernière mesure : RTE révise les derniers créneaux


class Command(BaseCommand):
    help = "Interroge l'API RTE et écrit les nouveaux relevés, en rattrapant automatiquement tout retard."

    def add_arguments(self, parser):
        # conservé pour compatibilité (run_scheduler l'utilise) : le rattrapage est désormais automatique
        parser.add_argument("--catch-up", action="store_true", help="(obsolète) le rattrapage est automatique")

    def handle(self, *args, **options):
        last = Measurement.objects.exclude(consommation__isnull=True).order_by("-timestamp").first()
        if last is None:
            self.stderr.write(self.style.ERROR("Base vide : lance d'abord 'python manage.py fetch_history --days 90'."))
            return

        gap = timezone.now() - last.timestamp
        needed_slots = int((gap + OVERLAP) / timedelta(minutes=15)) + 1
        try:
            if needed_slots <= MAX_RECENT_SLOTS:
                records = fetch_recent_records(max(REFRESH_SLOTS, needed_slots))
            else:
                start = (last.timestamp - OVERLAP).date()
                end = timezone.now().date() + timedelta(days=1)
                self.stdout.write(
                    f"Dernière mesure il y a {gap.days} j {gap.seconds // 3600} h : "
                    f"rattrapage du {start} au {end} (pagination)..."
                )
                records = fetch_history(start.isoformat(), end.isoformat())
        except (RteError, requests.RequestException, ValueError) as exc:
            self.stderr.write(self.style.ERROR(f"API RTE indisponible : {exc}"))
            return

        # "déjà vu" = ce qui est déjà en base sur la fenêtre couverte, pour ne réécrire que
        # les créneaux nouveaux ou révisés (comportement identique au producteur précédent)
        already_seen = {}
        if records:
            ts = parse_datetime(min(r["date_heure"] for r in records))
            if ts is not None:
                if is_naive(ts):
                    ts = make_aware(ts)
                rows = Measurement.objects.filter(timestamp__gte=ts).exclude(consommation__isnull=True)
                already_seen = {m.timestamp.isoformat(): m.consommation for m in rows}

        updates = select_updates(records, already_seen)
        services.upsert_measurements(updates)

        if updates:
            self.stdout.write(
                self.style.SUCCESS(
                    f"{len(updates)} relevé(s) écrit(s), du {updates[0]['date_heure']} au {updates[-1]['date_heure']}"
                )
            )
        else:
            self.stdout.write("Pas de nouvelle donnée.")
