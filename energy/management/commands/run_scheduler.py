"""
Lance TOUTES les tâches périodiques dans un seul processus en premier plan :
ingestion RTE, météo, prévision, explication IA, surveillance de dérive.

Remplace les 8 conteneurs Docker (producer, consumer, forecast-writer,
weather-collector, insight-writer, drift-monitor, + Kafka/Zookeeper qui ne
servaient qu'à les relier) par UN SEUL processus Python. C'est la pièce
centrale de la simplification : plus besoin de Docker pour que le projet
tourne en continu, une seule fenêtre de terminal à garder ouverte.

Les tâches elles-mêmes sont définies dans energy/scheduler.py (partagées avec le
mode "planificateur intégré au site", utilisé en production).

Usage :
    python manage.py run_scheduler
"""

import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from django.core.management.base import BaseCommand

from energy.scheduler import add_jobs, run_safely

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("scheduler")


class Command(BaseCommand):
    help = "Lance en continu les tâches périodiques (ingestion, prévision, explication IA, drift)."

    def handle(self, *args, **options):
        scheduler = BlockingScheduler(timezone="UTC", job_defaults={"coalesce": True, "max_instances": 1})

        # au démarrage : rattrapage automatique de toute la période manquante
        run_safely("fetch_realtime")
        run_safely("fetch_weather")

        add_jobs(scheduler)

        logger.info("Planificateur démarré. Ctrl+C pour arrêter.")
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("Arrêt du planificateur.")
