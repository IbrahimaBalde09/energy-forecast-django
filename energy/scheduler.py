"""
Tâches périodiques du projet, partagées entre deux façons de les lancer :

  - `python manage.py run_scheduler` : processus dédié, au premier plan (usage local) ;
  - `start_in_background()` : dans le processus web lui-même (gunicorn), activé par
    RUN_SCHEDULER_IN_WEB=true. Indispensable sur un hébergeur sans worker séparé (offre
    gratuite de Render) : un seul processus sert le site ET tient les données à jour.

Une seule définition des tâches : les deux modes ne peuvent jamais diverger.
"""

from __future__ import annotations

import logging
import threading
from datetime import date

from django.core.management import call_command

logger = logging.getLogger("scheduler")

_started = False
_start_lock = threading.Lock()


def run_safely(name, **kwargs):
    """Isole chaque tâche : une erreur dans l'une ne doit jamais arrêter le planificateur."""
    try:
        logger.info("Tâche '%s' démarrée", name)
        call_command(name, **kwargs)
    except Exception:
        logger.exception("Tâche '%s' en échec", name)


def refresh_longterm():
    """Prévision long terme : rafraîchit les agrégats mensuels récents (l'année en cours et la
    précédente, le temps que RTE consolide) puis réentraîne. Quelques secondes, une fois par jour."""
    run_safely("fetch_monthly_history", since=date.today().year - 1)
    run_safely("train_longterm")


def catch_up():
    """Au démarrage : rattrape tout retard (PC éteint, ou service gratuit mis en veille), puis
    recalcule immédiatement prévision et explication pour ne pas attendre le premier cycle."""
    run_safely("fetch_realtime")
    run_safely("fetch_weather")
    run_safely("update_forecast")
    run_safely("update_explanation")


def add_jobs(scheduler) -> None:
    scheduler.add_job(run_safely, "interval", minutes=1, args=["fetch_realtime"], id="fetch_realtime")
    scheduler.add_job(run_safely, "interval", minutes=60, args=["fetch_weather"], id="fetch_weather")
    scheduler.add_job(run_safely, "interval", minutes=15, args=["update_forecast"], id="update_forecast")
    scheduler.add_job(run_safely, "interval", minutes=15, args=["update_explanation"], id="update_explanation")
    scheduler.add_job(run_safely, "interval", minutes=60, args=["check_drift"], id="check_drift")
    scheduler.add_job(refresh_longterm, "cron", hour=3, minute=30, id="refresh_longterm")


def start_in_background() -> bool:
    """Démarre le planificateur dans un thread du processus courant (une seule fois).
    Le rattrapage initial tourne lui aussi en arrière-plan : le site répond tout de suite,
    avec un bandeau "données en retard" le temps que la collecte rattrape."""
    global _started
    with _start_lock:
        if _started:
            return False
        _started = True

    from apscheduler.schedulers.background import BackgroundScheduler

    scheduler = BackgroundScheduler(timezone="UTC", job_defaults={"coalesce": True, "max_instances": 1})
    add_jobs(scheduler)
    scheduler.start()
    threading.Thread(target=catch_up, name="scheduler-catch-up", daemon=True).start()
    logger.info("Planificateur démarré dans le processus web.")
    return True
