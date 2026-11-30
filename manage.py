#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""

import os
import sys

# Évite un appel système lent (et en échec sous Windows, d'où l'avertissement "Could not
# find the number of physical cores") que joblib/loky fait sinon à chaque entraînement.
# IMPORTANT : la valeur doit être STRICTEMENT INFÉRIEURE au nombre de cœurs détecté par
# l'OS (voir joblib.externals.loky.backend.context.cpu_count) — une valeur égale ne suffit
# pas à sauter cet appel, c'est l'erreur qu'avait la première version de ce correctif.
# Doit être positionné AVANT tout import de scikit-learn/joblib.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 4) - 1)))


def main():
    """Run administrative tasks."""
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
