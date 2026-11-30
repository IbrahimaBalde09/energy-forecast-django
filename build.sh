#!/usr/bin/env bash
# Build Render : dépendances, fichiers statiques, base de données, puis premier chargement
# des données et entraînement des modèles. Le disque du service gratuit est éphémère : la
# base livrée est celle construite ici, et le planificateur intégré rattrape ensuite le retard
# à chaque démarrage (voir energy/scheduler.py).
set -o errexit

pip install --upgrade pip
pip install -r requirements.txt

python manage.py collectstatic --no-input
python manage.py migrate --no-input

# Données et modèles : une API externe indisponible ne doit pas faire échouer le déploiement
# (le site démarre quand même, et le planificateur réessaiera).
run() { "$@" || echo "⚠️  Échec non bloquant : $*"; }
run python manage.py fetch_history --days "${HISTORY_DAYS:-60}"
run python manage.py fetch_weather --full
run python manage.py train_model
run python manage.py update_forecast
run python manage.py update_explanation
run python manage.py fetch_monthly_history
run python manage.py train_longterm

# Compte administrateur optionnel : DJANGO_SUPERUSER_USERNAME / _EMAIL / _PASSWORD
if [[ -n "${DJANGO_SUPERUSER_USERNAME:-}" && -n "${DJANGO_SUPERUSER_PASSWORD:-}" ]]; then
  run python manage.py createsuperuser --no-input
fi
