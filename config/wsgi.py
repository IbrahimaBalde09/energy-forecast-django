"""
WSGI config for config project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.1/howto/deployment/wsgi/
"""

import os

from django.conf import settings
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

application = get_wsgi_application()

# En production sans worker séparé : le planificateur tourne dans ce processus web.
# (gunicorn doit alors être lancé avec UN SEUL worker, sinon chaque worker aurait le sien.)
if settings.RUN_SCHEDULER_IN_WEB:
    from energy.scheduler import start_in_background

    start_in_background()
