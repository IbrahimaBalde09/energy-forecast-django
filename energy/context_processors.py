"""État de la plateforme affiché dans le bandeau et la barre latérale de toutes les pages."""

from . import chatbot, services
from .models import LongTermModelRun, TrainedModel


def platform_status(request):
    """Collecte, modèle 24 h et modèle long terme : trois requêtes légères, une seule fois par page.

    Les routes JSON (/api/…) ne rendent pas de template : ce calcul ne les ralentit pas."""
    freshness = services.data_freshness()
    model_24h = TrainedModel.objects.filter(promoted=True).first()
    model_longterm = LongTermModelRun.objects.first()
    return {
        "platform": {
            "freshness": freshness,
            "model_24h": model_24h,
            "model_longterm": model_longterm,
            "chat_ai": chatbot.ai_enabled(),
            "all_ok": not freshness["stale"] and model_24h is not None and model_longterm is not None,
        }
    }
