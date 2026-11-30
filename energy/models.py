"""
Modèles de données. Remplace les tables SQL brutes du projet précédent
(eco2mix_national, weather_hourly, forecast_predictions, ai_explanations)
par de vrais modèles Django : migrations versionnées, admin automatique,
requêtes via l'ORM au lieu de SQL écrit à la main.
"""

from django.db import models


class Measurement(models.Model):
    """Un relevé national éCO2mix (RTE) : consommation + mix énergétique, au pas de 15 min."""

    timestamp = models.DateTimeField(unique=True, db_index=True)
    consommation = models.FloatField(null=True, blank=True)
    prevision_j1 = models.FloatField(null=True, blank=True)
    prevision_j = models.FloatField(null=True, blank=True)
    fioul = models.FloatField(null=True, blank=True)
    charbon = models.FloatField(null=True, blank=True)
    gaz = models.FloatField(null=True, blank=True)
    nucleaire = models.FloatField(null=True, blank=True)
    eolien = models.FloatField(null=True, blank=True)
    solaire = models.FloatField(null=True, blank=True)
    hydraulique = models.FloatField(null=True, blank=True)
    pompage = models.FloatField(null=True, blank=True)
    bioenergies = models.FloatField(null=True, blank=True)
    ech_physiques = models.FloatField(null=True, blank=True)
    taux_co2 = models.FloatField(null=True, blank=True)
    inserted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-timestamp"]
        indexes = [models.Index(fields=["-timestamp"])]

    def __str__(self):
        return f"{self.timestamp:%Y-%m-%d %H:%M} — {self.consommation} MW"


class WeatherHourly(models.Model):
    """Température nationale horaire (Open-Meteo) : passé mesuré + prévisions à venir."""

    timestamp = models.DateTimeField(unique=True, db_index=True)
    temperature_c = models.FloatField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.timestamp:%Y-%m-%d %H:%M} — {self.temperature_c:.1f} °C"


class ForecastPrediction(models.Model):
    """Un point de prévision à 24 h, généré à l'instant `generated_at` pour l'instant `target`."""

    generated_at = models.DateTimeField(db_index=True)
    target = models.DateTimeField(db_index=True)
    yhat = models.FloatField()
    yhat_lower = models.FloatField()
    yhat_upper = models.FloatField()

    class Meta:
        ordering = ["target"]
        constraints = [models.UniqueConstraint(fields=["generated_at", "target"], name="unique_generation_target")]
        indexes = [models.Index(fields=["target"])]

    def __str__(self):
        return f"prévu {self.target:%Y-%m-%d %H:%M} : {self.yhat:.0f} MW (généré {self.generated_at:%H:%M})"


class AIExplanation(models.Model):
    """Dernière explication en langage naturel du dashboard (une seule ligne, toujours réécrite)."""

    generated_at = models.DateTimeField()
    mode = models.CharField(max_length=20, choices=[("template", "Gratuit (règles)"), ("ai", "IA (Claude)")])
    explanation = models.TextField()

    class Meta:
        verbose_name = "Explication IA"
        verbose_name_plural = "Explication IA"

    def __str__(self):
        return f"[{self.mode}] {self.explanation[:60]}…"

    def save(self, *args, **kwargs):
        self.pk = 1  # une seule ligne existe jamais : chaque sauvegarde écrase la précédente
        super().save(*args, **kwargs)


class TrainedModel(models.Model):
    """Historique des entraînements du modèle de prévision (remplace le suivi MLflow)."""

    trained_at = models.DateTimeField(auto_now_add=True)
    trained_until = models.DateTimeField(help_text="Dernière mesure vue à l'entraînement")
    mape_percent = models.FloatField()
    rmse_mw = models.FloatField()
    naive_weekly_mape_percent = models.FloatField()
    rte_mape_percent = models.FloatField(
        null=True,
        blank=True,
        help_text="MAPE de la prévision officielle RTE (J-1) sur la même période de test, pour comparaison directe",
    )
    use_weather = models.BooleanField(default=False)
    promoted = models.BooleanField(default=False, help_text="Déployé en production (sert les prévisions)")
    model_file = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ["-trained_at"]

    def __str__(self):
        statut = "✅ promu" if self.promoted else "rejeté"
        return f"{self.trained_at:%Y-%m-%d %H:%M} — MAPE {self.mape_percent:.2f}% ({statut})"


class MonthlyEnergy(models.Model):
    """Agrégat MENSUEL national (puissance moyenne en MW par filière), base de la prévision long terme.

    Stocker la puissance moyenne plutôt que l'énergie rend les mois comparables quelle que soit
    leur durée et la provenance des données (pas de 15 min ou 30 min) ; l'énergie du mois s'en
    déduit exactement : GWh = MW moyen × heures du mois / 1000 (voir `longterm.hours_in_month`)."""

    SOURCES = [
        ("cons-def", "RTE consolidé/définitif"),
        ("tr", "RTE temps réel"),
        ("local", "Agrégé depuis Measurement"),
    ]

    month = models.DateField(unique=True, db_index=True, help_text="Premier jour du mois")
    source = models.CharField(max_length=10, choices=SOURCES)
    coverage = models.FloatField(help_text="Part des pas de temps du mois effectivement mesurés (0–1)")
    consommation = models.FloatField(null=True, blank=True)
    nucleaire = models.FloatField(null=True, blank=True)
    eolien = models.FloatField(null=True, blank=True)
    solaire = models.FloatField(null=True, blank=True)
    hydraulique = models.FloatField(null=True, blank=True)
    gaz = models.FloatField(null=True, blank=True)
    bioenergies = models.FloatField(null=True, blank=True)
    fioul = models.FloatField(null=True, blank=True)
    charbon = models.FloatField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-month"]
        verbose_name = "Agrégat mensuel"
        verbose_name_plural = "Agrégats mensuels"

    def __str__(self):
        return f"{self.month:%Y-%m} [{self.source}] — {self.consommation or 0:.0f} MW moyens"


class LongTermModelRun(models.Model):
    """Historique des entraînements du modèle de prévision mensuelle (une ligne par entraînement)."""

    trained_at = models.DateTimeField(auto_now_add=True)
    history_start = models.DateField()
    history_end = models.DateField()
    months_of_history = models.IntegerField()
    metrics = models.JSONField(help_text="Par énergie : méthode retenue, erreur au backtest, référence naïve")

    class Meta:
        ordering = ["-trained_at"]
        verbose_name = "Entraînement long terme"
        verbose_name_plural = "Entraînements long terme"

    def __str__(self):
        periode = f"{self.history_start:%Y-%m} → {self.history_end:%Y-%m}"
        return f"{self.trained_at:%Y-%m-%d %H:%M} — {self.months_of_history} mois ({periode})"
