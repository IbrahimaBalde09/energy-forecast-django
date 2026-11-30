from django.contrib import admin

from .models import (
    AIExplanation,
    ForecastPrediction,
    LongTermModelRun,
    Measurement,
    MonthlyEnergy,
    TrainedModel,
    WeatherHourly,
)


@admin.register(Measurement)
class MeasurementAdmin(admin.ModelAdmin):
    list_display = ("timestamp", "consommation", "nucleaire", "eolien", "solaire", "hydraulique", "gaz")
    list_filter = ()
    date_hierarchy = "timestamp"
    ordering = ("-timestamp",)
    search_fields = ()


@admin.register(WeatherHourly)
class WeatherHourlyAdmin(admin.ModelAdmin):
    list_display = ("timestamp", "temperature_c", "updated_at")
    date_hierarchy = "timestamp"
    ordering = ("-timestamp",)


@admin.register(ForecastPrediction)
class ForecastPredictionAdmin(admin.ModelAdmin):
    list_display = ("target", "generated_at", "yhat", "yhat_lower", "yhat_upper")
    date_hierarchy = "target"
    ordering = ("-target",)


@admin.register(AIExplanation)
class AIExplanationAdmin(admin.ModelAdmin):
    list_display = ("generated_at", "mode", "explanation")

    def has_add_permission(self, request):
        return not AIExplanation.objects.exists()  # une seule ligne : pas d'ajout si elle existe déjà


@admin.register(TrainedModel)
class TrainedModelAdmin(admin.ModelAdmin):
    list_display = ("trained_at", "mape_percent", "rmse_mw", "use_weather", "promoted")
    list_filter = ("promoted", "use_weather")
    ordering = ("-trained_at",)


@admin.register(MonthlyEnergy)
class MonthlyEnergyAdmin(admin.ModelAdmin):
    list_display = (
        "month",
        "source",
        "coverage",
        "consommation",
        "nucleaire",
        "eolien",
        "solaire",
        "hydraulique",
        "gaz",
    )
    list_filter = ("source",)
    date_hierarchy = "month"
    ordering = ("-month",)


@admin.register(LongTermModelRun)
class LongTermModelRunAdmin(admin.ModelAdmin):
    list_display = ("trained_at", "history_start", "history_end", "months_of_history")
    ordering = ("-trained_at",)
