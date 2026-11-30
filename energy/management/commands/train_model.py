"""Entraîne le modèle, journalise le résultat dans TrainedModel, et ne promeut
(= déploie pour les prévisions) que si le MAPE du backtest passe le seuil.
Remplace mlops/train_and_log.py + MLflow de la version précédente."""

from django.core.management.base import BaseCommand
from django.utils.timezone import is_naive, make_aware

from energy import forecasting
from energy.model_store import save_as_active
from energy.models import TrainedModel


class Command(BaseCommand):
    help = "Entraîne le modèle de prévision et le promeut si sa qualité est suffisante."

    def add_arguments(self, parser):
        parser.add_argument("--backtest-days", type=int, default=7)
        parser.add_argument("--quality-threshold-mape", type=float, default=4.0)

    def handle(self, *args, **options):
        y = forecasting.series_from_measurements()
        if y.empty:
            self.stderr.write(self.style.ERROR("Aucune mesure en base. Lance d'abord fetch_history."))
            return
        self.stdout.write(f"{y.notna().sum()} mesures, du {y.index.min()} au {y.index.max()}")

        def on_progress(label, i, total):
            self.stdout.write(f"  backtest {label} : jour {i}/{total} entraîné...")

        temperature = forecasting.temperature_series_from_db()
        rte_forecast = forecasting.rte_forecast_series_from_db()
        self.stdout.write("Entraînement en cours (peut prendre une minute ou deux)...")
        bundle, report = forecasting.train_bundle(
            y,
            backtest_days=options["backtest_days"],
            temperature=temperature if len(temperature) else None,
            on_progress=on_progress,
            rte_forecast=rte_forecast if len(rte_forecast) else None,
        )
        base, weather = report["base"], report["weather"]
        chosen = bundle["backtest"]

        self.stdout.write(
            f"Backtest ({options['backtest_days']} j) sans météo : "
            f"MAPE {base['mape']:.2f}% | RMSE {base['rmse']:.0f} MW"
        )
        if weather is not None:
            verdict = "retenue" if report["use_weather"] else "non retenue (gain insuffisant)"
            self.stdout.write(f"Backtest avec météo : MAPE {weather['mape']:.2f}% -> météo {verdict}")
        else:
            self.stdout.write(f"Météo non utilisée ({report['weather_skipped_reason']})")

        if report["rte_mape"] is not None:
            delta = report["rte_mape"] - chosen["mape"]
            verdict = (
                f"on bat RTE de {delta:.2f} pt"
                if delta > 0
                else f"RTE est meilleur de {-delta:.2f} pt" if delta < 0 else "égalité"
            )
            self.stdout.write(
                f"Prévision officielle RTE (même période de test) : "
                f"MAPE {report['rte_mape']:.2f}% sur {report['rte_n_points']} points -> {verdict}"
            )
        else:
            self.stdout.write("Comparaison RTE : indisponible (colonne prevision_j1 absente sur cette période)")

        promoted = chosen["mape"] <= options["quality_threshold_mape"]
        trained_until = bundle["trained_until"]
        if is_naive(trained_until):
            trained_until = make_aware(trained_until)

        record = TrainedModel.objects.create(
            trained_until=trained_until,
            mape_percent=chosen["mape"],
            rmse_mw=chosen["rmse"],
            naive_weekly_mape_percent=base["naive_weekly_mape"],
            rte_mape_percent=report["rte_mape"],
            use_weather=bundle["use_weather"],
            promoted=promoted,
        )

        if promoted:
            save_as_active(bundle)
            record.model_file = "active_model.joblib"
            record.save()
            self.stdout.write(
                self.style.SUCCESS(
                    f"✅ Modèle promu (MAPE {chosen['mape']:.2f}% <= seuil {options['quality_threshold_mape']}%)"
                )
            )
        else:
            self.stdout.write(
                self.style.WARNING(
                    f"❌ Modèle NON promu (MAPE {chosen['mape']:.2f}% > seuil {options['quality_threshold_mape']}%). "
                    f"L'ancien modèle reste actif."
                )
            )
