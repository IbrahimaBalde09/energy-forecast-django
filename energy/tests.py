"""
Tests automatisés. Lancement : python manage.py test
"""

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from django.test import Client, TestCase, override_settings
from django.utils import timezone

from . import (
    ai_explain,
    chatbot,
    chatbot_tools,
    explainability,
    forecasting,
    longterm,
    longterm_explain,
    monthly_data,
    services,
    views,
)
from .model_store import save_longterm
from .models import ForecastPrediction, Measurement, MonthlyEnergy


def make_history(days=20):
    """Historique synthétique avec cycle journalier, utilisé par plusieurs tests."""
    idx = pd.date_range(end=timezone.now().replace(tzinfo=None), periods=days * 96, freq="15min")
    rng = np.random.default_rng(0)
    y = 45000 + 8000 * np.sin((idx.hour + idx.minute / 60 - 6) / 24 * 2 * np.pi) + rng.normal(0, 200, len(idx))
    return pd.Series(y, index=idx)


class ForecastingTests(TestCase):
    def test_lag_features_are_exact_offsets(self):
        y = make_history()
        f = forecasting.make_features(y)
        t = y.index[1000]
        self.assertEqual(f.loc[t, "lag_24h"], y.loc[t - pd.Timedelta(hours=24)])

    def test_features_never_use_future_values(self):
        y = make_history()
        t = y.index[1000]
        truncated = y.copy()
        truncated[truncated.index > t] = np.nan
        a = forecasting.make_features(y).loc[t, forecasting.FEATURES]
        b = forecasting.make_features(truncated).loc[t, forecasting.FEATURES]
        pd.testing.assert_series_equal(a, b)

    def test_backtest_is_accurate_on_regular_data(self):
        y = make_history()
        metrics = forecasting.backtest(y, days=3)
        self.assertLess(metrics["mape"], 5.0)

    def test_forecast_rejects_horizon_beyond_24h(self):
        y = make_history()
        bundle, _ = forecasting.train_bundle(y, backtest_days=2)
        with self.assertRaises(ValueError):
            forecasting.forecast_next(bundle, y, horizon_points=forecasting.MAX_HORIZON_POINTS + 1)

    def test_forecast_rejects_insufficient_history(self):
        y = make_history()
        bundle, _ = forecasting.train_bundle(y, backtest_days=2)
        with self.assertRaises(ValueError):
            forecasting.forecast_next(bundle, y.iloc[-3 * 96 :])


class AiExplainTests(TestCase):
    def test_template_mode_handles_missing_data(self):
        text = ai_explain.template_explain(
            last_consumption=None,
            forecast_points=[],
            mape_24h=None,
            evaluated_points=0,
            temperature_c=None,
            mix=None,
            used_weather=None,
        )
        self.assertIn("n'est pas disponible", text)

    def test_template_mode_produces_coherent_text(self):
        text = ai_explain.template_explain(
            last_consumption=47000,
            forecast_points=[{"ds": "t", "yhat": 43000}] * 30,
            mape_24h=1.8,
            evaluated_points=96,
            temperature_c=12.0,
            mix={"Nucléaire": 33000},
            used_weather=False,
        )
        self.assertIn("47000", text)
        self.assertIn("nucléaire", text.lower())

    def test_generate_explanation_defaults_to_free_mode_without_settings(self):
        # USE_AI_EXPLANATION=False par défaut (voir settings.py) : aucun appel réseau possible ici.
        text, mode = ai_explain.generate_explanation(
            last_consumption=40000,
            last_measured_at="t",
            forecast_points=[],
            mape_24h=None,
            evaluated_points=0,
            temperature_c=None,
            mix=None,
            used_weather=None,
        )
        self.assertEqual(mode, "template")
        self.assertTrue(text)


class ServicesTests(TestCase):
    def test_recent_accuracy_requires_minimum_points(self):
        now = timezone.now()
        for i in range(5):  # moins que le minimum (20)
            t = now - timezone.timedelta(minutes=15 * i)
            Measurement.objects.create(timestamp=t, consommation=40000.0)
            ForecastPrediction.objects.create(
                generated_at=t, target=t, yhat=41000.0, yhat_lower=40000.0, yhat_upper=42000.0
            )
        mape, n = services.recent_accuracy()
        self.assertIsNone(mape)
        self.assertEqual(n, 5)

    def test_recent_accuracy_computes_mape_above_threshold(self):
        now = timezone.now()
        for i in range(25):
            t = now - timezone.timedelta(minutes=15 * i)
            Measurement.objects.create(timestamp=t, consommation=40000.0)
            ForecastPrediction.objects.create(
                generated_at=t, target=t, yhat=44000.0, yhat_lower=40000.0, yhat_upper=48000.0  # +10 %
            )
        mape, n = services.recent_accuracy()
        self.assertEqual(n, 25)
        self.assertAlmostEqual(mape, 10.0, places=1)

    def test_latest_forecast_points_keeps_the_most_recent_generation(self):
        target = timezone.now()
        ForecastPrediction.objects.create(
            generated_at=target - timezone.timedelta(hours=2),
            target=target,
            yhat=100.0,
            yhat_lower=90.0,
            yhat_upper=110.0,
        )
        ForecastPrediction.objects.create(
            generated_at=target - timezone.timedelta(hours=1),
            target=target,
            yhat=200.0,
            yhat_lower=190.0,
            yhat_upper=210.0,
        )  # plus récente
        points = services.latest_forecast_points()
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].yhat, 200.0)


class ViewsTests(TestCase):
    def test_dashboard_loads_with_no_data(self):
        resp = Client().get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Prévision énergétique")

    def test_dashboard_loads_with_data(self):
        now = timezone.now()
        Measurement.objects.create(timestamp=now, consommation=45000.0, nucleaire=33000.0)
        resp = Client().get("/")
        self.assertEqual(resp.status_code, 200)

    def test_api_forecast_without_model_returns_503(self):
        resp = Client().get("/api/forecast")
        self.assertEqual(resp.status_code, 503)

    def test_api_explain_without_data_returns_503(self):
        resp = Client().get("/api/explain")
        self.assertEqual(resp.status_code, 503)

    def test_api_explain_returns_saved_explanation(self):
        from .models import AIExplanation

        AIExplanation.objects.create(generated_at=timezone.now(), mode="template", explanation="Test.")
        resp = Client().get("/api/explain")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["explanation"], "Test.")

    def test_api_dashboard_data_shape_without_data(self):
        """Doit toujours renvoyer une structure complète, même base vide (pas d'erreur 500)."""
        resp = Client().get("/api/dashboard-data")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("kpis", body)
        self.assertIn("chart_data", body)
        self.assertIsNone(body["kpis"]["last_value"])
        self.assertIsNone(body["explanation"])
        for key in ("consumption", "forecast", "mix", "temperature"):
            self.assertEqual(body["chart_data"][key], [])

    def test_api_dashboard_data_reflects_real_data(self):
        from .models import AIExplanation

        now = timezone.now()
        Measurement.objects.create(timestamp=now, consommation=47000.0, nucleaire=33000.0)
        AIExplanation.objects.create(generated_at=now, mode="template", explanation="Tout va bien.")

        resp = Client().get("/api/dashboard-data")
        body = resp.json()
        self.assertEqual(body["kpis"]["last_value"], 47000.0)
        self.assertEqual(body["explanation"]["text"], "Tout va bien.")
        self.assertEqual(len(body["chart_data"]["consumption"]), 1)

    def test_dashboard_and_api_dashboard_data_agree(self):
        """Les deux routes doivent partir de la même fonction : aucune divergence possible."""
        now = timezone.now()
        Measurement.objects.create(timestamp=now, consommation=45500.0)

        html = Client().get("/").content.decode("utf-8")
        api_value = Client().get("/api/dashboard-data").json()["kpis"]["last_value"]
        self.assertIn("45500", html)
        self.assertEqual(api_value, 45500.0)


class RteBenchmarkTests(TestCase):
    """Comparaison à la prévision officielle RTE (colonne prevision_j1)."""

    def test_backtest_computes_rte_mape_on_the_same_test_points(self):
        idx = pd.date_range("2026-01-01", periods=20 * 96, freq="15min")
        rng = np.random.default_rng(0)
        y = pd.Series(
            45000 + 8000 * np.sin((idx.hour + idx.minute / 60 - 6) / 24 * 2 * np.pi) + rng.normal(0, 200, len(idx)),
            index=idx,
        )
        rte = y + rng.normal(0, 900, len(idx))  # RTE délibérément moins précis que la vérité

        result = forecasting.backtest(y, days=3, rte_forecast=rte)
        self.assertIn("rte_mape", result)
        self.assertGreater(result["rte_n_points"], 0)
        self.assertGreater(result["rte_mape"], 0)

    def test_backtest_without_rte_forecast_omits_the_key(self):
        idx = pd.date_range("2026-01-01", periods=20 * 96, freq="15min")
        y = pd.Series(45000.0, index=idx)
        result = forecasting.backtest(y, days=3)
        self.assertNotIn("rte_mape", result)

    def test_rte_forecast_series_from_db_reads_prevision_j1(self):
        now = timezone.now().replace(microsecond=0)
        for i in range(5):
            Measurement.objects.create(
                timestamp=now - timezone.timedelta(minutes=15 * i), consommation=45000.0, prevision_j1=45500.0
            )
        series = forecasting.rte_forecast_series_from_db()
        self.assertEqual(len(series), 5)
        self.assertTrue((series == 45500.0).all())

    def test_rte_forecast_series_empty_when_no_prevision_stored(self):
        Measurement.objects.create(timestamp=timezone.now(), consommation=45000.0)  # prevision_j1 = None
        series = forecasting.rte_forecast_series_from_db()
        self.assertEqual(len(series), 0)

    def test_recent_accuracy_rte_matches_manual_computation(self):
        now = timezone.now()
        for actual, forecast in [(45000.0, 45450.0), (46000.0, 45540.0)]:  # 1% et ~1% d'écart
            Measurement.objects.create(timestamp=now, consommation=actual, prevision_j1=forecast)
            now -= timezone.timedelta(minutes=15)
        for _ in range(18):  # complète jusqu'au seuil minimum de points
            Measurement.objects.create(timestamp=now, consommation=45000.0, prevision_j1=45450.0)
            now -= timezone.timedelta(minutes=15)

        mape, n = services.recent_accuracy_rte(min_points=20)
        self.assertEqual(n, 20)
        self.assertAlmostEqual(mape, 1.0, delta=0.05)

    def test_recent_accuracy_rte_ignores_rows_without_either_value(self):
        now = timezone.now()
        Measurement.objects.create(timestamp=now, consommation=45000.0, prevision_j1=None)
        Measurement.objects.create(
            timestamp=now - timezone.timedelta(minutes=15), consommation=None, prevision_j1=45000.0
        )
        mape, n = services.recent_accuracy_rte(min_points=1)
        self.assertEqual(n, 0)
        self.assertIsNone(mape)

    def test_dashboard_data_exposes_rte_comparison(self):
        now = timezone.now()
        for _ in range(25):
            Measurement.objects.create(timestamp=now, consommation=45000.0, prevision_j1=45450.0)
            now -= timezone.timedelta(minutes=15)
        body = Client().get("/api/dashboard-data").json()
        self.assertAlmostEqual(body["kpis"]["mape_24h_rte"], 1.0, delta=0.05)


# Date FIXE et alignée sur le pas de 15 min : construire ces séries à partir de timezone.now() rendait
# le test dépendant de l'heure d'exécution (la météo n'était pas retenue pour certaines minutes).
WEATHER_TEST_END = pd.Timestamp("2026-03-01 12:00")


class ExplainabilityTests(TestCase):
    """Décomposition SHAP de la prochaine prévision (energy/explainability.py)."""

    def test_contributions_reconstruct_the_exact_prediction(self):
        """Le principe même de SHAP : base_value + somme(TOUTES les contributions) == prédiction,
        au centime près. On vérifie ça en sommant manuellement via le même explainer que le module,
        avant que explain_next_forecast() ne garde que le top N pour l'affichage."""
        y = make_history(days=30)
        bundle, _ = forecasting.train_bundle(y, backtest_days=3)

        import shap

        last = y.index.max()
        future_idx = pd.date_range(last + forecasting.STEP, periods=1, freq="15min")
        extended = pd.concat([y, pd.Series(np.nan, index=future_idx)])
        row = forecasting.make_features(extended).loc[future_idx, bundle["features"]]

        explainer = shap.TreeExplainer(bundle["model"])
        shap_values = np.asarray(explainer.shap_values(row)).reshape(-1)
        base_value = float(np.asarray(explainer.expected_value).ravel()[0])
        reconstructed = base_value + shap_values.sum()
        real_prediction = bundle["model"].predict(row)[0]
        self.assertAlmostEqual(reconstructed, real_prediction, places=4)

    def test_explain_next_forecast_without_weather(self):
        y = make_history(days=30)
        bundle, _ = forecasting.train_bundle(y, backtest_days=3)

        result = explainability.explain_next_forecast(bundle, y)
        self.assertFalse(result["used_weather"])
        self.assertLessEqual(len(result["contributions"]), 5)
        self.assertGreater(len(result["contributions"]), 0)
        for c in result["contributions"]:
            self.assertIn("feature", c)
            self.assertIn("value_display", c)
            self.assertIsInstance(c["contribution_mw"], float)
        # triée par importance décroissante (valeur absolue)
        magnitudes = [abs(c["contribution_mw"]) for c in result["contributions"]]
        self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))

    def test_explain_next_forecast_with_weather_when_retained(self):
        rng = np.random.default_rng(1)
        idx = pd.date_range(end=WEATHER_TEST_END, periods=30 * 96, freq="15min")
        day_offset = np.cumsum(rng.normal(0, 2.5, 34))
        hours = pd.date_range(idx[0].floor("h"), periods=34 * 24, freq="h")
        temp_hourly = pd.Series(15 + day_offset[np.arange(len(hours)) // 24], index=hours)
        temp_15 = temp_hourly.reindex(temp_hourly.index.union(idx)).interpolate(method="time").reindex(idx)
        y = pd.Series(45000 - 900 * (temp_15 - 15) + rng.normal(0, 200, len(idx)), index=idx)

        bundle, _ = forecasting.train_bundle(y, backtest_days=3, temperature=temp_hourly)
        self.assertTrue(bundle["use_weather"])  # la météo doit être retenue, sinon le test ne prouve rien

        result = explainability.explain_next_forecast(bundle, y, temperature=temp_hourly)
        self.assertTrue(result["used_weather"])
        feature_names = [c["feature"] for c in result["contributions"]]
        self.assertTrue(any("empérature" in f for f in feature_names))

    def test_explain_next_forecast_falls_back_without_temperature(self):
        """Même si le modèle préfère la météo, ne pas lui en fournir ne doit jamais planter :
        repli silencieux sur le modèle sans météo (même logique que forecast_next)."""
        rng = np.random.default_rng(1)
        idx = pd.date_range(end=WEATHER_TEST_END, periods=30 * 96, freq="15min")
        hours = pd.date_range(idx[0].floor("h"), periods=34 * 24, freq="h")
        day_offset = np.cumsum(rng.normal(0, 2.5, 34))
        temp_hourly = pd.Series(15 + day_offset[np.arange(len(hours)) // 24], index=hours)
        temp_15 = temp_hourly.reindex(temp_hourly.index.union(idx)).interpolate(method="time").reindex(idx)
        y = pd.Series(45000 - 900 * (temp_15 - 15) + rng.normal(0, 200, len(idx)), index=idx)

        bundle, _ = forecasting.train_bundle(y, backtest_days=3, temperature=temp_hourly)
        result = explainability.explain_next_forecast(bundle, y, temperature=None)
        self.assertFalse(result["used_weather"])

    def test_explain_next_forecast_raises_on_insufficient_history(self):
        y = make_history(days=30)
        bundle, _ = forecasting.train_bundle(y, backtest_days=3)
        with self.assertRaises(explainability.ExplainabilityError):
            explainability.explain_next_forecast(bundle, y.iloc[-3 * 96 :])

    def test_value_display_formats_each_feature_type(self):
        self.assertEqual(explainability._format_value("hour", 13.5), "13h30")
        self.assertEqual(explainability._format_value("is_weekend", 1), "oui")
        self.assertEqual(explainability._format_value("is_weekend", 0), "non")
        self.assertEqual(explainability._format_value("dow", 5), "samedi")
        self.assertIn("°C", explainability._format_value("temp", 18.456))
        self.assertIn("MW", explainability._format_value("lag_24h", 45231))


# --------------------------------------------------------------------------
# Prévision long terme (mensuelle) et justification de chaque valeur
# --------------------------------------------------------------------------
def make_monthly(start="2014-01-01", end="2026-09-01", seed=0):
    """Historique mensuel synthétique (MW moyens) : saisonnalité hivernale, tendances, solaire multiplicatif."""
    idx = pd.date_range(start, end, freq="MS")
    rng = np.random.default_rng(seed)
    t = np.arange(len(idx))
    winter = np.cos((idx.month.to_numpy() - 1) / 12 * 2 * np.pi)
    return pd.DataFrame(
        {
            "consommation": 54000 - 25 * t + 12000 * winter + rng.normal(0, 600, len(t)),
            "solaire": (300 + 25 * t) * (1 - 0.6 * winter) * np.exp(rng.normal(0, 0.04, len(t))),
            "charbon": np.clip(3000 - 22 * t + 800 * winter, 0, None) + np.abs(rng.normal(0, 30, len(t))),
        },
        index=idx,
    )


class LongTermModelTests(TestCase):
    def test_components_sum_exactly_to_prediction_additive_and_multiplicative(self):
        s = make_monthly()["solaire"]
        for form in ("add", "mult"):
            fit = longterm.fit_series(s, longterm.Config(form, None, True, True))
            for h in (1, 7, 30):
                comp = longterm.predict_components(fit, longterm.add_months(s.index.max(), h))
                self.assertAlmostEqual(sum(comp["parts_mw"].values()), comp["mw"], places=6)

    def test_seasonal_effects_sum_to_zero_so_base_is_a_neutral_level(self):
        fit = longterm.fit_series(make_monthly()["consommation"], longterm.Config("add", None, True, False))
        self.assertAlmostEqual(fit["season"].sum(), 0.0, places=6)
        self.assertGreater(fit["season"][0], 0)  # janvier au-dessus de la moyenne (chauffage)
        self.assertLess(fit["season"][6], 0)  # juillet en dessous

    def test_floor_keeps_production_non_negative_and_sum_exact(self):
        s = make_monthly()["charbon"]
        fit = longterm.fit_series(s, longterm.Config("add", None, True, False))
        comp = longterm.predict_components(fit, longterm.add_months(s.index.max(), 100))
        self.assertGreaterEqual(comp["mw"], 0)
        self.assertAlmostEqual(sum(comp["parts_mw"].values()), comp["mw"], places=6)

    def test_multiplicative_form_rejected_on_non_positive_values(self):
        s = make_monthly()["consommation"].copy()
        s.iloc[5] = 0
        with self.assertRaises(ValueError):
            longterm.fit_series(s, longterm.Config("mult", None, True, False))

    def test_fit_requires_two_years(self):
        with self.assertRaises(ValueError):
            longterm.fit_series(make_monthly()["consommation"].iloc[-20:], longterm.FALLBACK_CONFIG)

    def test_backtest_never_sees_the_future(self):
        """Altérer les données APRÈS une origine ne doit pas changer la prévision faite depuis cette origine."""
        s = make_monthly()["consommation"]
        cfg = longterm.Config("add", 5, True, True)
        origin = len(s) - 12
        altered = s.copy()
        altered.iloc[origin:] *= 3
        a = longterm.fit_series(s.iloc[:origin], cfg)
        b = longterm.fit_series(altered.iloc[:origin], cfg)
        target = s.index[origin + 3]
        self.assertEqual(longterm.predict_components(a, target)["mw"], longterm.predict_components(b, target)["mw"])

    def test_selected_model_beats_naive_and_picks_multiplicative_for_solar(self):
        bundle = longterm.train_bundle(make_monthly())
        for energy in ("consommation", "solaire"):
            bt = bundle["energies"][energy]["backtest"]
            self.assertLess(bt["wape"], bt["naive_wape"], energy)
        self.assertEqual(bundle["energies"]["solaire"]["config"]["form"], "mult")

    def test_target_months_validation(self):
        bundle = longterm.train_bundle(make_monthly())
        self.assertEqual(longterm.target_months(bundle, months=3)[0], pd.Timestamp("2026-10-01"))
        self.assertEqual(len(longterm.target_months(bundle, year=2030)), 12)
        with self.assertRaises(ValueError):
            longterm.target_months(bundle, year=2026 + longterm.MAX_YEARS_AHEAD + 1)
        with self.assertRaises(ValueError):
            longterm.target_months(bundle, months=0)

    def test_year_with_measured_months_mixes_observed_and_predicted(self):
        bundle = longterm.train_bundle(make_monthly())
        points = longterm.forecast_energy(bundle["energies"]["consommation"], longterm.target_months(bundle, year=2026))
        self.assertEqual([p["observed"] for p in points], [True] * 9 + [False] * 3)

    def test_interval_widens_beyond_backtest_horizon(self):
        bands = {"1-3": (-0.02, 0.02), "4-6": (-0.03, 0.03), "7-12": (-0.04, 0.04)}
        lo12, hi12 = longterm.band_for_horizon(bands, 12)
        lo48, hi48 = longterm.band_for_horizon(bands, 48)
        self.assertAlmostEqual(hi48, hi12 * 2)
        self.assertAlmostEqual(lo48, lo12 * 2)


class LongTermExplainTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.bundle = longterm.train_bundle(make_monthly())

    def test_payload_components_reconstruct_each_value(self):
        payload = longterm_explain.build_forecast_payload(self.bundle, ["consommation", "solaire"], year=2027)
        for energy in payload["energies"].values():
            for p in energy["points"]:
                self.assertAlmostEqual(sum(c["gwh"] for c in p["components"]), p["gwh"], delta=0.5)
                self.assertLessEqual(p["gwh_lower"], p["gwh"])
                self.assertGreaterEqual(p["gwh_upper"], p["gwh"])

    def test_justification_quotes_the_same_numbers_as_the_table(self):
        payload = longterm_explain.build_forecast_payload(self.bundle, ["solaire"], months=6)
        for p in payload["energies"]["solaire"]["points"]:
            self.assertIn(longterm_explain._fmt(p["gwh"]) + " GWh prévus", p["justification"])
            self.assertIn("backtest", p["justification"])
            self.assertIn("normales saisonnières", p["justification"])

    def test_half_up_rounding_matches_browser(self):
        self.assertEqual(longterm_explain._fmt(6344.5), "6 345")
        self.assertEqual(longterm_explain._fmt(1234.25, 1), "1 234,3")

    def test_small_seasonal_effect_gets_no_physical_cause(self):
        fit = self.bundle["energies"]["consommation"]["fit"]
        month = int(np.argmin(np.abs(fit["season"]))) + 1  # le mois le plus « neutre »
        target = pd.Timestamp(year=2027, month=month, day=1)
        point = longterm.forecast_energy(self.bundle["energies"]["consommation"], [target])[0]
        comps = longterm_explain.component_details("consommation", self.bundle["energies"]["consommation"], point)
        season = next(c for c in comps if c["key"] == "season")
        if abs(longterm.season_pct(fit, month)) < longterm_explain.SEASON_NEUTRAL_PCT:
            self.assertIn("pas d'effet saisonnier marqué", season["detail"])

    def test_annual_summary_compares_to_last_full_year(self):
        payload = longterm_explain.build_forecast_payload(self.bundle, ["consommation"], year=2027)
        ref = payload["energies"]["consommation"]["summary"]["reference_year"]
        self.assertEqual(ref["year"], 2025)

    @override_settings(USE_AI_EXPLANATION=False, ANTHROPIC_API_KEY="")
    def test_ai_analysis_defaults_to_free_mode(self):
        payload = longterm_explain.build_forecast_payload(self.bundle, ["solaire"], months=3)
        text, mode = longterm_explain.generate_ai_analysis(payload["energies"]["solaire"])
        self.assertEqual(mode, "template")
        self.assertIn("Solaire en", text)

    @override_settings(USE_AI_EXPLANATION=True, ANTHROPIC_API_KEY="sk-test")
    def test_ai_analysis_uses_claude_then_falls_back_on_error(self):
        payload = longterm_explain.build_forecast_payload(self.bundle, ["charbon"], months=2)
        energy = payload["energies"]["charbon"]
        with mock.patch.object(longterm_explain.ai_explain, "explain", return_value="Analyse Claude") as m:
            self.assertEqual(longterm_explain.generate_ai_analysis(energy), ("Analyse Claude", "ai"))
            self.assertIn("UNIQUEMENT les chiffres fournis", m.call_args.kwargs["system"])
        payload = longterm_explain.build_forecast_payload(
            self.bundle, ["charbon"], months=1
        )  # autre prompt : pas de cache
        with mock.patch.object(
            longterm_explain.ai_explain, "explain", side_effect=longterm_explain.ai_explain.ExplainError("quota")
        ):
            _, mode = longterm_explain.generate_ai_analysis(payload["energies"]["charbon"])
        self.assertEqual(mode, "template")


class MonthlyDataTests(TestCase):
    def test_parse_rows_computes_coverage_by_step(self):
        rows = [{"annee": 2025, "mois": 2, "n": 672, "consommation": 50000.0}]  # février 2025, pas de 30 min
        rec = monthly_data.parse_monthly_rows(rows, ["consommation"], "cons-def", 30)[0]
        self.assertEqual(rec["month"], date(2025, 2, 1))
        self.assertAlmostEqual(rec["coverage"], 0.5)

    def test_merge_prefers_consolidated_unless_much_less_covered(self):
        m = date(2025, 1, 1)
        recs = [
            {"month": m, "source": "tr", "coverage": 1.0},
            {"month": m, "source": "cons-def", "coverage": 0.99},
        ]
        self.assertEqual(monthly_data.merge_sources(recs)[0]["source"], "cons-def")
        recs[1]["coverage"] = 0.4
        self.assertEqual(monthly_data.merge_sources(recs)[0]["source"], "tr")

    def test_save_never_downgrades_a_better_source(self):
        m = date(2025, 1, 1)
        base = {f: None for f in monthly_data.ENERGY_FIELDS}
        monthly_data.save_monthly([{**base, "month": m, "source": "cons-def", "coverage": 1.0, "consommation": 1.0}])
        monthly_data.save_monthly([{**base, "month": m, "source": "local", "coverage": 1.0, "consommation": 2.0}])
        self.assertEqual(MonthlyEnergy.objects.get(month=m).consommation, 1.0)

    def test_local_aggregation_and_low_coverage_exclusion(self):
        ts = pd.date_range("2025-03-01", periods=96 * 3, freq="15min", tz="Europe/Paris")
        Measurement.objects.bulk_create(
            [Measurement(timestamp=t.to_pydatetime(), consommation=40000.0, nucleaire=30000.0) for t in ts]
        )
        recs = monthly_data.aggregate_local_measurements()
        self.assertEqual(len(recs), 1)
        self.assertAlmostEqual(recs[0]["consommation"], 40000.0)
        self.assertAlmostEqual(recs[0]["coverage"], 3 / 31)
        monthly_data.save_monthly(recs)
        self.assertTrue(monthly_data.monthly_frame_from_db().empty)  # 3 jours sur 31 : exclu de l'apprentissage

    def test_fetch_year_asks_the_server_to_aggregate_in_paris_time(self):
        response = mock.Mock(status_code=200)
        response.json.return_value = {"results": [{"annee": 2024, "mois": 1, "n": 1488, "consommation": 60000}]}
        with mock.patch.object(monthly_data.requests, "get", return_value=response) as get:
            recs = monthly_data.fetch_monthly_year(monthly_data.DATASET_DEF, 2024, ["consommation"])
        params = get.call_args.kwargs["params"]
        self.assertIn("group_by", params)
        self.assertEqual(params["timezone"], "Europe/Paris")
        self.assertIn("avg(consommation)", params["select"])
        self.assertAlmostEqual(recs[0]["coverage"], 1.0)


class LongTermViewsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.override = override_settings(MODEL_DIR=Path(self.tmp.name))
        self.override.enable()
        self.client = Client()

    def tearDown(self):
        self.override.disable()
        self.tmp.cleanup()

    def test_without_model_api_returns_503_and_page_explains_what_to_run(self):
        self.assertEqual(self.client.get("/api/longterm-forecast").status_code, 503)
        self.assertEqual(self.client.get("/api/longterm-explain?energy=solaire").status_code, 503)
        page = self.client.get("/prevision-long-terme/")
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "fetch_monthly_history")

    def test_with_model(self):
        save_longterm(longterm.train_bundle(make_monthly()))
        r = self.client.get("/api/longterm-forecast?year=2027&energies=solaire")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(list(body["energies"]), ["solaire"])
        self.assertEqual(len(body["energies"]["solaire"]["points"]), 12)
        self.assertEqual(self.client.get("/api/longterm-forecast?months=6").json()["months"], 6)
        for bad in ("months=3&year=2027", "months=abc", "year=1990", "energies=petrole"):
            self.assertEqual(self.client.get("/api/longterm-forecast?" + bad).status_code, 400, bad)
        r = self.client.get("/api/longterm-explain?energy=consommation&months=2")
        self.assertEqual(r.status_code, 200)
        self.assertIn(r.json()["mode"], ("template", "ai"))
        self.assertEqual(self.client.get("/api/longterm-explain?energy=inconnue").status_code, 400)
        self.assertContains(self.client.get("/prevision-long-terme/"), "Fiabilité du modèle")


# --------------------------------------------------------------------------
# Collecte arrêtée : rattrapage automatique et dashboard explicite
# --------------------------------------------------------------------------
class StaleDataTests(TestCase):
    def _measure(self, ts, value=45000.0):
        return Measurement.objects.create(timestamp=ts, consommation=value, nucleaire=33000.0)

    def test_freshness_flags_a_collection_stopped_for_days(self):
        self._measure(timezone.now() - timezone.timedelta(days=3))
        f = services.data_freshness()
        self.assertTrue(f["stale"])
        self.assertGreaterEqual(f["age_minutes"], 3 * 24 * 60)

    def test_freshness_tolerates_normal_rte_publication_delay(self):
        self._measure(timezone.now() - timezone.timedelta(minutes=50))
        self.assertFalse(services.data_freshness()["stale"])

    def test_dashboard_shows_last_available_day_when_collection_stopped(self):
        """Le cas de la capture : données arrêtées depuis 3 jours -> graphiques NON vides + alerte."""
        last = timezone.now() - timezone.timedelta(days=3)
        for k in range(8):
            self._measure(last - timezone.timedelta(minutes=15 * k), 44000.0 + k)
        body = Client().get("/api/dashboard-data").json()
        self.assertTrue(body["freshness"]["stale"])
        self.assertEqual(len(body["chart_data"]["consumption"]), 8)
        self.assertEqual(len(body["chart_data"]["mix"]), 8)
        html = Client().get("/").content.decode()
        self.assertIn("données en retard", html)
        self.assertNotIn('id="staleBanner" role="status" hidden', html)

    def test_dashboard_stays_live_when_data_is_fresh(self):
        self._measure(timezone.now() - timezone.timedelta(minutes=20))
        html = Client().get("/").content.decode()
        self.assertIn("en direct", html)
        self.assertIn('id="staleBanner" role="status" hidden', html)

    def _api_row(self, ts):
        return {"date_heure": ts.isoformat(), "consommation": 46000.0, "nucleaire": 35000.0}

    def test_fetch_realtime_backfills_a_multi_day_gap(self):
        from django.core.management import call_command

        last = timezone.now() - timezone.timedelta(days=3)
        self._measure(last)
        missing = [self._api_row(last + timezone.timedelta(minutes=15 * k)) for k in range(1, 4 * 96)]
        with (
            mock.patch("energy.management.commands.fetch_realtime.fetch_history", return_value=missing) as hist,
            mock.patch("energy.management.commands.fetch_realtime.fetch_recent_records") as recent,
        ):
            call_command("fetch_realtime", stdout=mock.Mock())
        hist.assert_called_once()  # plus de 100 créneaux manquants : pagination sur toute la période
        recent.assert_not_called()
        self.assertEqual(Measurement.objects.count(), 4 * 96)

    def test_fetch_realtime_reads_enough_slots_for_a_short_gap(self):
        from django.core.management import call_command

        self._measure(timezone.now() - timezone.timedelta(hours=10))
        with mock.patch("energy.management.commands.fetch_realtime.fetch_recent_records", return_value=[]) as recent:
            call_command("fetch_realtime", stdout=mock.Mock())
        self.assertGreaterEqual(recent.call_args.args[0], 10 * 4)  # 10 h = 40 créneaux au minimum

    def test_explanation_warns_when_data_is_stale(self):
        from django.core.management import call_command

        from .models import AIExplanation

        self._measure(timezone.now() - timezone.timedelta(days=3))
        call_command("update_explanation", stdout=mock.Mock())
        self.assertTrue(AIExplanation.objects.get(pk=1).explanation.startswith("Attention : aucune nouvelle mesure"))


class DeploymentTests(TestCase):
    """Ce dont dépend la mise en production (sonde de santé, planificateur intégré au site)."""

    def test_healthz_reports_status_without_data(self):
        body = Client().get("/healthz").json()
        self.assertEqual(body["status"], "ok")
        self.assertIsNone(body["last_measurement"])
        self.assertTrue(body["data_stale"])

    def test_healthz_reports_fresh_data(self):
        Measurement.objects.create(timestamp=timezone.now(), consommation=45000.0)
        body = Client().get("/healthz").json()
        self.assertFalse(body["data_stale"])
        self.assertEqual(body["data_age_minutes"], 0)

    def test_scheduler_registers_every_periodic_task(self):
        from apscheduler.schedulers.background import BackgroundScheduler

        from . import scheduler as energy_scheduler

        sched = BackgroundScheduler(timezone="UTC")
        energy_scheduler.add_jobs(sched)
        self.assertEqual(
            {job.id for job in sched.get_jobs()},
            {
                "fetch_realtime",
                "fetch_weather",
                "update_forecast",
                "update_explanation",
                "check_drift",
                "refresh_longterm",
            },
        )

    def test_background_scheduler_starts_only_once(self):
        from . import scheduler as energy_scheduler

        fake = mock.MagicMock()
        with (
            mock.patch.object(energy_scheduler, "_started", False),
            mock.patch("apscheduler.schedulers.background.BackgroundScheduler", return_value=fake),
            mock.patch.object(energy_scheduler, "catch_up"),
        ):
            self.assertTrue(energy_scheduler.start_in_background())
            self.assertFalse(energy_scheduler.start_in_background())
        fake.start.assert_called_once()

    def test_failing_task_never_stops_the_scheduler(self):
        from . import scheduler as energy_scheduler

        with mock.patch.object(energy_scheduler, "call_command", side_effect=RuntimeError("API down")):
            energy_scheduler.run_safely("fetch_realtime")  # ne doit pas lever


class LongTermRegressionTests(TestCase):
    def test_energy_falling_to_zero_is_still_forecast(self):
        """Régression : le charbon, tombé à 0 MW ces derniers mois, était ignoré. La variante
        multiplicative gagnait le backtest (qui ne voit pas les derniers mois) puis échouait
        sur l'historique complet, ce qui faisait abandonner toute l'énergie."""
        idx = pd.date_range("2016-01-01", periods=120, freq="MS")
        values = np.asarray(800 + 300 * np.cos((idx.month - 1) / 12 * 2 * np.pi), dtype=float)
        values[-2:] = 0.0  # fermeture des dernières centrales
        trained = longterm.train_energy(pd.Series(values, index=idx))
        self.assertEqual(trained["config"]["form"], "add")
        self.assertGreater(trained["candidates_tested"], 0)

    def test_current_month_is_never_treated_as_complete(self):
        """Régression : le 30 novembre, novembre couvert à 98 % était affiché comme « dernier mois
        complet mesuré » et n'était donc plus prévu."""
        for month in (10, 11):
            MonthlyEnergy.objects.create(month=date(2026, month, 1), consommation=45000.0, coverage=0.98, source="tr")
        frame = monthly_data.monthly_frame_from_db(today=date(2026, 11, 30))
        self.assertEqual([ts.month for ts in frame.index], [10])
        frame = monthly_data.monthly_frame_from_db(today=date(2026, 12, 1))
        self.assertEqual([ts.month for ts in frame.index], [10, 11])


# --------------------------------------------------------------------------
# Assistant conversationnel
# --------------------------------------------------------------------------
class ChatbotOfflineTests(TestCase):
    """Mode gratuit : détection d'intention + outils, sans aucun appel réseau."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.override = override_settings(MODEL_DIR=Path(cls.tmp.name))
        cls.override.enable()
        save_longterm(longterm.train_bundle(make_monthly()))

    @classmethod
    def tearDownClass(cls):
        cls.override.disable()
        cls.tmp.cleanup()
        super().tearDownClass()

    def ask(self, question):
        result = chatbot.answer(question)
        self.assertEqual(result["mode"], "template")
        return result

    def test_greeting_lists_what_the_assistant_can_do(self):
        r = self.ask("Bonjour")
        self.assertIn("Combien de solaire en 2027", r["answer"])
        self.assertEqual(r["tools"], [])

    def test_current_situation_uses_real_measurement(self):
        Measurement.objects.create(timestamp=timezone.now(), consommation=61234.0, nucleaire=40000.0, solaire=2000.0)
        r = self.ask("Quelle est la consommation en ce moment ?")
        self.assertEqual(r["tools"], ["situation_actuelle"])
        self.assertIn("61 234 MW", r["answer"])

    def test_future_year_gives_long_term_forecast(self):
        r = self.ask("Combien de solaire en 2027 ?")
        self.assertEqual(r["tools"], ["prevision_long_terme"])
        self.assertIn("Solaire sur l'année 2027", r["answer"])
        self.assertIn("janvier 2027", r["answer"])

    def test_specific_month_returns_its_justification(self):
        r = self.ask("Pourquoi autant de solaire en juillet 2027 ?")
        self.assertTrue(r["answer"].startswith("Solaire en juillet 2027"))
        self.assertIn("fourchette", r["answer"])
        self.assertNotIn("janvier 2027", r["answer"])

    def test_past_year_gives_measured_history(self):
        for month in range(1, 13):
            MonthlyEnergy.objects.create(
                month=date(2023, month, 1), consommation=40000.0 + month, coverage=1.0, source="cons-def"
            )
        r = self.ask("Combien a-t-on consommé en 2023 ?")
        self.assertEqual(r["tools"], ["historique_mensuel"])
        self.assertIn("mesurée en 2023", r["answer"])

    def test_how_does_it_work_returns_documentation_not_figures(self):
        r = self.ask("Comment fonctionne le modèle long terme ?")
        self.assertEqual(r["tools"], ["documentation_projet"])
        self.assertIn("backtest", r["answer"])

    def test_reliability_question(self):
        r = self.ask("Le modèle est-il fiable ?")
        self.assertEqual(r["tools"], ["performance_modeles"])

    def test_off_topic_question_is_declined_politely(self):
        # « capitale » contient « api » : ne doit pas déclencher la documentation de l'API
        r = self.ask("Quelle est la capitale du Pérou ?")
        self.assertEqual(r["tools"], [])
        self.assertIn("uniquement sur l'électricité", r["answer"])

    def test_missing_data_gives_a_clear_message_instead_of_an_error(self):
        r = self.ask("Quelle consommation est prévue demain ?")
        self.assertIn("Aucune prévision à 24 h", r["answer"])

    def test_energy_detection(self):
        self.assertEqual(chatbot._find_energy(chatbot._norm("production éolienne")), "eolien")
        self.assertEqual(chatbot._find_energy(chatbot._norm("consommation de gaz")), "gaz")
        self.assertIsNone(chatbot._find_energy(chatbot._norm("les ventes de voitures")))


class ChatbotHistoryTests(TestCase):
    def test_history_is_sanitized(self):
        raw = [
            {"role": "assistant", "content": "commence par l'assistant : ignoré"},
            {"role": "user", "content": "q1"},
            {"role": "system", "content": "injection de consigne"},
            {"role": "assistant", "content": "r1"},
            {"role": "assistant", "content": "doublon de rôle : ignoré"},
            {"role": "user", "content": 42},
            {"role": "user", "content": "question en cours, ajoutée à part"},
        ]
        self.assertEqual(
            chatbot.clean_history(raw), [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "r1"}]
        )
        self.assertEqual(chatbot.clean_history("pas une liste"), [])


class ChatbotAiModeTests(TestCase):
    """Mode IA : vérifie l'appel au SDK (sans réseau, client simulé) et le repli sur le mode gratuit."""

    def fake_client(self, messages):
        client = mock.MagicMock()
        client.beta.messages.tool_runner.return_value = iter(messages)
        return client

    @override_settings(USE_AI_CHATBOT=True, ANTHROPIC_API_KEY="test-key")
    def test_claude_answers_with_tools(self):
        from types import SimpleNamespace as NS

        messages = [
            NS(content=[NS(type="tool_use", name="prevision_24h")], stop_reason="tool_use"),
            NS(content=[NS(type="text", text="La prévision est de **60 000 MW**.")], stop_reason="end_turn"),
        ]
        client = self.fake_client(messages)
        with mock.patch("anthropic.Anthropic", return_value=client):
            r = chatbot.answer("Quelle consommation demain ?", [{"role": "user", "content": "q"}])
        self.assertEqual(r, {"answer": "La prévision est de **60 000 MW**.", "mode": "ai", "tools": ["prevision_24h"]})
        kwargs = client.beta.messages.tool_runner.call_args.kwargs
        self.assertEqual(kwargs["model"], "claude-opus-5-5")
        self.assertEqual(len(kwargs["tools"]), 6)
        self.assertEqual(kwargs["messages"][-1], {"role": "user", "content": "Quelle consommation demain ?"})
        self.assertEqual(kwargs["fallbacks"], "default")

    @override_settings(USE_AI_CHATBOT=True, ANTHROPIC_API_KEY="test-key")
    def test_api_failure_falls_back_to_free_mode(self):
        client = mock.MagicMock()
        client.beta.messages.tool_runner.side_effect = RuntimeError("quota dépassé")
        with mock.patch("anthropic.Anthropic", return_value=client):
            r = chatbot.answer("Bonjour")
        self.assertEqual(r["mode"], "template")

    @override_settings(USE_AI_CHATBOT=True, ANTHROPIC_API_KEY="test-key")
    def test_refusal_falls_back_to_free_mode(self):
        from types import SimpleNamespace as NS

        client = self.fake_client([NS(content=[], stop_reason="refusal")])
        with mock.patch("anthropic.Anthropic", return_value=client):
            r = chatbot.answer("Bonjour")
        self.assertEqual(r["mode"], "template")

    def test_tool_errors_are_returned_to_claude_as_readable_json(self):
        out = json.loads(chatbot._as_json(chatbot_tools.documentation, "inconnu"))
        self.assertIn("Sujet inconnu", out["erreur"])


@override_settings(CHATBOT_RATE_LIMIT=3)
class ChatApiTests(TestCase):
    def setUp(self):
        from django.core.cache import cache

        cache.clear()

    def post(self, body, client=None):
        return (client or Client()).post("/api/chat", data=json.dumps(body), content_type="application/json")

    def test_answers_a_question(self):
        r = self.post({"question": "Bonjour", "history": []})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "template")

    def test_rejects_invalid_requests(self):
        self.assertEqual(Client().get("/api/chat").status_code, 405)
        self.assertEqual(self.post({"question": "   "}).status_code, 400)
        self.assertEqual(self.post({"question": "x" * (chatbot.MAX_QUESTION_CHARS + 1)}).status_code, 400)
        self.assertEqual(self.post(["pas", "un", "objet"]).status_code, 400)
        bad_json = Client().post("/api/chat", data="{", content_type="application/json")
        self.assertEqual(bad_json.status_code, 400)

    def test_rate_limit_per_ip(self):
        codes = [self.post({"question": "Bonjour"}).status_code for _ in range(4)]
        self.assertEqual(codes, [200, 200, 200, 429])

    def test_csrf_token_is_required(self):
        r = self.post({"question": "Bonjour"}, client=Client(enforce_csrf_checks=True))
        self.assertEqual(r.status_code, 403)

    def test_widget_is_on_both_pages(self):
        for url in ("/", "/prevision-long-terme/"):
            page = Client().get(url)
            self.assertContains(page, 'id="chatLauncher"')
            self.assertContains(page, "csrfmiddlewaretoken")


# --------------------------------------------------------------------------
# Interface : coque commune, état des systèmes, tableau de fiabilité
# --------------------------------------------------------------------------
class InterfaceTests(TestCase):
    def test_both_pages_share_the_layout_and_mark_the_current_page(self):
        for url, label in (("/", "Supervision temps réel"), ("/prevision-long-terme/", "Prévision long terme")):
            html = Client().get(url).content.decode()
            self.assertIn('id="sidebar"', html)
            self.assertIn('class="system-box"', html)
            current = html.split('aria-current="page"')[1].split("</a>")[0]
            self.assertIn(label, current)

    def test_system_status_reports_missing_data_and_models(self):
        html = Client().get("/").content.decode()
        self.assertIn("dégradé", html)
        self.assertEqual(html.count(">absent<"), 2)  # modèle 24 h et modèle mensuel

    def test_system_status_shows_fresh_collection_and_active_model(self):
        from .models import LongTermModelRun, TrainedModel

        Measurement.objects.create(timestamp=timezone.now() - timezone.timedelta(minutes=12), consommation=50000.0)
        TrainedModel.objects.create(
            trained_until=timezone.now(), mape_percent=1.61, rmse_mw=900, naive_weekly_mape_percent=4.0, promoted=True
        )
        LongTermModelRun.objects.create(
            history_start=date(2012, 1, 1), history_end=date(2026, 10, 1), months_of_history=178, metrics={}
        )
        html = Client().get("/").content.decode()
        self.assertIn("nominal", html)
        self.assertIn("12 min", html)
        self.assertIn("MAPE 1,61 %", html)

    def test_age_filter(self):
        from .templatetags.energy_ui import duree

        self.assertEqual(
            [duree(None), duree(12), duree(185), duree(3 * 1440 + 125)], ["—", "12 min", "3 h 05", "3 j 2 h"]
        )

    def test_reliability_rows(self):
        rows = views._reliability_rows(
            {
                "solaire": {"label": "Solaire", "wape": 6.4, "naive_wape": 21.2},
                "gaz": {"label": "Gaz", "wape": 45.0, "naive_wape": 30.0},
                "fioul": {"label": "Fioul", "wape": None, "naive_wape": None},
            }
        )
        solaire, gaz, fioul = rows
        self.assertEqual((solaire["key"], solaire["level"], solaire["gain_pct"]), ("solaire", "warn", 70))
        self.assertEqual(
            (gaz["wape_gauge"], gaz["naive_gauge"], gaz["level"], gaz["gain_pct"]), (100.0, 100.0, "bad", -50)
        )
        self.assertEqual((fioul["wape_gauge"], fioul["level"], fioul["gain_pct"]), (None, None, None))
