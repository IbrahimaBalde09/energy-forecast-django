"""Entraîne le modèle de prévision MENSUELLE (une variante choisie par backtest pour chaque énergie),
le sauvegarde et journalise ses performances dans LongTermModelRun (visible dans l'admin)."""

from django.core.management.base import BaseCommand

from energy import longterm, monthly_data
from energy.model_store import save_longterm
from energy.models import LongTermModelRun


class Command(BaseCommand):
    help = "Entraîne le modèle de prévision long terme (mois à venir / année n)."

    def handle(self, *args, **options):
        df = monthly_data.monthly_frame_from_db()
        if df.empty:
            self.stderr.write(self.style.ERROR("Aucun agrégat mensuel en base. Lance d'abord fetch_monthly_history."))
            return
        self.stdout.write(f"{len(df)} mois d'historique ({df.index.min():%Y-%m} → {df.index.max():%Y-%m})")
        self.stdout.write(
            f"{len(longterm.CANDIDATES)} variantes testées par énergie (backtest sur 12 mois glissants)..."
        )

        def on_progress(energy, model, error):
            label = longterm.ENERGY_LABELS[energy]
            if error:
                self.stdout.write(self.style.WARNING(f"  {label} : ignorée ({error})"))
            elif model["backtest"] is None:
                self.stdout.write(f"  {label} : historique trop court pour un backtest, variante par défaut")
            else:
                bt = model["backtest"]
                naive = "n/d" if bt["naive_wape"] is None else f"{bt['naive_wape']:.1f} %"
                self.stdout.write(f"  {label:<20} erreur {bt['wape']:5.1f} % (naïf {naive})  ← {model['config_text']}")

        try:
            bundle = longterm.train_bundle(df, on_progress=on_progress)
        except ValueError as exc:
            self.stderr.write(self.style.ERROR(str(exc)))
            return

        save_longterm(bundle)
        LongTermModelRun.objects.create(
            history_start=bundle["history_start"].date(),
            history_end=bundle["history_end"].date(),
            months_of_history=len(df),
            metrics=longterm.metrics_summary(bundle),
        )
        self.stdout.write(self.style.SUCCESS(f"✅ Modèle long terme enregistré ({len(bundle['energies'])} énergies)."))
