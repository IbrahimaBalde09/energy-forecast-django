# Prévision énergétique temps réel — version Django

[![CI](https://github.com/IbrahimaBalde09/energy-forecast-django/actions/workflows/ci.yml/badge.svg)](https://github.com/IbrahimaBalde09/energy-forecast-django/actions/workflows/ci.yml)

Prévision de la consommation électrique française à 24 h (données RTE éCO2mix, mises à jour
chaque minute) et prévision mensuelle ou annuelle de chaque énergie, **chaque valeur expliquée
et justifiée**.

Réécriture complète du projet en **une seule application Django**, à la
place de l'architecture précédente (Kafka + TimescaleDB + Grafana + MLflow +
13 conteneurs Docker). Même contenu — ingestion RTE/météo, modèle de
prévision, dashboard, explication par IA — mais **un seul processus à
lancer**, l'admin Django pour parcourir les données, et aucun Docker requis
pour développer.

## Ce qui remplace quoi

| Avant (Docker) | Maintenant (Django) |
|---|---|
| Kafka + Zookeeper + producer + consumer | `python manage.py fetch_realtime` (appelé périodiquement) |
| TimescaleDB + requêtes SQL manuelles | Modèles Django (`energy/models.py`) + admin auto-généré |
| forecast-api (Flask) | Vues Django (`/`, `/api/forecast`, `/api/explain`) |
| forecast-writer, weather-collector, insight-writer | Autant de management commands |
| drift-monitor | `python manage.py check_drift` |
| MLflow | Table `TrainedModel`, visible dans l'admin |
| Grafana | Dashboard maison (`energy/templates/energy/dashboard.html`), Chart.js |
| 13 conteneurs à orchestrer | `python manage.py run_scheduler` (un seul processus) |

## Démarrage

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser   # pour accéder à /admin/
```

**Charger l'historique et entraîner un premier modèle :**

```bash
python manage.py fetch_history --days 90
python manage.py fetch_weather --full
python manage.py train_model
python manage.py update_forecast
python manage.py update_explanation
```

**Lancer le site :**

```bash
python manage.py runserver
```

- Dashboard : http://127.0.0.1:8000/
- Admin (parcourir toutes les données) : http://127.0.0.1:8000/admin/
- API JSON : http://127.0.0.1:8000/api/forecast, http://127.0.0.1:8000/api/explain
- Prévision des mois et années à venir : http://127.0.0.1:8000/prevision-long-terme/ (voir plus bas)

## Tenir les données à jour en continu

**Dans un second terminal**, lance le planificateur — il remplace tous les
anciens conteneurs Docker à lui seul, tant qu'il tourne :

```bash
python manage.py run_scheduler
```

Il exécute automatiquement, en tâche de fond :

| Tâche | Fréquence |
|---|---|
| `fetch_realtime` (nouveaux relevés RTE) | toutes les minutes |
| `fetch_weather` (température à jour) | toutes les heures |
| `update_forecast` (nouvelle prévision à 24h) | toutes les 15 min |
| `update_explanation` (explication IA) | toutes les 15 min |
| `check_drift` (dérive → réentraînement auto) | toutes les heures |

Une erreur dans une tâche (API externe indisponible, etc.) est journalisée
et n'arrête jamais les autres : chaque tâche est isolée (`run_safely`).

**Après un arrêt (PC éteint, planificateur fermé)** : `fetch_realtime` mesure l'écart depuis la
dernière mesure et relit toute la période manquante, quelle que soit sa durée. Il suffit donc de
relancer `run_scheduler`. Tant que la collecte est arrêtée (plus de 2 h sans nouvelle mesure), le
dashboard l'indique par un bandeau orange et affiche les 24 h autour de la dernière mesure
disponible, au lieu de graphiques vides.

Pour un usage ponctuel sans garder un terminal ouvert en permanence, chaque
commande peut aussi être programmée individuellement via le **Planificateur
de tâches** de Windows (ou `cron` sous Linux/Mac) — mais `run_scheduler` est
plus simple pour commencer.

## Le modèle de prévision

Gradient boosting (`HistGradientBoostingRegressor`), identique en substance
à la version précédente : lags de 24h/48h/7j/14j, heure, jour de la semaine,
et température en option (retenue seulement si elle réduit le MAPE d'au
moins 2 % au backtest — voir `energy/forecasting.py`). Évalué par un
backtest glissant (réentraînement quotidien simulé sur les 7 derniers
jours), jamais par un simple découpage aléatoire.

Un nouveau modèle n'est **promu** (= utilisé pour les prévisions) que s'il
passe un seuil de qualité (MAPE ≤ 4 % par défaut) — sinon l'ancien reste
actif. Chaque tentative d'entraînement est journalisée dans la table
`TrainedModel`, visible dans l'admin : c'est l'équivalent "fait maison" du
suivi MLflow de la version précédente.

**Comparaison à la prévision officielle RTE.** Le dataset RTE contient sa
propre prévision à J-1 (`prevision_j1`). À chaque entraînement, notre modèle
est comparé à RTE sur **exactement les mêmes points de test** du backtest
(`energy/forecasting.py::rte_forecast_series_from_db`) — "on bat RTE" n'a de
sens que comparé ainsi, pas sur une moyenne glissante différente. Le
dashboard affiche aussi une comparaison en direct, glissante sur 24 h
(`services.recent_accuracy_rte`).

**Explicabilité (SHAP).** Le panneau *« Pourquoi cette prévision ? »* du
dashboard décompose la prochaine prévision en contribution de chaque
variable (`shap.TreeExplainer`, exact sur les modèles à arbres — voir
`energy/explainability.py`). `base_value + somme des contributions = la
prédiction exacte`, vérifié par un test automatisé.

## Assistant conversationnel (chatbot)

Un bouton **💬 Assistant**, présent sur toutes les pages, ouvre une discussion qui répond aux
questions sur la consommation, les prévisions et le fonctionnement du projet, **en expliquant
chaque chiffre** : « Quelle est la consommation en ce moment ? », « Pourquoi cette prévision ? »,
« Combien de solaire en 2027 ? », « Pourquoi autant de nucléaire en janvier 2027 ? »,
« Combien a-t-on consommé en 2023 ? », « Le modèle est-il fiable ? », « D'où viennent les données ? »…

L'assistant ne devine rien : il s'appuie sur six outils qui lisent les vraies données du site
(`energy/chatbot_tools.py`) — situation en temps réel, prévision 24 h et sa décomposition SHAP,
prévision mensuelle/annuelle de chaque énergie avec la justification de chaque valeur, historique
mesuré depuis 2012, fiabilité des modèles, documentation du projet.

Deux modes (`energy/chatbot.py`) :

- **gratuit (par défaut)** : des règles détectent l'intention de la question (énergie, année, mois,
  horizon, « pourquoi »…) et appellent directement le bon outil. Aucun appel réseau.
- **IA (optionnel)** : avec `USE_AI_CHATBOT=true` et `ANTHROPIC_API_KEY`, Claude (SDK officiel
  `anthropic`, *tool runner*) choisit lui-même les outils à appeler, peut en combiner plusieurs et
  suit le fil de la conversation. Modèle `CHATBOT_MODEL` (défaut `claude-opus-5-5`), effort
  `CHATBOT_EFFORT` (défaut `medium`). Le repli automatique côté serveur (`fallbacks`) est activé ;
  en cas d'échec de l'API, retour silencieux au mode gratuit.

Protections (le site est public et le mode IA payant) : jeton CSRF, question limitée à 1 000
caractères, historique nettoyé et borné côté serveur, **20 questions par IP et par 10 minutes**
(`CHATBOT_RATE_LIMIT`). L'historique de la conversation reste dans l'onglet du navigateur.

API : `POST /api/chat` avec `{"question": "...", "history": [...]}` → `{"answer", "mode", "tools"}`.

## Fonctionnalité IA (explication du dashboard)

Deux modes, comme dans la version précédente :

- **`template` (par défaut, gratuit)** : phrases construites par des règles
  Python à partir des chiffres du dashboard, sans aucun appel réseau.
- **`ai` (optionnel, payant)** : le résumé est envoyé à l'API Claude. À
  activer explicitement dans `.env` (voir `.env.example`) :
  ```
  USE_AI_EXPLANATION=true
  ANTHROPIC_API_KEY=sk-ant-...
  ```
  Si l'appel échoue (quota, clé invalide…), repli automatique et silencieux
  vers le mode gratuit — jamais d'erreur visible sur le dashboard.

## Prévision des mois et années à venir (par énergie, chaque valeur justifiée)

Page `/prevision-long-terme/` : prévision mensuelle de la **consommation totale** et de la
**production de chaque filière** (nucléaire, éolien, solaire, hydraulique, gaz, bioénergies,
fioul, charbon), soit pour les N prochains mois, soit pour une année donnée (jusqu'à 10 ans
au-delà des dernières données). Pour une année en cours, les mois déjà mesurés sont affichés
tels quels et seuls les mois restants sont prévus.

**Mise en route :**

```bash
python manage.py migrate
python manage.py fetch_monthly_history        # historique mensuel depuis 2012 (~30 appels API, < 1 min)
python manage.py train_longterm               # quelques secondes
```

`run_scheduler` rafraîchit ensuite les mois récents et réentraîne chaque nuit à 3 h 30.
Sans réseau : `fetch_monthly_history --local-only` agrège la table `Measurement`, mais il faut
au moins 24 mois complets pour entraîner.

**Pourquoi un historique séparé ?** Le modèle 24 h travaille sur quelques semaines au pas de
15 min ; prévoir une année exige plusieurs années pour apprendre la saisonnalité et les
tendances. L'API ODRÉ calcule elle-même les moyennes mensuelles (`group_by`), sur le jeu
consolidé `eco2mix-national-cons-def` complété par le temps réel. Table `MonthlyEnergy`.

**Le modèle (`energy/longterm.py`)** — une décomposition structurelle par énergie :

```
prévision = niveau de référence + tendance (amortie) + effet saisonnier du mois + écart récent
```

En forme additive (MW) ou multiplicative (%, pour le solaire dont l'amplitude saisonnière grandit
avec le parc). Pour chaque énergie, 24 variantes (forme, fenêtre 3/5 ans/tout, tendance oui/non,
écart récent oui/non) sont comparées par **backtest glissant** : on se replace à 8 dates
passées et on prévoit les 12 mois suivants sans les voir. La meilleure est retenue, et toujours
comparée à la référence naïve « même mois de l'an dernier » (table de fiabilité en bas de page,
historique des entraînements dans `LongTermModelRun`).

**Justification de chaque valeur (`energy/longterm_explain.py`)** — la prévision étant
*exactement* la somme de ses composantes (vérifié par les tests), chaque mois est expliqué
chiffre par chiffre : cascade visuelle, sens physique de l'effet saisonnier (chauffage,
ensoleillement, maintenance des réacteurs, étiage…), comparaison au même mois mesuré, erreur
observée au backtest à cet horizon, et l'hypothèse de météo normale. En option, le bouton
« Faire rédiger l'analyse par Claude » envoie ces chiffres à l'API Claude (même réglage
`USE_AI_EXPLANATION` que le dashboard, consigne de n'inventer aucun chiffre, réponse en cache
24 h) ; sans clé ou en cas d'erreur, repli sur les justifications gratuites.

**API :**

```
GET /api/longterm-forecast?months=12[&energies=consommation,solaire]
GET /api/longterm-forecast?year=2028
GET /api/longterm-explain?energy=solaire&year=2028
```

**Limites à connaître :**

- **Climat normal supposé** : la température à plusieurs mois est inconnue ; un hiver très froid
  ou un été sans vent peut sortir de la fourchette (à 80 %).
- **Pas de connaissance des décisions futures** : mise en service d'un EPR, fermeture de la dernière
  centrale à charbon, grève, crise de disponibilité du nucléaire (2022)… Le modèle prolonge les
  tendances passées, en les amortissant : au-delà de 2–3 ans, les chiffres sont des ordres de
  grandeur, et la fourchette est élargie en conséquence.
- **Filières marginales** (charbon, fioul) : l'erreur relative est élevée car elle se rapporte à
  de très petites quantités.
- La fourchette annuelle additionne les bornes mensuelles (hypothèse prudente).

## Déploiement (Render)

Le dépôt contient tout le nécessaire : `render.yaml` (Blueprint), `build.sh`, gunicorn et
WhiteNoise. Déploiement en un clic depuis le tableau de bord Render : **New → Blueprint →**
ce dépôt GitHub.

| Étape | Ce qui se passe |
|---|---|
| Build (`build.sh`, ~3 min) | dépendances, fichiers statiques, migrations, 60 jours de relevés RTE + météo, entraînement du modèle 24 h, historique mensuel depuis 2012, entraînement du modèle long terme |
| Démarrage | `gunicorn` avec **un seul worker** : le planificateur tourne dans le processus web (`RUN_SCHEDULER_IN_WEB=true`, voir `energy/scheduler.py`) et rattrape immédiatement le retard |
| Supervision | `GET /healthz` : état de la base, âge de la dernière mesure, modèle chargé |

Variables d'environnement (`render.yaml` les déclare) : `DJANGO_DEBUG=false`,
`DJANGO_SECRET_KEY` (générée par Render), `RUN_SCHEDULER_IN_WEB=true`. Facultatives :
`ANTHROPIC_API_KEY` + `USE_AI_EXPLANATION=true` pour les explications rédigées par Claude, et
`DJANGO_SUPERUSER_USERNAME` / `_EMAIL` / `_PASSWORD` pour créer le compte d'administration.

**Limites de l'offre gratuite** : le service se met en veille après 15 min sans visite (premier
chargement ensuite ≈ 1 min) et son disque est éphémère. À chaque réveil, la base repart de celle
construite au build et le planificateur rattrape automatiquement les relevés manquants (un
bandeau l'indique le temps du rattrapage). Pour des données continues, passer à une offre
payante avec un disque persistant (`SQLITE_PATH=/var/data/db.sqlite3`) ou PostgreSQL.

## Base de données

**SQLite par défaut** (fichier `db.sqlite3`, zéro configuration). Pour
passer à PostgreSQL (recommandé si tu déploies ce projet en ligne), modifie
le bloc `DATABASES` de `config/settings.py` et installe `psycopg2-binary`.

## Admin Django

Tous les modèles (`Measurement`, `WeatherHourly`, `ForecastPrediction`,
`AIExplanation`, `TrainedModel`, `MonthlyEnergy`, `LongTermModelRun`) sont enregistrés dans `/admin/` : filtrage,
tri, navigation par date, recherche — sans écrire une seule requête SQL.
C'était la raison principale de choisir Django pour cette réécriture.

## Tests et intégration continue

```bash
python manage.py test energy -v 2   # 90 tests
ruff check .                        # qualité de code
black --check .                     # mise en forme
```

`.github/workflows/ci.yml` exécute les trois à chaque push/pull request sur
`main`, puis vérifie la configuration de production (`check --deploy`, `collectstatic`). Config dans `pyproject.toml` (ligne à 120 caractères, règles `ruff`
E/F/I/UP/B).

## Limites de cette version (par rapport à l'architecture Docker)

- **Plus de vrai découplage producteur/consommateur** (Kafka) : si
  `fetch_realtime` échoue un cycle, il retente simplement au suivant — pas
  de file d'attente qui conserve les messages en attendant.
- **Un seul processus** porte tout : si `run_scheduler` plante ou si le PC
  s'éteint, plus rien ne se met à jour tant qu'il n'est pas relancé (comme
  c'était déjà le cas avec Docker Desktop arrêté, mais ici sans conteneurs
  à redémarrer un par un).
- **SQLite n'est pas conçu pour de la forte concurrence** : très bien pour
  un usage personnel ou une démo, à remplacer par PostgreSQL pour un usage
  à plusieurs utilisateurs simultanés.
- Mêmes limites de fond que la version précédente : évaluation sur
  quelques jours seulement, météo limitée à la température, intervalle de
  confiance empirique.
