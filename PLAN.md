# PLAN.md — CyberVision Gen

Statut : ✅ Phases 1-2 terminées (2026-12-01) · prochaine étape : Phase 3 — Modèles génératifs.
Légende : `[ ]` à faire · `[x]` fait · `[~]` en cours.

---

## Phase 1 — Fondations ✅
- [x] `git init`, `.gitignore`, `.gitattributes` (LF), `LICENSE` (MIT, code uniquement)
- [x] `pyproject.toml` (layout src, hatchling, extras `dev`/`api`, torch CPU via index dédié) + `uv.lock`
- [x] `.pre-commit-config.yaml` (ruff, ruff-format, mypy strict, garde-fou data/raw)
- [x] `tasks.py` (lanceur multi-plateforme) + `Makefile` qui lui délègue ; scripts 01→06 en stubs qui échouent explicitement
- [x] `src/cybervision/utils/` : `seed.py`, `logging.py`, `io.py` (SHA-256, JSON/YAML)
- [x] Configs typées : `config.py` (pydantic, règles du cours en validateurs) + `configs/{data,constraints,gan_base,gan_A,gan_B,gan_C,eval}.yaml`
- [x] CI GitHub Actions : lint + mypy + tests ; job frontend conditionnel (`web/package.json`)
- [x] `README.md` (25 sections), `docs/decisions.md` (ADR-001→009), `docs/architecture.md`, README des sous-dossiers
- [x] Tests : 31 verts, couverture 97 % ; ruff + mypy --strict propres
- [x] Commit `chore: project scaffolding`

## Phase 2 — Données ✅
- [x] 2.0 Kaggle (ADR-010) : `notebooks/kaggle_prepare_data.ipynb` (clone, `pip install -e . --no-deps`, `--rebuild-processed`, suite de tests Linux), `utils/env.py` → `results/environment_*.json`
- [x] 2.1 Source : TrafficLabelling / GeneratedLabelledFlows (ADR-001 révisée), instructions dans le README, SHA-256 des CSV bruts dans le manifeste
- [x] 2.2 `data/clean.py` : lignes vides, NaN/inf, négatifs impossibles, **doublons exacts avant partition**, vecteurs à étiquettes contradictoires, identifiants retirés (ADR-011, ADR-013)
- [x] 2.3 Étiquettes normalisées (tiret cp1252), 3 classes exclues, WebAttack regroupée → 11 classes (ADR-002)
- [x] 2.4 `data/feature_selection.py` : 54/76 variables, membres des contraintes protégés, `feature_meta.json` (ADR-014)
- [x] 2.5 `data/split.py` : 70/30 temporel par fenêtre (classe × jour), val = derniers 15 % du train, coupures alignées sur les minutes, horloge 12 h corrigée (ADR-012)
- [x] 2.6 `data/reduce.py` : régimes emboîtés 1/5/10 % des 8 classes minoritaires, plancher 20 (ADR-003)
- [x] 2.7 `data/scaler.py` : sign·log1p + min-max par régime, ajusté sur le train réduit ; inverse PyTorch différentiable
- [x] 2.8 `data/matrix8x8.py` : vecteur ↔ 8×8 + masque (numpy et torch)
- [x] 2.9 `results/data_stats.csv`, `cleaning_report.csv`, `feature_selection_report.csv`, `constraints_real_train.csv`
- [x] Contraintes validées sur données réelles → `data/splits/constraints_effective.yaml` (72 gardées, 2 rejetées)
- [x] Gel : `data/splits/` + `manifest.json`, vérification par relance, refus sans `--force`
- [x] Tests : 80 verts (anti-fuite, équité, IP, 8×8, gel, déterminisme), couverture ≥ 90 % par module de `data`
- [x] Data card v1 ; commit `feat(data): ...`
- [ ] À exécuter par l'équipe : notebook Kaggle (vérification Linux + tests sklearn/imblearn)

## Phase 3 — Modèles génératifs
- [ ] `models/` : générateur MLP, générateur conv 8×8, critique (sans BatchNorm), `conditioning.py` (embedding, projection)
- [ ] `losses/wgan_gp.py` (λ=10, n_critic=5, Adam β=(0.0, 0.9) — justifié ADR)
- [ ] `configs/constraints.yaml` + `losses/plausibility.py` (non-négativité, intégralité, min ≤ mean ≤ max, drapeaux, cohérence des totaux) dans l'espace dénormalisé
- [ ] C : échantillonnage équilibré des classes + critique à projection + embedding multi-couches ; perte auxiliaire optionnelle (classifieur gelé distinct, ablaté)
- [ ] `sampling/` : génération, post-traitement désactivable (arrondi, seuillage, clipping), filtre (seuils sur validation)
- [ ] `training/` : précision mixte, checkpoint horaire + reprise, `gpu_timer` → `results/gpu_time.csv`, courbes (W-distance, GP, pénalité)
- [ ] λ plausibilité réglé sur validation
- [ ] `notebooks/kaggle_train_gan.ipynb`
- [ ] Tests : formes, GP calculable, pénalité = 0 sur données réelles valides, reprise de checkpoint, smoke test CPU

## Phase 4 — Évaluation
- [ ] Fidélité : Wasserstein-1, KS par variable, écart de corrélation (Frobenius + heatmap), par classe
- [ ] Plausibilité : violations par contrainte et globales (réel / SMOTE / A / B / C, avant/après post-traitement)
- [ ] Mémorisation : DCR synth→train vs test→train (espace normalisé + embedding MLP), doublons exacts, quasi-doublons (seuil sur val), grille NN
- [ ] Utilité : RF ou LightGBM + MLP, 3 graines, réel / +SMOTE / +A / +B / +C, ≥ 2 ratios, quantité synthétique identique, test réel uniquement
- [ ] F1 macro moy ± σ + IC 95 % bootstrap, rappel des attaques rares, précision, matrices de confusion, rapport par classe
- [ ] Ablations : A/B/C, MLP vs conv, post-traitement on/off, perte auxiliaire on/off, ratios
- [ ] `report_tables.py` : CSV + LaTeX + Markdown ; `06_make_figures.py`

## Phase 5 — API + Frontend
- [ ] FastAPI : `/health`, `/classes`, `/features`, `POST /generate`, `/dataset/stats`, `/results/{utility,fidelity,constraints,memorization}`, `POST /classify`
- [ ] Validation stricte, CORS, tests `pytest` + `httpx`
- [ ] React + TS + Vite + Tailwind + shadcn/ui + Recharts + React Query, mode sombre
- [ ] Pages : Accueil · Données · Laboratoire de génération · Réel vs synthétique · Résultats & ablations · Mémorisation & plausibilité · À propos
- [ ] États chargement/erreur, accessibilité, tooltips, bandeau « données synthétiques »
- [ ] `docker-compose.yml`, `make api`, `make web` ; CI build frontend

## Phase 6 — Livrables finaux
- [ ] `outputs/synthetic/` (modèle × classe × ratio + `metadata.json` + README)
- [ ] `docs/data_card.md`, `docs/model_card.md`, ADR complets
- [ ] Rapport `docs/report/` (intégration du template LaTeX)
- [ ] README complet (25 sections), captures du frontend
- [ ] `make all FAST=1` sur clone propre < 15 min ; couverture ≥ 80 % sur `data` et `evaluation`

---

## Décisions (consignées dans docs/decisions.md)
| # | Sujet | Proposition |
|---|---|---|
| ADR-001 | Version du jeu | GeneratedLabelledFlows / TrafficLabelling (CIC), avec `Timestamp` (révisée). |
| ADR-002 | Classes rares | Exclure Heartbleed, Infiltration, Web Attack – SQL Injection. Regrouper Brute Force web + XSS en « WebAttack ». Seuils confirmés par les effectifs réels après nettoyage. |
| ADR-003 | Classes minoritaires du régime réduit | Classes dont l'effectif train < 1 % du total, après nettoyage (par ex. Bot, WebAttack, DoS Slowloris/Slowhttptest, FTP/SSH-Patator). Liste figée en phase 2. |
| ADR-004 | Normalisation | `log1p` sur variables positives à queue lourde, puis min-max [−1, 1] ; inverse différentiable. |
| ADR-005 | Classifieurs d'évaluation | LightGBM + MLP sklearn/PyTorch. Classifieur auxiliaire de C = petit MLP distinct, entraîné sur train réduit. |
| ADR-006 | Gestion des dépendances | `uv` (installé via pip) avec `uv.lock` ; repli `pip install -e .[dev]`. |
| ADR-008 | Poste Windows | Smart App Control bloque `sklearn.ensemble` : imports paresseux + `importorskip`, suite complète en CI Linux/Docker/Kaggle. |
| ADR-009 | WGAN-GP | λ=10, n_critic=5, Adam(1e-4, (0, 0.9)), pas de BatchNorm. |
| ADR-010 | Environnement | Kaggle = exécution de référence (données, entraînement, évaluation) ; local = code, tests rapides, API/web. |
| ADR-011…014 | Données | Nettoyage et doublons, horloge 12 h, identifiants retirés, sélection et contraintes effectives. |
| ADR-007 | Ratios synthétique/réel | +100 % et +300 % de l'effectif réduit de chaque classe rare (2 ratios). |
