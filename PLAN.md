# PLAN.md — CyberVision Gen

Statut : ✅ Phase 1 terminée (2026-12-01) · prochaine étape : Phase 2 — Données.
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

## Phase 2 — Données (aucune génération avant la fin)
- [ ] 2.0 Kaggle (ADR-010) : notebook `notebooks/kaggle_prepare_data.ipynb` (clone du dépôt, `pip install -e . --no-deps`, chemins d'entrée/sortie en arguments), `results/environment.json`
- [ ] 2.1 `data/download` : instructions + choix du dataset Kaggle avec colonne `Timestamp` (source, licence, version — ADR-001)
- [ ] 2.2 `data/clean` : NaN/inf, colonnes constantes, **doublons exacts avant partition**, suppression IP/Flow ID/ports
- [ ] 2.3 Harmonisation des étiquettes ; exclusion/regroupement des classes rares, chiffré (ADR-002)
- [ ] 2.4 `data/feature_selection` : ≤ 64 variables (variance, redondance |ρ|>0.98, pertinence) + `feature_meta.yaml` (type, bornes, groupes min/mean/max, totaux)
- [ ] 2.5 `data/split` : 70/30 temporel par fenêtre (classe × jour), val = derniers 15 % du train ; indices + SHA-256 dans `data/splits/`
- [ ] 2.6 `data/reduce` : régimes 1 %, 5 %, 10 % des classes minoritaires (graines fixées), indices versionnés
- [ ] 2.7 `data/scaler` : `log1p` + min-max ajusté sur train réduit ; inverse différentiable PyTorch
- [ ] 2.8 `data/matrix8x8` : vecteur ↔ matrice 8×8 + masque de remplissage
- [ ] 2.9 `results/data_stats.csv` : effectifs classe × partition × régime
- [ ] Tests : intersections vides ; max ts train < min ts test par fenêtre ; scaler sans val/test ; aucune IP ; aller-retour 8×8 exact ; même sous-ensemble réduit pour générateur et classifieur
- [ ] Data card (première version) ; commit `feat(data): ...`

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
| ADR-001 | Version du jeu | Version corrigée d'Engelen et al. (2021), qui garde le `Timestamp` et corrige les étiquettes. Repli sur GeneratedLabelledFlows (CIC). |
| ADR-002 | Classes rares | Exclure Heartbleed, Infiltration, Web Attack – SQL Injection. Regrouper Brute Force web + XSS en « WebAttack ». Seuils confirmés par les effectifs réels après nettoyage. |
| ADR-003 | Classes minoritaires du régime réduit | Classes dont l'effectif train < 1 % du total, après nettoyage (par ex. Bot, WebAttack, DoS Slowloris/Slowhttptest, FTP/SSH-Patator). Liste figée en phase 2. |
| ADR-004 | Normalisation | `log1p` sur variables positives à queue lourde, puis min-max [−1, 1] ; inverse différentiable. |
| ADR-005 | Classifieurs d'évaluation | LightGBM + MLP sklearn/PyTorch. Classifieur auxiliaire de C = petit MLP distinct, entraîné sur train réduit. |
| ADR-006 | Gestion des dépendances | `uv` (installé via pip) avec `uv.lock` ; repli `pip install -e .[dev]`. |
| ADR-008 | Poste Windows | Smart App Control bloque `sklearn.ensemble` : imports paresseux + `importorskip`, suite complète en CI Linux/Docker/Kaggle. |
| ADR-009 | WGAN-GP | λ=10, n_critic=5, Adam(1e-4, (0, 0.9)), pas de BatchNorm. |
| ADR-010 | Environnement | Kaggle = exécution de référence (données, entraînement, évaluation) ; local = code, tests rapides, API/web. |
| ADR-007 | Ratios synthétique/réel | +100 % et +300 % de l'effectif réduit de chaque classe rare (2 ratios). |
