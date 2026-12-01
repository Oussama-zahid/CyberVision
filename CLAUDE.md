# CLAUDE.md — Mémoire du projet CyberVision Gen (Fiche 11)

## Objectif
Synthèse conditionnelle de flux réseau minoritaires (CIC-IDS2017) par **WGAN-GP conditionnel entraîné depuis zéro**,
encodés en matrice 8×8 (+ masque de remplissage) pour visualisation, **évalués en tabulaire**.
Démontrer (ou réfuter rigoureusement) l'utilité pour un classifieur d'intrusions en **régime réduit**.
Variantes : **A** cWGAN-GP standard (+ comparaison SMOTE) · **B** A + pénalité de plausibilité ·
**C** B + conditionnement renforcé des classes rares · ablation optionnelle MLP vs conv 8×8.
Livrables : dépôt reproductible, API FastAPI + frontend React, data card, model card, ADR, rapport article.

## Règles NON négociables (anti-fuite / équité)
1. **Partitions figées avant toute génération** : `data/splits/*.csv` + hash SHA-256, versionnés. Ne jamais les régénérer silencieusement.
2. **Doublons exacts supprimés AVANT la partition.** Identifiants supprimés (IP src/dst, Flow ID, ports non utilisés, Timestamp hors partition).
3. **Partition temporelle par fenêtre d'attaque** (classe × jour) : tri par timestamp, 70 % train / 30 % test ; validation = derniers 15 % temporels du train. Jamais de partition par jour.
4. **Le test réel ne sert QU'à l'évaluation finale** : pas d'entraînement, pas d'hyperparamètres, pas de seuils, pas de sélection de checkpoint. Tout seuil est fixé sur **validation**.
5. **Équité** : le générateur voit exactement le même sous-ensemble réduit que le classifieur « réel seul ». Scaler ajusté sur ce train réduit uniquement.
6. Un réseau gelé utilisé dans une perte (classifieur auxiliaire de C) est **déclaré, ablaté, entraîné sur le train réduit**, et **n'est jamais le classifieur d'évaluation**.
7. **Budget identique** entre A/B/C : mêmes itérations, même nombre d'échantillons synthétiques, même classifieur et protocole.
8. Classifieurs : ≥ 3 graines → moyenne ± écart-type ; IC 95 % bootstrap sur le test pour F1 macro. Générateur : 1 graine acceptée, **déclarée comme limite**.
9. Violations de contraintes mesurées **avant ET après** post-traitement (post-traitement désactivable).
10. **Ne jamais inventer de résultats.** Tout chiffre provient de `results/`. Sinon : `TODO — à remplir après exécution`. Le frontend/API ne code aucun chiffre en dur.
11. Aucune IP ni donnée personnelle dans le dépôt, les sorties publiées ou l'application.
12. Ambiguïté du sujet → option la plus rigoureuse + ADR court dans `docs/decisions.md`.

## Conventions
- Code, noms, docstrings : **anglais**. README, data card, model card, rapport : **français**.
- Python 3.11, PyTorch 2.x, configs YAML validées par pydantic, `ruff` + `mypy` + `pytest`.
- Paquet : `src/cybervision/` (layout src). Scripts numérotés dans `scripts/`.
- Commits Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).
- Fin de phase : tests verts, ruff/mypy propres, commit, mise à jour `PLAN.md` + `README.md`.
- Tout script accepte `--fast-dev-run` (sous-échantillon, CPU, quelques minutes).
- Graines via `cybervision.utils.seed.set_seed` ; chaque sortie générée a un `metadata.json` (modèle, checkpoint, graine, date, params, hash).
- Entraînement lourd sur Kaggle/Colab : précision mixte, checkpoint ≤ 1 h, reprise auto, `results/gpu_time.csv`.

## Environnement local constaté
Windows 11, Python 3.11.2, Node 24, git 2.52, uv (installé via pip : `python -m uv`). Pas de `make` → `tasks.py`.
Venv : `.venv/Scripts/python`. Lancer mypy via `python -m mypy` (l'exe est bloqué).
**Smart App Control** bloque `sklearn/ensemble/.../splitting.pyd` (toutes versions) → `sklearn.ensemble` et `imblearn`
ne s'importent pas localement (ADR-008). Les importer paresseusement dans les fonctions, `pytest.importorskip` dans les
tests ; la CI Linux fait foi. Ne jamais tenter de contourner la politique.
**Kaggle = environnement d'exécution de référence (ADR-010)** : données, entraînement, évaluation complète.
Local = code + tests rapides + API/web. Sur Kaggle : `pip install -e . --no-deps` (garder torch/sklearn de l'image),
chemins via arguments/variables d'environnement (jamais `/kaggle/...` en dur), versions tracées dans
`results/environment_*.json`. Les splits/résultats produits sur Kaggle sont rapatriés et commités.
Sur Kaggle : `01_prepare_data.py --rebuild-processed` (reconstruit clean.parquet, vérifie, ne régénère JAMAIS data/splits).

## Commandes utiles (`uv run python tasks.py <tâche>` ≡ `make <tâche>`)
```
make setup        # dépendances + pre-commit
make data         # 01_prepare_data : nettoyage, sélection, partitions, régimes, scaler
make train MODEL=A|B|C [FAST=1]
make eval         # fidélité, plausibilité, mémorisation, utilité
make figures      # tableaux CSV/LaTeX/MD + figures
make test         # pytest + couverture
make lint         # ruff + mypy
make api / make web / make all FAST=1
```

## État des données (phase 2, figé)
- Accès unique aux lignes réelles : `cybervision.data.store.FrozenSplits.load()` + `load_partition(splits, processed_dir, partition, regime)`.
- 2 230 233 flux, 11 classes, 54 variables, 8 classes minoritaires, régimes `reduced_{1,5,10}pct` + `full`.
- PortScan : 1 850 flux uniques seulement (99 % doublons ou identiques à BENIGN) → à discuter dans le rapport.
- Contraintes effectives : `data/splits/constraints_effective.yaml` (ne pas utiliser configs/constraints.yaml directement en phase 3).
- L'outil Write convertit les échappements `\uXXXX` en caractères littéraux : écrire les tirets spéciaux via `chr(92)`.
