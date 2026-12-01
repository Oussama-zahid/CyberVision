# CyberVision Gen — synthèse de flux d'intrusion minoritaires par WGAN-GP conditionnel

[![CI](https://github.com/Oussama-zahid/CyberVision/actions/workflows/ci.yml/badge.svg)](https://github.com/Oussama-zahid/CyberVision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
![Statut](https://img.shields.io/badge/statut-phase%202%20%2F%206-orange)

## 1. Résumé

- **Problème :** en détection d'intrusion, les attaques rares sont mal reconnues, faute d'exemples.
- **Méthode :** un WGAN-GP conditionnel, entraîné depuis zéro sur CIC-IDS2017, génère des flux pour ces classes. Une variante ajoute une pénalité de plausibilité (B), une autre renforce le conditionnement des classes rares (C).
- **Représentation :** chaque flux est encodé en matrice 8×8 avec un masque de remplissage pour la visualisation. L'évaluation reste tabulaire.
- **Évaluation :** utilité pour LightGBM et un MLP, comparée à SMOTE, en régime réduit, sur un test réel tenu à l'écart.
- **Résultat principal :** `TODO — à remplir après exécution`.

## 2. Sommaire

1. [Résumé](#1-résumé) · 3. [Contexte](#3-contexte-et-problématique) · 4. [Le sujet](#4-le-sujet-fiche-11) · 5. [Architecture](#5-architecture-globale) · 6. [Données](#6-données) · 7. [Méthode](#7-méthode) · 8. [Protocole](#8-protocole-dévaluation) · 9. [Résultats](#9-résultats) · 10. [Ablations](#10-ablations) · 11. [Mémorisation](#11-mémorisation-et-vie-privée) · 12. [Application web](#12-application-web) · 13. [Installation](#13-installation) · 14. [Reproduire](#14-reproduire-les-résultats-pas-à-pas) · 15. [Lancer l'application](#15-lancer-lapplication) · 16. [Structure](#16-structure-du-dépôt) · 17. [Configuration](#17-configuration) · 18. [Tests](#18-tests-et-qualité) · 19. [Données produites](#19-données-produites) · 20. [Calcul](#20-ressources-de-calcul) · 21. [Limites](#21-limites-et-points-de-vigilance) · 22. [Code existant et IA](#22-déclaration-dutilisation-de-code-existant-et-dassistants-ia) · 23. [Équipe](#23-équipe-et-contributions) · 24. [Références](#24-références) · 25. [Licence](#25-licence)

## 3. Contexte et problématique

Les jeux de détection d'intrusion sont très déséquilibrés. Dans CIC-IDS2017, le trafic bénin et quelques attaques volumétriques (DoS, DDoS, PortScan) dominent. Des attaques comme Bot ou les attaques web ne représentent qu'une fraction de pourcent des flux. Un classifieur optimisé sur l'exactitude peut alors ignorer ces classes, alors que ce sont souvent les plus intéressantes à détecter.

Générer des exemples synthétiques est une piste. Mais un flux réseau obéit à des contraintes : un compteur de paquets est entier, un minimum ne dépasse pas une moyenne, le volume total d'octets correspond au nombre de paquets fois leur taille moyenne. Un générateur naïf ou SMOTE peut produire des **combinaisons impossibles**. Un classifieur risque alors d'apprendre des artefacts plutôt que des attaques. Ce projet mesure si un WGAN-GP contraint produit des données **plausibles** et **utiles**, et accepte une absence de gain si elle est démontrée rigoureusement.

## 4. Le sujet (Fiche 11)

| Exigence de la fiche ou du cours | Implémentation | Vérification | État |
|---|---|---|---|
| WGAN-GP conditionnel entraîné depuis zéro | `src/cybervision/models/`, `losses/wgan_gp.py` | tests phase 3 | ⏳ phase 3 |
| Pas de BatchNorm dans le critique, λ=10, n_critic=5 | `configs/gan_base.yaml`, `config.py` | `tests/unit/test_config.py` | ✅ config |
| ≤ 64 variables numériques (54 retenues) | `config.py`, `data/feature_selection.py` | `test_data_config_limits`, `test_feature_selection` | ✅ |
| Doublons exacts supprimés avant partition, NaN/inf traités | `data/clean.py` | `test_no_exact_duplicate_feature_vectors` | ✅ |
| Partition temporelle 70/30 par fenêtre d'attaque | `data/split.py`, `configs/data.yaml` | `test_strict_temporal_order_within_each_window`, `test_split_is_not_by_day` | ✅ |
| Partitions figées et versionnées avant génération | `data/splits/` + `manifest.json` (SHA-256) | `test_rerun_verifies_and_tampering_is_detected` | ✅ |
| Scaler ajusté sur le train (réduit) uniquement | `data/scaler.py`, `data/pipeline.py` | `test_scaler_fitted_on_reduced_train_only` | ✅ |
| Matrice 8×8 + masque, retour exact en table | `data/matrix8x8.py` | `test_matrix_roundtrip_exact` | ✅ |
| (A) référence + comparaison à SMOTE | `configs/gan_A.yaml`, `baselines/smote.py` | `test_variant_mechanisms_are_incremental` | ✅ config |
| (B) pénalité de plausibilité déclarative | `configs/constraints.yaml` → `data/splits/constraints_effective.yaml`, `losses/plausibility.py` | `test_effective_constraints_hold_on_real_train` | ✅ contraintes · ⏳ perte |
| (C) conditionnement renforcé des classes rares | `configs/gan_C.yaml` | `test_gan_config_rejects_invalid` | ✅ config |
| A/B/C à budget identique | `configs/gan_base.yaml` (héritage `extends`) | `test_abc_share_identical_budget` | ✅ |
| Classifieur auxiliaire ≠ classifieur d'évaluation | `config.py` (`aux_mlp`), ADR-005 | tests phase 4 | ✅ config |
| RF/boosting **et** MLP, ≥ 3 graines, ≥ 2 ratios | `configs/eval.yaml`, `EvalConfig` | `test_eval_config_enforces_protocol` | ✅ |
| Régime réduit, même sous-ensemble pour GAN et classifieur | `data/reduce.py`, `data/store.load_partition` | `test_generator_and_classifier_get_identical_reduced_subset`, `test_regimes_nested_and_only_minority_reduced` | ✅ |
| Test réel uniquement, seuils fixés sur validation | `evaluation/` | tests phase 4 | ⏳ phase 4 |
| IC 95 % bootstrap sur F1 macro | `evaluation/bootstrap.py` | tests phase 4 | ⏳ phase 4 |
| Violations de contraintes, taux de doublons | `evaluation/constraints_check.py`, `memorization.py` | tests phase 4 | ⏳ phase 4 |
| Aucune IP ni donnée personnelle | `configs/data.yaml` (`identifier_columns`), hook pre-commit | `test_no_identifiers_or_ips_in_outputs` | ✅ |
| Checkpoints au moins horaires, temps GPU journalisé | `TrainingConfig` (≤ 60 min), `training/gpu_timer.py` | `test_gan_config_rejects_invalid` | ✅ config · ⏳ phase 3 |

## 5. Architecture globale

```mermaid
flowchart LR
    RAW[CIC-IDS2017] --> CLEAN[Nettoyage + anonymisation]
    CLEAN --> SPLIT[Partition temporelle figée]
    SPLIT --> RED[Régime réduit]
    RED --> GAN[cWGAN-GP A / B / C]
    RED --> SMOTE[SMOTE]
    GAN --> POST[Post-traitement désactivable]
    POST --> EVAL[Évaluation]
    SMOTE --> EVAL
    SPLIT -. test réel .-> EVAL
    EVAL --> RES[(results/)]
    RES --> API[API FastAPI] --> WEB[Frontend React]
```

Le détail se trouve dans [docs/architecture.md](docs/architecture.md).

## 6. Données

Le détail complet est dans la [fiche de données](docs/data_card.md) et dans les ADR 001 à 003 et 011 à 014 de [docs/decisions.md](docs/decisions.md).

- **Source :** CIC-IDS2017 (Sharafaldin et al., 2018), version *GeneratedLabelledFlows* : 8 CSV, 85 colonnes, avec `Timestamp`. Les données sources ne sont **pas redistribuées**.
- **Nettoyage, avant toute partition :** sur 2 830 743 flux non vides, on retire les NaN et infinis (2 867), les valeurs négatives impossibles (2 920), les vecteurs à étiquettes contradictoires (82 453) et les **doublons exacts** (512 202). Il reste **2 230 233 flux uniques**.
- **Classes :** Heartbleed, Infiltration et SQL Injection sont exclues. Brute Force web et XSS sont regroupées en `WebAttack`. Il reste **11 classes**.
- **Particularité de PortScan :** 99 % des flux PortScan sont identiques à des flux bénins ou en double. Il en reste 1 850.
- **Horodatages :** l'horloge sur 12 h sans AM/PM est corrigée. La résolution est d'une minute, et les coupures tombent sur des changements de minute ([ADR-012](docs/decisions.md)).
- **Partition temporelle :** chaque attaque n'apparaît qu'un seul jour, donc une partition par jour retirerait des classes du test. Dans chaque fenêtre classe × jour, les flux sont triés par horodatage. Les premiers 70 % vont au train, les derniers 30 % au test. La validation correspond aux derniers 15 % du train. L'ordre est strict, ce qui est vérifié par test.

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Fenêtre (classe × jour)
    train      :0, 595
    validation :595, 700
    test       :700, 1000
```

- **Régimes réduits :** seul le train des 8 classes minoritaires est réduit : Bot, DoS GoldenEye, DoS Slowhttptest, DoS slowloris, FTP-Patator, PortScan, SSH-Patator et WebAttack. Les régimes gardent 1 %, 5 % ou 10 %, avec un plancher de 20 lignes, et sont emboîtés.

| Classe | Train complet | Train 10 % | Train 5 % | Train 1 % | Validation | Test |
|:--|--:|--:|--:|--:|--:|--:|
| BENIGN | 1 127 711 | 1 127 711 | 1 127 711 | 1 127 711 | 197 795 | 568 759 |
| Bot | 849 | 85 | 43 | 20 | 142 | 422 |
| DDoS | 75 676 | 75 676 | 75 676 | 75 676 | 12 767 | 39 549 |
| DoS GoldenEye | 6 161 | 617 | 309 | 62 | 1 330 | 2 790 |
| DoS Hulk | 103 850 | 103 850 | 103 850 | 103 850 | 17 662 | 51 043 |
| DoS Slowhttptest | 3 133 | 314 | 157 | 32 | 843 | 1 252 |
| DoS slowloris | 3 186 | 319 | 160 | 32 | 650 | 1 547 |
| FTP-Patator | 3 541 | 355 | 178 | 36 | 645 | 1 741 |
| PortScan | 672 | 68 | 34 | 20 | 537 | 641 |
| SSH-Patator | 1 922 | 193 | 97 | 20 | 351 | 944 |
| WebAttack | 1 238 | 124 | 62 | 20 | 241 | 643 |

*Source : `results/data_stats.csv`.*

- **Variables :** 54 variables sur 76 : 30 compteurs, 18 continues et 6 drapeaux. La sélection est faite sur le train `reduced_1pct`. Les membres des contraintes min/moyenne/max et des totaux sont protégés de l'élagage par corrélation ([ADR-014](docs/decisions.md)).
- **Contraintes effectives :** 72 contraintes, toutes respectées par 100 % des vrais flux d'entraînement. Deux candidates ont été rejetées car violées par les données réelles (`results/constraints_real_train.csv`).
- **Vie privée :** les IP, ports, Flow ID et protocole sont retirés avant toute écriture. Un test vérifie qu'aucune IPv4 n'apparaît dans les sorties.

## 7. Méthode

**WGAN-GP, en bref.** Un *générateur* transforme un bruit aléatoire et une classe en un flux. Un *critique* note le réalisme des flux. Le critique estime la distance de Wasserstein entre vrais et faux flux, et le générateur cherche à la réduire.

**Formellement.** Le critique $D$ minimise
$$\mathcal{L}_D = \mathbb{E}_{\tilde x\sim P_g}[D(\tilde x, y)] - \mathbb{E}_{x\sim P_r}[D(x, y)] + \lambda\,\mathbb{E}_{\hat x}\big[(\lVert\nabla_{\hat x} D(\hat x, y)\rVert_2 - 1)^2\big],$$
avec $\hat x = \epsilon x + (1-\epsilon)\tilde x$ et $\lambda = 10$. Le générateur minimise $-\mathbb{E}[D(G(z,y),y)]$, plus la pénalité de plausibilité pour B et C.

**Encodage 8×8.** Le vecteur de d ≤ 64 variables remplit la matrice ligne par ligne. Les cases restantes sont des zéros marqués par un masque. C'est un encodage, pas une image naturelle.

**Contraintes de plausibilité** (déclarées dans `configs/constraints.yaml` et appliquées dans l'espace dénormalisé) :

| Type | Formule (pénalité) |
|---|---|
| Non-négativité | $\mathrm{ReLU}(-x_j)$ |
| Valeurs entières | $\lvert x_j - \mathrm{round}(x_j)\rvert$, via une approximation différentiable (phase 3) |
| Drapeaux binaires | $\min(x_j, 1-x_j)^2$ sur $[0,1]$ |
| Ordre min ≤ moyenne ≤ max | $\mathrm{ReLU}(x_a - x_b)$ pour chaque couple consécutif |
| Cohérence des totaux | $\mathrm{ReLU}\big(\lvert T - (n+o)\,\mu\rvert / (\lvert T\rvert+\varepsilon) - \tau\big)$ |

Ces formules seront finalisées en phase 3.

**Post-traitement** (désactivable) : arrondi des compteurs, seuillage des drapeaux, écrêtage. Les violations sont mesurées avant **et** après post-traitement.

**SMOTE** sert de référence d'augmentation classique (Chawla et al., 2002).

## 8. Protocole d'évaluation

- **Équité :** le générateur voit exactement le même train réduit que le classifieur « réel seul ».
- **Anti-fuite :** partitions figées et hachées avant toute génération. Le test réel ne sert jamais à l'entraînement, aux hyperparamètres ni aux seuils.
- **Graines :** 3 graines par classifieur et par condition, rapportées en moyenne ± écart-type. Le générateur a une seule graine, ce qui est déclaré comme limite.
- **IC 95 % :** bootstrap sur le test, pour le F1 macro.
- **Ratios :** +100 % et +300 % de l'effectif réduit des classes rares. La quantité est identique pour A, B, C et SMOTE.
- **Métriques :** F1 macro, rappel des attaques rares, précision, métriques par classe, Wasserstein-1 et KS par variable, écart de corrélation, taux de violations, taux de doublons et de quasi-doublons.

## 9. Résultats

`TODO — à remplir après exécution` (tableaux générés automatiquement depuis `results/`).

## 10. Ablations

`TODO — à remplir après exécution` : A/B/C, MLP ou convolutif, avec ou sans post-traitement, avec ou sans perte auxiliaire, ratios.

## 11. Mémorisation et vie privée

`TODO — à remplir après exécution` : distribution de la distance au plus proche enregistrement d'entraînement (DCR), comparée à celle du test, taux de doublons et de quasi-doublons, grille des plus proches voisins.

## 12. Application web

`TODO — phase 5` : pages Accueil, Données, Laboratoire de génération, Réel vs synthétique, Résultats, Mémorisation et plausibilité, À propos.

## 13. Installation

Prérequis : Python 3.11 à 3.13, [uv](https://docs.astral.sh/uv/), et Node 20+ pour le frontend.

```bash
pip install uv                      # si uv n'est pas installé
uv sync --extra dev --extra api     # versions exactes depuis uv.lock
uv run pre-commit install
```

> **Windows avec Smart App Control :** certains modules natifs de scikit-learn peuvent être bloqués par la politique de sécurité Windows ([ADR-008](docs/decisions.md)). Les tests concernés sont alors ignorés localement. La suite complète tourne en CI Linux, dans Docker ou sur Kaggle.

**Exécution de référence sur Kaggle** ([ADR-010](docs/decisions.md)) : le pipeline de données, l'entraînement et l'évaluation complète tournent sur Kaggle. Le poste local sert au développement, aux tests rapides et à l'application web. Les notebooks Kaggle sont dans `notebooks/` (`TODO — phases 2 et 3`).

**Données, en local :**
1. Téléchargez CIC-IDS2017 depuis https://www.unb.ca/cic/datasets/ids-2017.html. Prenez le dossier **TrafficLabelling** (ou *GeneratedLabelledFlows*), et **pas** *MachineLearningCVE*, qui n'a pas d'horodatage.
2. Copiez les 8 CSV dans `data/raw/cic_generated_labelled_flows/`. Ce dossier est ignoré par git.

**Données, sur Kaggle :** ajoutez le dataset privé `oussamazahid8/trafficlabelling` au notebook [notebooks/kaggle_prepare_data.ipynb](notebooks/kaggle_prepare_data.ipynb).

## 14. Reproduire les résultats pas à pas

Le lanceur `tasks.py` fonctionne aussi sous Windows. Le `Makefile` lui délègue.

```bash
uv run python tasks.py data                 # make data
uv run python tasks.py train --model B      # make train MODEL=B
uv run python tasks.py eval                 # make eval
uv run python tasks.py figures              # make figures
uv run python tasks.py all --fast           # make all FAST=1 (smoke test CPU)
```

**Phase 2, données :**

```bash
uv run python scripts/01_prepare_data.py                    # environ 2 min (PC local, 20 cœurs) ; vérifie les partitions figées
uv run python scripts/01_prepare_data.py --fast-dev-run     # échantillon de 2 % -> data/fast/ (jamais figé)
```

Les partitions de `data/splits/` sont **figées et versionnées**. Une relance recalcule tout et compare les SHA-256. Si un artefact diffère, le script s'arrête avec le code 2, et seul `--force` permet d'écraser. Sur Kaggle, `--rebuild-processed` reconstruit seulement `data/processed/clean.parquet` et vérifie qu'il reproduit exactement les partitions du dépôt, sans jamais les régénérer.

Les étapes non encore implémentées (phases 3 et suivantes) échouent explicitement, avec un code de sortie non nul.

## 15. Lancer l'application

`TODO — phase 5` (`docker-compose up`, ou `tasks.py api` et `tasks.py web`).

## 16. Structure du dépôt

```
configs/            configurations YAML validées (data, constraints, gan_base/A/B/C, eval)
data/splits/        indices des partitions + SHA-256 (versionnés) ; raw/ et processed/ ignorés
src/cybervision/    paquet Python
  config.py         modèles pydantic + règles du cours (validateurs)
  data/ models/ losses/ training/ sampling/ baselines/ evaluation/ utils/
scripts/            pipeline numéroté 01 → 06
notebooks/          notebook Kaggle (phase 3), exploration
api/  web/          application de démonstration (phase 5)
results/            métriques, figures, gpu_time.csv (générés)
outputs/synthetic/  données générées + metadata.json
docs/               decisions.md (ADR), architecture.md, data/model cards, rapport
tests/              unitaires et intégration
tasks.py  Makefile  lanceur de tâches (multi-plateforme)
```

## 17. Configuration

| Fichier | Rôle |
|---|---|
| `configs/data.yaml` | Source, identifiants retirés, classes exclues ou regroupées, partition, régimes, scaler, sélection |
| `configs/constraints.yaml` | Contraintes de plausibilité déclaratives (noms *snake_case* canoniques) |
| `configs/gan_base.yaml` | Budget et architecture communs à A, B et C |
| `configs/gan_{A,B,C}.yaml` | Ajouts propres à chaque variante (héritage `extends`) |
| `configs/eval.yaml` | Classifieurs, graines, régimes, ratios, bootstrap, seuil de quasi-doublons |

Chaque fichier est validé par un modèle pydantic de `src/cybervision/config.py`. Une clé inconnue ou une configuration contraire au protocole est rejetée. C'est le cas, par exemple, de moins de 3 graines, d'un seul ratio, ou d'une pénalité de plausibilité activée dans A.

## 18. Tests et qualité

```bash
uv run python tasks.py test     # pytest + couverture
uv run python tasks.py lint     # ruff + mypy --strict
```

| Groupe | Ce qui est vérifié |
|---|---|
| `tests/unit/test_config.py` | Configurations valides, budget identique A/B/C, règles du protocole, héritage, immutabilité |
| `tests/unit/test_utils.py` | Graines reproductibles, SHA-256, JSON stable, YAML, logger |
| `tests/unit/test_data_units.py` | Noms canoniques, étiquettes, horloge 12 h, coupures temporelles, régimes emboîtés, scaler et inverse PyTorch différentiable, aller-retour 8×8, contraintes, sélection |
| `tests/integration/test_data_pipeline.py` | **Anti-fuite et équité** sur un faux CIC-IDS2017 reproduisant les défauts du vrai : partitions disjointes, ordre temporel strict par fenêtre, partition non faite par jour, scaler sans val ni test (valeur extrême placée dans le test), même sous-ensemble réduit pour le générateur et le classifieur, absence d'IP, doublons supprimés, gel et détection d'altération, déterminisme, mode Kaggle `--rebuild-processed` |

## 19. Données produites

`TODO — phase 6` : `outputs/synthetic/`, organisé par modèle × classe × ratio, avec `metadata.json`. Voir aussi la data card.

## 20. Ressources de calcul

`TODO — à remplir après exécution` : GPU utilisé et temps réellement consommé (`results/gpu_time.csv`).

## 21. Limites et points de vigilance

- Une seule graine pour le générateur, faute de budget.
- CIC-IDS2017 contient des erreurs d'étiquetage et des artefacts documentés. La version corrigée les atténue sans les supprimer.
- La matrice 8×8 n'a pas de sens spatial. Les convolutions s'interprètent avec prudence.
- Le régime réduit est simulé, et ne reproduit pas une rareté naturelle.
- Les classes rares ont été exclues ou regroupées.
- Les données synthétiques ne sont pas du trafic réel.

## 22. Déclaration d'utilisation de code existant et d'assistants IA

- **Code de départ autorisé :** [PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN) (eriklindernoren), comme référence pour la structure WGAN-GP. Les parties reprises seront signalées dans les en-têtes des fichiers concernés.
- **Assistant IA :** le dépôt a été construit avec l'assistance de **Claude Code (Anthropic)**, pour l'échafaudage, la configuration, les tests et la documentation de la phase 1. Les parties concernées sont tracées dans l'historique git, via la ligne `Co-Authored-By` des commits.
- La contribution propre du groupe doit rester identifiable par commits et par modules (section 23).

## 23. Équipe et contributions

| Membre | Contributions |
|---|---|
| [Nom 1] | `TODO` |
| [Nom 2] | `TODO` |
| [Nom 3] | `TODO` |

## 24. Références

- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP, 2018.
- G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE SPW, 2021.
- M. Arjovsky, S. Chintala, L. Bottou. *Wasserstein GAN.* ICML, 2017.
- I. Gulrajani et al. *Improved Training of Wasserstein GANs.* NeurIPS, 2017.
- T. Miyato, M. Koyama. *cGANs with Projection Discriminator.* ICLR, 2018.
- N. V. Chawla et al. *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 2002.
- L. Xu et al. *Modeling Tabular Data using Conditional GAN (CTGAN).* NeurIPS, 2019.

## 25. Licence

Le code est sous licence [MIT](LICENSE). CIC-IDS2017 reste soumis aux conditions du Canadian Institute for Cybersecurity et n'est pas redistribué.
