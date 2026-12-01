# Journal des décisions (ADR)

Format court : contexte → décision → conséquences. Statuts : *Proposée*, *Acceptée*, *Remplacée*.
Les ADR marquées « à confirmer en phase 2 » seront complétées avec les effectifs réels après nettoyage.

---

## ADR-001 — Version de CIC-IDS2017
**Statut :** Acceptée, révisée le 2026-12-01.
**Contexte.** Le CSV « MachineLearningCVE » ne contient pas la colonne `Timestamp`, indispensable à la partition temporelle. La version corrigée d'Engelen et al. (2021) n'était pas disponible pour l'équipe.
**Décision.** Utiliser les CSV **GeneratedLabelledFlows / TrafficLabelling** du CIC : 8 fichiers, 85 colonnes, avec `Timestamp`. La copie privée sur Kaggle est `oussamazahid8/trafficlabelling`. Les noms de colonnes sont normalisés en *snake_case*.
**Conséquences.** Les erreurs d'étiquetage signalées par Engelen et al. ne sont pas corrigées. C'est déclaré comme limite. Les défauts du format sont traités dans les ADR-011 et ADR-012. Les SHA-256 des 8 fichiers bruts figurent dans `data/splits/manifest.json`.

## ADR-002 — Classes trop rares
**Statut :** Acceptée, effectifs mesurés dans `results/cleaning_report.csv`.
**Décision.** Exclure Heartbleed (11 flux), Infiltration (36) et Web Attack – SQL Injection (21). Regrouper Web Attack – Brute Force (1 507) et Web Attack – XSS (652) en `WebAttack`, deux attaques HTTP applicatives contre la même cible le même jour.
**Conséquences.** Il reste **11 classes** : BENIGN et 10 attaques. Le regroupement est déclaré comme limite.

## ADR-003 — Classes minoritaires et régimes réduits
**Statut :** Acceptée.
**Décision.** Une classe est minoritaire si son effectif dans le train est inférieur à 1 % du train total, après nettoyage. Huit classes sont concernées : Bot, DoS GoldenEye, DoS Slowhttptest, DoS slowloris, FTP-Patator, PortScan, SSH-Patator et WebAttack. Pour chacune, une permutation aléatoire est tirée avec une graine fixée. Le régime *f* garde les `max(20, ⌈f·n⌉)` premières lignes. Les régimes sont donc **emboîtés** : 1 % ⊂ 5 % ⊂ 10 % ⊂ train complet. BENIGN, DDoS et DoS Hulk ne sont jamais réduits.
**Validation et test ne sont pas réduits.** La fiche ne réduit que le train. La validation sert uniquement à la sélection : seuils, λ, itérations. Elle est utilisée à l'identique par toutes les conditions (réel seul, SMOTE, A/B/C) et ne sert jamais à l'ajustement. Elle n'apporte donc d'avantage à aucune condition.
**Conséquences.** Le générateur et le classifieur obtiennent leurs lignes par le même point d'accès, `cybervision.data.store.load_partition`, ce qui est vérifié par test. Les statistiques non supervisées (sélection des variables, validation des contraintes) sont calculées sur le plus petit régime, `reduced_1pct`, que tous les autres contiennent.

## ADR-004 — Normalisation
**Statut :** Acceptée.
**Décision.** Appliquer `sign(x)·log1p(|x|)`, puis un min-max sur [−1, 1], ajusté sur le **train réduit uniquement**. L'inverse est implémenté en PyTorch, de façon différentiable, pour la pénalité de plausibilité.
**Conséquences.** Les queues lourdes (durées, octets/s) sont compressées. Les valeurs hors bornes générées sont tolérées avant le post-traitement, puis mesurées comme violations.

## ADR-005 — Classifieurs d'évaluation et classifieur auxiliaire
**Statut :** Acceptée.
**Décision.** L'évaluation utilise LightGBM et un MLP, chacun avec 3 graines. La perte auxiliaire optionnelle de C utilise un petit MLP **distinct**, gelé et entraîné sur le train réduit. Il n'est jamais utilisé pour l'évaluation.
**Conséquences.** La perte auxiliaire fait l'objet d'une ablation (C avec et sans).

## ADR-006 — Gestion des dépendances
**Statut :** Acceptée.
**Décision.** `uv` gère les dépendances avec `uv.lock`, qui épingle les versions exactes. PyTorch CPU vient de l'index officiel `whl/cpu` en local et en CI. Kaggle utilise son torch CUDA préinstallé.

## ADR-007 — Ratios synthétique/réel
**Statut :** Acceptée.
**Décision.** Deux ratios : +100 % et +300 % de l'effectif réduit de chaque classe rare (`synthetic_ratios: [1.0, 3.0]`). La quantité est identique pour A, B, C et SMOTE.

## ADR-008 — Poste de développement Windows avec Smart App Control
**Statut :** Acceptée (2026-12-01).
**Contexte.** Sur le poste local, la politique Windows « Application Control » bloque le module `sklearn/ensemble/_hist_gradient_boosting/splitting.pyd`, quelle que soit la version (1.6 → 1.9). Le blocage touche donc `sklearn.ensemble` (RandomForest) et `imbalanced-learn` (SMOTE). torch, lightgbm, pandas et scipy se chargent.
**Décision.** Le code n'importe `sklearn.ensemble` et `imblearn` que dans les modules qui en ont besoin, jamais au niveau du paquet. Les tests qui en dépendent utilisent `pytest.importorskip` et tournent en CI Linux, dans Docker ou sur Kaggle. Aucun contournement de la politique de sécurité n'est tenté.
**Conséquences.** Localement, ces tests sont signalés « skipped ». La CI Linux reste la référence pour la suite complète.

## ADR-009 — Hyperparamètres WGAN-GP
**Statut :** Acceptée.
**Décision.** λ = 10, n_critic = 5, Adam(lr = 1e-4, β = (0.0, 0.9)), aucune BatchNorm dans le critique. Ce sont les valeurs de Gulrajani et al. (2017). La pénalité de gradient est calculée par échantillon, et la BatchNorm couplerait les échantillons d'un lot. Le nombre d'itérations est choisi une fois sur validation, puis figé pour A, B et C.

## ADR-010 — Kaggle comme environnement d'exécution de référence
**Statut :** Acceptée (2026-12-01), choix de l'équipe.
**Contexte.** Le poste Windows local ne peut pas charger `sklearn.ensemble` ni `imbalanced-learn` (ADR-008). Le WSL2 et la désactivation de Smart App Control ont été écartés. Kaggle fournit un GPU gratuit (environ 30 h par semaine et par compte) et une image Linux où ces bibliothèques sont préinstallées.
**Décision.**
- **Poste local (Windows) :** écriture du code, tests unitaires rapides, lint, API et frontend. Les tests dépendant de `sklearn.ensemble` ou d'`imblearn` sont ignorés (`importorskip`).
- **Kaggle :** exécution de référence du pipeline de données, de l'entraînement A/B/C, de l'évaluation complète (Random Forest, SMOTE) et de la suite de tests complète.
- **Installation sur Kaggle :** `pip install -e . --no-deps`, puis installation des seules dépendances manquantes. Le torch CUDA et le scikit-learn de l'image sont conservés. Les versions réellement utilisées sont journalisées dans `results/environment.json` à chaque exécution.
- **Chemins :** les dossiers d'entrée (`/kaggle/input/...`) et de sortie (`/kaggle/working/...`) sont passés en arguments ou en variables d'environnement, jamais codés en dur.
- **Artefacts :** les résultats, checkpoints et partitions produits sur Kaggle sont rapatriés dans le dépôt (`data/splits/`, `results/`). Les checkpoints lourds sont publiés comme dataset Kaggle privé.
**Conséquences.** `requires-python` est élargi à `>=3.11,<3.14` pour suivre l'image Kaggle. Les versions exactes peuvent différer entre le poste local (`uv.lock`) et Kaggle : c'est déclaré comme limite et tracé dans `environment.json`. La CI GitHub (Linux) reste le contrôle automatique de la suite de tests.

## ADR-011 — Nettoyage : artefacts et doublons
**Statut :** Acceptée (2026-12-01). Effectifs dans `results/cleaning_report.csv`.
**Décision, dans l'ordre :**
1. Supprimer les lignes entièrement vides (288 602 dans le fichier WebAttacks).
2. Supprimer les lignes avec NaN ou ±inf (2 867 lignes, surtout dans les débits `flow_bytes_s` et `flow_packets_s`).
3. Supprimer les lignes avec une valeur **négative impossible** dans une variable de `non_negative` (2 920 lignes) : durée, temps inter-arrivées, longueur d'en-tête. Ce sont des artefacts de CICFlowMeter. `init_win_bytes_*` vaut −1 quand le champ est absent et n'est pas concerné.
4. Supprimer les **doublons exacts**, définis comme des vecteurs de variables identiques une fois les identifiants retirés. C'est l'objet appris par les modèles, et des doublons en train et en test seraient une fuite. On garde la première occurrence dans le temps : 512 202 lignes supprimées.
5. Supprimer **toutes** les occurrences des vecteurs vus sous plusieurs étiquettes (politique `drop_all`, 82 453 lignes). Ces vecteurs sont indiscernables et ne peuvent pas être appris.

**Conséquence majeure.** PortScan passe de 158 930 flux bruts à 1 850 flux uniques. 76 265 de ses flux sont identiques à des flux BENIGN : ce sont de très courtes sondes SYN. 80 689 autres sont des doublons exacts. C'est une caractéristique documentée de CIC-IDS2017, qu'il faut signaler dans le rapport. La politique alternative `keep_first` est disponible dans `configs/data.yaml` pour une analyse de sensibilité.
**Vérification.** 2 230 233 lignes restent, avec 0 doublon de vecteurs (testé).

## ADR-012 — Horodatages : horloge 12 h et résolution à la minute
**Statut :** Acceptée.
**Constat.** Les horodatages sont au format jour/mois et sur une horloge de **12 h sans AM/PM**. Les fichiers de l'après-midi vont de 1:00 à 5:04, et ceux de mardi et mercredi mélangent matin et après-midi. La résolution est de **1 minute**, sauf le lundi, qui a les secondes.
**Décision.** Une heure inférieure à 8 reçoit +12 h, la capture couvrant environ 8 h–17 h 30. Une heure hors de [8 h, 18 h) après correction est rejetée : aucune n'a été observée. Dans une fenêtre, l'ordre suit (timestamp, fichier, ligne). Une coupure 70/30 ou 85/15 tombant à l'intérieur d'une minute est **déplacée au changement de minute le plus proche**. Tous les flux d'une même minute restent ainsi du même côté, ce qui donne un ordre **strict**, max(train) < min(val) ≤ max(val) < min(test), testé.
**Conséquences.** Les proportions réelles s'écartent un peu de 70/30 pour les attaques en rafale. La part de test va de 0,24 (DoS Slowhttptest) à 0,35 (PortScan). Elle est publiée dans `data/splits/intervals.csv`.

## ADR-013 — Identifiants et variables retirées
**Statut :** Acceptée.
**Décision.** Retirer `flow_id`, les IP et ports source et destination, `protocol` et `timestamp` avant toute écriture. Le port de destination est un raccourci connu (port 80 pour les attaques web) et touche à la vie privée. `protocol` est catégoriel, ce que le cWGAN-GP continu ne modélise pas. `fwd_header_length_1` est une copie exacte de `fwd_header_length`.
**Conséquences.** Aucune IP n'apparaît dans `data/processed`, `data/splits` ni `results/`, ce qui est vérifié par test avec une expression régulière IPv4.

## ADR-014 — Sélection des variables et contraintes effectives
**Statut :** Acceptée.
**Décision.** La sélection est calculée sur le train `reduced_1pct`. Elle supprime d'abord les variables constantes (10 : flags BWD, URG et CWE, et 6 variables « bulk » toujours nulles). Les membres des contraintes d'ordre et de cohérence des totaux (31 variables) sont **protégés** de l'élagage par corrélation, car leur redondance est précisément la structure que la pénalité de B doit faire respecter. Les autres variables sont élaguées si |ρ| > 0,98, la corrélation de Pearson étant calculée sur sign·log1p. Cela supprime 12 variables, dont les copies exactes `subflow_*`, `avg_*_segment_size`, `syn_flag_count` (identique à `fwd_psh_flags`) et `ece_flag_count` (identique à `rst_flag_count`).
**Résultat.** **54 variables** sur 76 : 30 compteurs, 18 continues et 6 drapeaux binaires (`data/splits/feature_meta.json`). L'encodage 8×8 laisse 10 cases masquées.
**Contraintes.** Chaque contrainte de `configs/constraints.yaml` est validée sur les vrais flux d'entraînement de `reduced_1pct`, soit 1 307 479 lignes. 72 contraintes sont conservées, avec 0 % de violation. Deux sont rejetées car fausses sur des données réelles : `fwd_iat_total ≤ flow_duration` (5,2 % de violations) et son équivalent backward (2,3 %), une particularité de CICFlowMeter. Le jeu effectif est figé dans `data/splits/constraints_effective.yaml`.
**Limite.** Le taux de violation de la non-négativité vaut 0 % sur les données réelles par construction, puisque le nettoyage a retiré ces artefacts (ADR-011).
