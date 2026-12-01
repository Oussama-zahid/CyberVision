# Journal des décisions (ADR)

Format court : contexte → décision → conséquences. Statuts : *Proposée*, *Acceptée*, *Remplacée*.
Les ADR marquées « à confirmer en phase 2 » seront complétées avec les effectifs réels après nettoyage.

---

## ADR-001 — Version de CIC-IDS2017
**Statut :** Acceptée (2026-12-01), à confirmer en phase 2 selon la disponibilité du téléchargement.
**Contexte.** Le CSV « MachineLearningCVE » d'origine ne contient pas la colonne `Timestamp`, indispensable à la partition temporelle. Des erreurs d'étiquetage et des artefacts de CICFlowMeter ont été documentés (Engelen et al., 2021).
**Décision.** Utiliser la version corrigée d'Engelen, Rimmer et Joosen (2021), qui conserve les horodatages. Repli : `GeneratedLabelledFlows` du CIC, qui contient aussi le `Timestamp`.
**Conséquences.** Les noms de colonnes diffèrent légèrement entre versions. Ils sont donc normalisés en *snake_case* dès le chargement, et `configs/constraints.yaml` utilise ces noms canoniques. Les identifiants (Flow ID, IP, ports) et le `Timestamp` sont retirés des variables : le `Timestamp` ne sert qu'à ordonner la partition.

## ADR-002 — Classes trop rares
**Statut :** Acceptée, effectifs à confirmer en phase 2.
**Contexte.** Heartbleed, Infiltration et Web Attack – SQL Injection ne comptent que quelques dizaines de flux. Une partition 70/30 puis un régime à 1 % y laisseraient 0 à 1 exemple.
**Décision.** Exclure ces trois classes. Regrouper Web Attack – Brute Force et Web Attack – XSS en `WebAttack`, deux attaques HTTP applicatives sur la même cible le même jour.
**Conséquences.** Le nombre de classes passe de 15 à 12 : 11 attaques plus BENIGN, sous réserve des effectifs. Le regroupement est déclaré comme limite.

## ADR-003 — Classes minoritaires du régime réduit
**Statut :** Acceptée, liste figée en phase 2.
**Décision.** Une classe est minoritaire si son effectif dans le train est inférieur à 1 % du train total après nettoyage, sauf liste explicite dans `configs/data.yaml`. Les régimes conservent 1 %, 5 % ou 10 % du train de ces classes, avec un plancher de `min_rows_per_class` lignes et une graine fixée. Les autres classes ne sont pas réduites.
**Conséquences.** Le générateur et le classifieur « réel seul » reçoivent exactement les mêmes indices (règle d'équité, vérifiée par test).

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
