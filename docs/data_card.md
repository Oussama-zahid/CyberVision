# Fiche de données (data card) — CyberVision Gen

> Version 1, phase 2, 2026-12-01. Tous les effectifs proviennent de `results/cleaning_report.csv` et de `results/data_stats.csv`, générés par `scripts/01_prepare_data.py`. La section sur les données synthétiques sera complétée en phase 6.

## 1. Source

| Élément | Valeur |
|---|---|
| Jeu | CIC-IDS2017 (Sharafaldin et al., 2018), Canadian Institute for Cybersecurity, UNB |
| Version | `GeneratedLabelledFlows` / `TrafficLabelling` : 8 CSV, 85 colonnes, avec `Timestamp` ([ADR-001](decisions.md)) |
| Période | Du lundi 3 au vendredi 7 juillet 2017, 8 h–17 h, réseau de test simulé |
| Accès | https://www.unb.ca/cic/datasets/ids-2017.html. Copie Kaggle **privée** `oussamazahid8/trafficlabelling` |
| Licence | Conditions du CIC. Les fichiers sources ne sont **pas redistribués** par ce dépôt |
| Intégrité | SHA-256 des 8 fichiers bruts dans `data/splits/manifest.json` |

## 2. Vie privée

Le trafic est généré dans un banc d'essai, mais les fichiers contiennent des adresses IP et des identifiants de flux. `flow_id`, les IP et ports source et destination, `protocol` et `timestamp` sont **retirés avant toute écriture** ([ADR-013](decisions.md)). L'horodatage ne sert qu'à ordonner la partition. Un test vérifie qu'aucune adresse IPv4 n'apparaît dans `data/processed`, `data/splits` ou `results/`.

## 3. Nettoyage

L'ordre des étapes suit l'[ADR-011](decisions.md). Les doublons sont supprimés **avant** la partition.

| Classe | Brut, non vide | Exclue | NaN/inf | Négatif impossible | Vecteur à étiquettes contradictoires | Doublon exact |
|:--|--:|--:|--:|--:|--:|--:|
| BENIGN | 2 273 097 | 0 | 1 777 | 2 731 | 1 178 | 373 146 |
| Bot | 1 966 | 0 | 10 | 0 | 120 | 423 |
| DDoS | 128 027 | 0 | 2 | 19 | 6 | 8 |
| DoS GoldenEye | 10 293 | 0 | 0 | 5 | 0 | 7 |
| DoS Hulk | 231 073 | 0 | 949 | 159 | 4 882 | 52 528 |
| DoS Slowhttptest | 5 499 | 0 | 0 | 0 | 0 | 271 |
| DoS slowloris | 5 796 | 0 | 0 | 0 | 2 | 411 |
| FTP-Patator | 7 938 | 0 | 3 | 4 | 0 | 2 004 |
| Heartbleed | 11 | 11 | — | — | — | — |
| Infiltration | 36 | 36 | — | — | — | — |
| PortScan | 158 930 | 0 | 126 | 0 | 76 265 | 80 689 |
| SSH-Patator | 5 897 | 0 | 0 | 2 | 0 | 2 678 |
| Web Attack – Brute Force → WebAttack | 1 507 | 0 | 0 | 0 | 0 | 37 au total pour WebAttack |
| Web Attack – SQL Injection | 21 | 21 | — | — | — | — |
| Web Attack – XSS → WebAttack | 652 | 0 | 0 | 0 | 0 | (voir ligne précédente) |
| **Total** | **2 830 743** | **68** | **2 867** | **2 920** | **82 453** | **512 202** |

Il reste **2 230 233 flux uniques** répartis en **11 classes**.

**À retenir :** 99 % des flux PortScan disparaissent. Leurs vecteurs de variables sont soit identiques à des flux BENIGN, soit des doublons exacts. Il s'agit surtout de très courtes sondes SYN.

## 4. Partition temporelle et régimes réduits

La partition se fait dans chaque fenêtre classe × jour, triée par horodatage. Les premiers 70 % vont au train et à la validation, les derniers 30 % au test. La validation correspond aux derniers 15 % du train. Les coupures sont alignées sur les changements de minute ([ADR-012](decisions.md)). Les régimes réduits ne concernent que le train des 8 classes minoritaires, et sont emboîtés ([ADR-003](decisions.md)).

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
| **Total** | **1 327 939** | **1 309 312** | **1 308 277** | **1 307 479** | **232 963** | **669 331** |

Le plancher est de 20 lignes par classe. Les limites exactes de chaque fenêtre, avec leurs horodatages min et max, sont dans `data/splits/intervals.csv`.

## 5. Variables

Il y a **54 variables numériques** sur 76 candidates : 30 compteurs, 18 continues et 6 drapeaux binaires. Leur liste ordonnée, leur type et leurs bornes d'entraînement sont dans `data/splits/feature_meta.json`. La méthode de sélection et ses motifs sont décrits dans l'[ADR-014](decisions.md) et dans `results/feature_selection_report.csv`. Le scaler sign·log1p puis min-max sur [−1, 1] est ajusté par régime, sur le train réduit uniquement (`data/splits/scaler_<régime>.json`).

## 6. Contraintes de plausibilité

Le jeu effectif est figé dans `data/splits/constraints_effective.yaml`. Il compte 72 contraintes, toutes respectées par 100 % des vrais flux d'entraînement : non-négativité, valeurs entières, drapeaux binaires, 8 ordres min ≤ moyenne ≤ max, et 3 cohérences de totaux. Deux contraintes candidates ont été rejetées car violées par les données réelles. Le détail est dans `results/constraints_real_train.csv`.

## 7. Limites connues

- Les erreurs d'étiquetage de CIC-IDS2017 (Engelen et al., 2021) ne sont pas corrigées dans cette version.
- Le trafic provient d'un banc d'essai de 5 jours. Il n'est pas représentatif d'un réseau de production.
- L'horodatage est à la minute, avec une horloge de 12 h reconstruite. Les proportions train/test vont de 65/35 à 76/24 selon la fenêtre.
- Les classes rares sont exclues ou regroupées, et la rareté du régime réduit est simulée.
- PortScan est presque entièrement retiré par la déduplication. Ses performances porteront sur des sondes atypiques.

## 8. Usage prévu

Ce jeu sert à la recherche académique sur l'augmentation de données pour la détection d'intrusion. Il n'est **pas** destiné à entraîner un IDS de production. Les données synthétiques produites ne constituent pas du trafic réel.
