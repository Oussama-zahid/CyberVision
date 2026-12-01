# Architecture

> Document vivant : les schémas des réseaux sont détaillés en phase 3.

## Pipeline complet

```mermaid
flowchart LR
    RAW[CIC-IDS2017 CSV<br/>Engelen 2021] --> CLEAN[Nettoyage<br/>NaN/inf, constantes,<br/>doublons exacts, IP retirées]
    CLEAN --> SEL[Sélection ≤ 64 variables<br/>+ métadonnées]
    SEL --> SPLIT[Partition temporelle 70/30<br/>par fenêtre classe×jour<br/>val = fin du train]
    SPLIT --> FROZEN[(data/splits/<br/>indices + SHA-256)]
    FROZEN --> RED[Régimes réduits<br/>1 % / 5 % / 10 %]
    RED --> SCALER[Scaler log1p + min-max<br/>ajusté sur train réduit]
    SCALER --> GAN{cWGAN-GP}
    GAN --> A[A : référence]
    GAN --> B[B : + plausibilité]
    GAN --> C[C : + classes rares]
    RED --> SMOTE[SMOTE]
    A & B & C --> POST[Post-traitement<br/>désactivable]
    POST --> EVAL[Évaluation<br/>fidélité · plausibilité ·<br/>mémorisation · utilité]
    SMOTE --> EVAL
    SPLIT -. test réel uniquement .-> EVAL
    EVAL --> RES[(results/)]
    RES --> API[FastAPI]
    API --> WEB[React]
```

## Encodage 8×8

Un vecteur de d ≤ 64 variables, dans l'ordre fixé par `feature_meta`, remplit la matrice ligne par ligne. Les cases d'indice ≥ d sont mises à 0 et marquées par un masque de remplissage `M ∈ {0,1}^{8×8}`. Le décodage relit les d premières cases. L'aller-retour est exact, ce qui est vérifié par test. Cette mise en matrice ne crée aucune relation spatiale physique.

## Variantes

| Variante | Générateur | Critique | Pertes |
|---|---|---|---|
| A | MLP, `[z ‖ emb(y)]` | MLP, `[x ‖ emb(y)]` | WGAN + GP |
| B | identique à A | identique à A | A + λ_p · pénalité de plausibilité |
| C | embedding injecté à chaque couche | critique à projection | B + échantillonnage équilibré (+ perte aux. optionnelle) |
| Ablation | convolutif sur la matrice 8×8 | identique | identique |
