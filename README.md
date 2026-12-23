# Kaggle Playground S6E9 — Predicting Electric Vehicle Purchases

**46ᵉ / 3 575 équipes (top 1,29 %) — ROC AUC privé 0.94567, public 0.94677.**

Prédire l'intention d'achat d'un véhicule électrique (`Will_Buy_EV`, classification binaire
déséquilibrée 17,5 % / 82,5 %) à partir de données tabulaires synthétiques
(668k lignes train / 286k test). Compétition [Kaggle Playground Series S6E9](https://www.kaggle.com/competitions/playground-series-s6e9),
métrique **ROC AUC**, deadline 30/09/2026.

## Résultat

| | Score |
|---|---|
| Rang final | **46 / 3 575** (top 1,29 %) |
| Public LB (v10) | 0.94677 |
| Private LB (v10) | 0.94567 |

Sélection du modèle final exclusivement sur validation out-of-fold honnête
(partition `StratifiedKFold(5, seed=42)` figée) — jamais sur feedback du leaderboard :
aucun shakeup entre public et privé (le #1 public, un outlier suspect à 0.94945,
a chuté à la révélation des labels privés).

## Approche

Solution finale (**v10**, `notebooks/kernel-v10/`) : méta-ensemble de **50+ modèles
out-of-fold** (noyaux publics de la communauté + membres maison), empilés par
régression logistique régularisée en espace logit, avec déduplication stricte
par corrélation de Spearman (> 0.9995) et blend percentile calibré sur OOF.

- **Modèles** : XGBoost / LightGBM / CatBoost (paramètres Optuna v4), régression
  logistique « generator-aware » (heuljax), GBDT résiduels à marge LR (goodpjw2008),
  RealMLP et variantes DL (megayak).
- **Feature engineering** : encodages ordinaux des règles quasi-déterministes du
  générateur synthétique (`Range_Anxiety_Level`, `Subsidy_Available`,
  `Environmental_Concern_Level`, `Annual_Income_USD`), features de position de
  chiffres (digits −4..3), frequency encoding, « empreintes » du dataset original.
- **Validation** : CV figée `SKF(5, 42)` partagée par la communauté → OOF comparables
  et transfert OOF→LB quasi parfait (±0.0001 sur toutes les versions).
- **Rejets disciplinés** : prédictions test-only, blends sélectionnés sur CV
  optimiste, sources non validables — même sous pression de deadline.

Journal complet des 11 itérations (scores OOF/LB, verdicts, enseignements) : [JOURNAL.md](JOURNAL.md).

## Structure

```
notebooks/            11 kernels versionnés (ipynb + kernel-metadata.json)
  kernel/             v1  — baseline XGB (jour 2)
  kernel-v2/          v2  — XGB enrichi (digits, freq encoding, dataset original)
  kernel-v3/          v3  — méta-stack 27 membres
  kernel-v4/          v4  — Optuna tuning XGB/LGBM/CatBoost (membres)
  kernel-v5..v11/     v5→v11 — méta-stacks itératifs (v10 = soumission finale)
src/                  scripts générateurs de kernels + code source des stacks
logs/                 logs d'exécution Kaggle de chaque version
orig-dataset/         dataset original EV (features « fingerprint », 692 Ko)
docs/                 post LinkedIn récapitulatif
data/                 données de la compétition (non versionnées — voir data/README.md)
```

## Reproduction

1. Télécharger les données dans `data/` (voir [data/README.md](data/README.md)).
2. Les notebooks s'exécutent sur Kaggle (chemins `/kaggle/input/...`) : chaque dossier
   `notebooks/kernel-vN/` est autonome (`kaggle kernels push` depuis le dossier).
   Les dépendances (datasets OOF, kernel sources) sont déclarées dans chaque
   `kernel-metadata.json`.
3. Les scripts `src/gen_kernel_v*.py` régénèrent les notebooks v4→v11
   (à lancer depuis la racine du dépôt : `python src/gen_kernel_v10.py`).

---

## English summary

**46th / 3,575 teams (top 1.29%)** — Kaggle Playground S6E9, binary prediction of
electric vehicle purchase intent (tabular, ROC AUC; 668k train / 286k test rows).
Final solution: a meta-ensemble of 50+ out-of-fold models (community + own
XGBoost/LightGBM/CatBoost members), stacked with a regularized logistic regression
in logit space, strict Spearman-correlation deduplication, and frozen
`StratifiedKFold(5, 42)` validation — model selection on honest OOF only
(private 0.94567 / public 0.94677, no leaderboard shakeup).
See [JOURNAL.md](JOURNAL.md) for the full experiment log.
