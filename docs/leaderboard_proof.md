# Preuve du classement S6E9

Résultat annoncé dans le README : **46e/3 575 au classement final** (top 1,29 %), score privé **0,94567**, score public 0,94677 (kernel v10).

## Vérifications indépendantes effectuées

| Source | Ce qu'elle prouve | Lien |
|---|---|---|
| Page compétition Kaggle | Compétition officielle, 3 575 équipes | https://www.kaggle.com/competitions/playground-series-s6e9 |
| CLIST (miroir de leaderboard) | Classement final indexé, position de `Mrsalty` | https://clist.by/standings/predicting-electric-vehicle-purchases-beginner-tabular-roc-auc-score-70060647/ |
| Vérification API Kaggle du 02/10/2026 | `private 0.94567 (v10)`, `public 0.94677` | journal du projet (`JOURNAL.md`) |

## Comment re-vérifier soi-même

1. Ouvrir la page CLIST ci-dessus et chercher `Mrsalty` dans le classement final.
2. Ou, avec les credentials Kaggle : `kaggle competitions leaderboard playground-series-s6e9 -s` et chercher `Mrsalty`.

Les scores locaux (OOF, CV) sont quant à eux reproductibles depuis les kernels et logs de ce dépôt.
