# Ébauche post LinkedIn — Kaggle S6E9

## Version anglaise (recommandée pour la portée)

---

🏁 Just wrapped up Kaggle's Playground Series S6E9 — Predicting Electric Vehicle Purchases (668k rows, ROC AUC).

**Final result: #46 out of 3,575 teams (top 1.3%)** — up from #121 in the previous episode. Progress I'm proud of. 📈

But the number isn't the interesting part. The methodology is:

🔬 **Discipline beats complexity.** Every single model I submitted was selected on honest out-of-fold validation — never on leaderboard feedback. Public score: 0.94677. Private score: 0.94567. No shakeup, no surprises. Meanwhile, the public #1 (a suspicious 0.94945 outlier) dropped hard once private labels were revealed — exactly as expected.

🧩 **Standing on the shoulders of the community.** My final solution was a meta-ensemble stacking 50+ publicly shared out-of-fold models (generator-aware logistic regression, LR-margin residual GBDTs, XGBoost/LightGBM/CatBoost variants, neural nets), with a ridge logistic regression in logit space and strict correlation-based deduplication.

⚙️ **What actually moved the needle:**
→ Frozen cross-validation folds shared by the community (comparable, honest OOF everywhere)
→ Digit-position & frequency features exposing synthetic-data generation artifacts
→ "Generator fingerprint" features from the original dataset the synthetic data was built from
→ Optuna hyperparameter tuning (small gains alone, real value as ensemble diversity)

❌ **What I rejected:** every blend I couldn't validate honestly — test-only predictions, CV-selected ensembles with optimistic scores. Under deadline pressure, saying no is the hardest and most valuable skill.

The gap between #121 and #46 wasn't a better model. It was a better process.

#Kaggle #MachineLearning #DataScience #EnsembleLearning #FeatureEngineering

---

## Version française (alternative)

---

🏁 Je viens de terminer la compétition Kaggle Playground Series S6E9 — prédiction d'achat de véhicules électriques (668k lignes, métrique ROC AUC).

**Résultat final : 46ᵉ sur 3 575 équipes (top 1,3 %)** — contre 121ᵉ à l'épisode précédent. 📈

Mais le chiffre n'est pas le plus intéressant. La méthodologie, si :

🔬 **La discipline bat la complexité.** Chaque soumission a été sélectionnée sur validation out-of-fold honnête — jamais sur le leaderboard public. Score public : 0,94677. Score privé : 0,94567. Aucun shakeup. Pendant ce temps, le #1 public (un 0,94945 suspect) a chuté dès la révélation des labels privés — comme prévu.

🧩 **Sur les épaules de la communauté.** Ma solution finale : un méta-ensemble de 50+ modèles out-of-fold partagés publiquement (régression logistique "generator-aware", GBDT résiduels à marge LR, variantes XGBoost/LightGBM/CatBoost, réseaux de neurones), empilés par régression logistique régularisée en espace logit, avec déduplication stricte par corrélation.

⚙️ **Ce qui a vraiment fait la différence :**
→ Des folds de validation figés, partagés par la communauté (OOF honnêtes et comparables partout)
→ Features de position de chiffres et de fréquence, révélant les artefacts de génération synthétique
→ Des features "empreinte du générateur" issues du dataset original
→ Le tuning Optuna (petits gains seuls, vraie valeur en diversité d'ensemble)

❌ **Ce que j'ai refusé :** tout blend non validable honnêtement — prédictions test-only, ensembles sélectionnés sur CV optimiste. Sous pression de deadline, savoir dire non est la compétence la plus dure et la plus précieuse.

L'écart entre la 121ᵉ et la 46ᵉ place, ce n'était pas un meilleur modèle. C'était un meilleur processus.

#Kaggle #MachineLearning #DataScience

---
