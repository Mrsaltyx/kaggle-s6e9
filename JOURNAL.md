# Journal des expériences — Kaggle Playground S6E9

Compétition : https://www.kaggle.com/competitions/playground-series-s6e9
**Métrique : ROC AUC** — classification binaire `Will_Buy_EV` (Yes 17,5 % / No 82,5 %), 668k train / 286k test.
Deadline : 30/09/2026. Repo créé le 02/09 (jour 2 de la compète).

**Résultat final : 46ᵉ / 3 575 équipes (top 1,29 %) — public 0.94677, privé 0.94567 (v10).**

**Playbook S6E7→S6E8 appliqué** (voir `Mrsaltyx/kaggle-s6e8-smartphone-addiction`) :
baseline honnête précoce, journal de chaque soumission, priorité au méta-ensemble fold-safe,
sélection finale = meilleur OOF honnête. Zéro hack LB/ID — le shakeup pardonne seulement la validation honnête.

## EDA (02/09, jour 2)

- **0 % de missing partout** (train = test, toutes lignes complètes) — régime opposé à S6E8.
- 0 doublon exact train↔test.
- **Signal = règles quasi-déterministes** (dataset synthétique) :
  `Range_Anxiety_Level` High 0.001 / Medium 0.042 / Low 0.189 ;
  `Subsidy_Available` No 0.006 / Yes 0.275 ;
  `Environmental_Concern_Level` 0.006 → 0.518 (monotone parfait) ;
  `Annual_Income_USD` 0.044 → 0.337 (monotone) ;
  `Home_Charging_Possible` 0.127 / 0.196 (modéré).
- **Quasi-plates** : Age, Daily_Commute_km (faible négatif), Number_of_Cars_Owned,
  Charging_Stations_*, Gender, City_Type, Current_Car_Type.
- Top LB jour 2 : **0.94644** (380 équipes) — le plafond semble ~0.95-0.97, marge énorme
  sur les features plates (interactions règles×numériques à exploiter).

## Journal des expériences

| # | Version | Approche | OOF AUC | LB | Verdict |
|---|---|---|---|---|---|
| 1 | v1 | Baseline XGB (hist, cuda) 5-fold × 2 seeds, cats ordinales, NaN natifs | 0.942010 | **0.94167** | ✅ Ticket planté jour 2, transfert honnête (−0.0003). Run kernel 3 min sur T4. À 0.0048 du top (0.94644) — la marge est dans les interactions règles×numériques et le méta-ensemble, pas dans le single model |
| 2 | v2 | XGB enrichi : digits positions −4..3, freq encoding, dataset orig 10k (itzzomkar), folds figés SKF(5,42). Bug target mixte int/str corrigé | 0.944049 | **0.94408** | ✅ +0.0024 LB. Transfert parfait OOF→LB |
| 3 | v3 | Méta-stack 27 membres (golem 17 + naji 7 + v1/v2), LR logit C=0.05 « A global » + blend percentile w=0.30 (naji XGB Triple TE), dedup Spearman 0.9995 | 0.946288 | **0.94641** | ✅ +0.0023 LB. Doctrine anti-shakeup validée |
| 4 | v4 | Optuna 30 trials/algo sur fold 0 figé, refit 5 folds figés, features v2 : XGB / LGBM / CatBoost | XGB 0.944284 / LGBM 0.944220 / CAT 0.944009 | — (membres pour v5) | ✅ Tuning modeste mais diversifiant ; utilisés comme membres de stack |
| 5 | v5 | Méta-stack v2 : 40 membres chargés → 36 après dedup (golem + naji + megayak 6 vues/ensemble/RealMLP + v1/v2 + 3 Optuna). « B disag » C=0.05 + blend percentile w=0.40 megayak_A. Merge megayak sur id (leur partition ≠ SKF(5,42), jamais leurs fold/target) | 0.946362 | **0.94643** | ✅ Nouveau meilleur LB. À ~0.0003 du pack de tête (0.94676), hors outlier suspect Alicia 0.94945 |
| 6 | v6 | v5 + membre medvax/blamerx (OOF vérifié 0.946312, lignage LB 0.94648) | 0.946391 | **0.94650** | ✅ Jour J |
| 7 | v7 | Membres fingerprint maison : ledger marcmaldonado structurel (sans target) + TE fold-safe valeur exacte income, XGB/LGBM params Optuna v4 | XGB 0.945480 / LGBM 0.945383 | — (membres) | ✅ Honnêtes mais redondants avec hirge_fingerprint/heuljax (v9 rejetée) |
| 8 | v8 | Stack 56→52 membres : + heuljax GLM generator-aware (0.946400) + XGB donor (0.946309) + HiRGE singles (cat_native 0.945322…) + HiRGE fingerprint (0.945498). Blends HiRGE nested/maxcv exclus (sélection sur CV = OOF optimiste) | 0.946608 | **0.94674** | ✅ +0.00024 LB, gros saut |
| 9 | v9 | v8 + membres v7 | 0.946606 | — | ❌ Rejetée (< v8). Doctrine tenue |
| 10 | v10 | v9 + goodpjw2008 LR-margin residual GBDT (residual_lgbm 0.946462, glm 0.946342) + leur stack publié (0.946638, LB 0.94675). Blend percentile w=0.50 (bord de grille) | 0.946635 | **0.94677** | ✅ **Meilleur LB final — soumission retenue** |
| 11 | v11 | v10 + grille blend élargie 0→1 + notre stack v8 en membre (dédupé ≈ goodpjw_stack) | 0.946640 | 0.94676 | ⚖️ OOF meilleur mais LB −0.00001 : bruit. v10 conservée |

## Surveillance (bibliothèques OOF publiques, top LB)

| Date | Bibliothèque OOF | Top LB | Notre LB | Écart | Action |
|---|---|---|---|---|---|
| 2026-09-02 | — (compète jour 2, aucune bib) | 0.94644 | — | — | Baseline v1 en cours |
| 2026-09-25 | golem (17) + naji (8) + megayak (6 vues + RealMLP, membres les plus forts ~0.9463) | 0.94945 (Alicia, outlier suspect) / 0.94676 (pack) | **0.94643** (v5) | −0.0003 vs pack | v5 soumise. Réserve : piste « generator fingerprints » (marcmaldonado) si on veut viser 0.949 — complexe, à évaluer seulement si nécessaire. 7 soumissions restantes aujourd'hui, deadline 30/09 |
| 2026-09-30 (jour J) | + medvax/blamerx (0.946312), heuljax GLM (0.946400) + XGB donor (0.946309), HiRGE singles + fingerprint (0.945498), goodpjw2008 LR-margin (residual_lgbm 0.946462, stack 0.946638) | 0.94945 (Alicia) / 0.94697 (Elefante=heuljax) | **0.94677** (v10) | −0.0002 vs pack | Finale : v10 retenue. naji OOF hub sans fichiers, lucifer19 48-engine test-only → exclus (doctrine). 6 soumissions non utilisées |

## Enseignements S6E9 (25/09)

- Le méta-stack fold-safe sur bibliothèques OOF publiques reste le levier principal : +0.0048 LB entre v1 single model et v5 stack.
- La déduplication Spearman > 0.9995 est indispensable : megayak_B ≈ megayak_A, G_realmlp_3seed ≈ G_realmlp_10fold, megayak_ensemble ≈ megayak_A — sans dedup, le stack surpondère des clones.
- L'Optuna tuning single-model (v4) apporte peu en absolu (+0.0002 vs v2 sur XGB) mais ajoute de la diversité au stack.
- Transfert OOF→LB quasi parfait sur toutes les versions (±0.0001) : la partition SKF(5,42) figée est fiable, aucun signe de shakeup.

## Enseignements S6E9 (30/09, jour J)

- Les sorties de kernels publics (parquets OOF/test) sont stackables comme les datasets OOF — vérifier systématiquement `kernel_sources` des pipelines au top (heuljax, goodpjw2008) : c'est là qu'était le +0.0003 du jour J.
- Le LR-margin residual GBDT de goodpjw2008 (GBDT boosté depuis le logit d'un GLM generator-aware) est le signal le plus fort de la compète (0.946462 seul).
- Rejeter les sources non validables (test-only : lucifer19 48-engine, naji hub sans fichiers) et les blends sélectionnés sur CV (HiRGE nested/maxcv) : discipline inchangée même sous pression de deadline.
- v11 (OOF +0.000005 vs v10) a perdu 0.00001 sur LB : à ce niveau, les différences sont du bruit — inutile de brûler du quota pour du ±0.00001.
