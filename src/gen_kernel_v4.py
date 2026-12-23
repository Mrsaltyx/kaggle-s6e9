import json, ast

code = '''# S6E9 v4 - bibliotheque de membres Optuna (XGB / LGBM / CatBoost)
# Tuning sur le fold 0 de la partition figee, refit 5 folds figes -> OOF + test.
import os
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

TARGET = "Will_Buy_EV"
SEED = 42
N_FOLDS = 5
N_TRIALS = 30

CAND = ["/kaggle/input/competitions/playground-series-s6e9",
        "/kaggle/input/playground-series-s6e9", "./data", "."]
DATA_DIR = next(p for p in CAND if os.path.exists(os.path.join(p, "train.csv")))
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

ORIG_CAND = ["/kaggle/input/datasets/itzzomkar/ev-adoption-behavior-and-range-anxiety",
             "/kaggle/input/ev-adoption-behavior-and-range-anxiety", "./orig-dataset"]
ORIG_DIR = next((p for p in ORIG_CAND if os.path.exists(os.path.join(p, "EV_Adoption_and_Range_Anxiety_Dataset.csv"))), None)

train[TARGET] = (train[TARGET] == "Yes").astype(int)
n = len(train)
y = train[TARGET].to_numpy()

full = train.drop(columns=["id"]).copy()
if ORIG_DIR:
    orig = pd.read_csv(os.path.join(ORIG_DIR, "EV_Adoption_and_Range_Anxiety_Dataset.csv"))
    orig = orig.drop(columns=["Buyer_ID"], errors="ignore")
    orig[TARGET] = (orig[TARGET] == "Yes").astype(int)
    full = pd.concat([full, orig], ignore_index=True)
    print("orig ajoute:", orig.shape)

test_f = test.drop(columns=["id"]).copy()
feat = [c for c in test_f.columns if c != TARGET]
cat_cols = [c for c in feat if full[c].dtype == object]
num_cols = [c for c in feat if c not in cat_cols]

def add_features(df):
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype("category")
    for c in num_cols:
        v = df[c].fillna(0)
        for k in range(-4, 4):
            df[f"{c}_digit{k}"] = (v // (10 ** k) % 10).astype("int8")
    return df

full = add_features(full)
test_f = add_features(test_f)
for c in [c for c in full.columns if c != TARGET]:
    freq = pd.concat([full[c], test_f[c]], axis=0).value_counts(normalize=True)
    full[f"{c}_freq"] = full[c].map(freq).astype("float32")
    test_f[f"{c}_freq"] = test_f[c].map(freq).astype("float32")

X_cols = [c for c in full.columns if c != TARGET]
y_full = full[TARGET].to_numpy()
print("features:", len(X_cols), "| train+orig:", len(full))

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(n), y))
tr0, va0 = folds[0]
tr0_full = np.concatenate([tr0, np.arange(n, len(full))])

import xgboost as xgb

def xgb_objective(trial):
    p = dict(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda",
        max_depth=trial.suggest_int("max_depth", 4, 10),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5, log=True),
        max_cat_to_onehot=4, n_estimators=2000, early_stopping_rounds=100,
    )
    m = xgb.XGBClassifier(**p, random_state=SEED, enable_categorical=True)
    m.fit(full[X_cols].iloc[tr0_full], y_full[tr0_full],
          eval_set=[(full[X_cols].iloc[va0], y_full[va0])], verbose=False)
    return roc_auc_score(y_full[va0], m.predict_proba(full[X_cols].iloc[va0])[:, 1])

print("=== Optuna XGB ===", flush=True)
st = optuna.create_study(direction="maximize")
st.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
print("XGB best:", round(st.best_value, 6), st.best_params, flush=True)

def refit_xgb(params):
    oof = np.zeros(n)
    tst = np.zeros(len(test_f))
    for tr, va in folds:
        tr_full = np.concatenate([tr, np.arange(n, len(full))])
        m = xgb.XGBClassifier(**params, random_state=SEED, enable_categorical=True)
        m.fit(full[X_cols].iloc[tr_full], y_full[tr_full],
              eval_set=[(full[X_cols].iloc[va], y_full[va])], verbose=False)
        oof[va] = m.predict_proba(full[X_cols].iloc[va])[:, 1]
        tst += m.predict_proba(test_f[X_cols])[:, 1] / N_FOLDS
    return oof, tst

xgb_params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                  device="cuda", max_cat_to_onehot=4, n_estimators=2000,
                  early_stopping_rounds=100, **st.best_params)
oof_xgb, tst_xgb = refit_xgb(xgb_params)
print("XGB tune OOF:", round(roc_auc_score(y, oof_xgb), 6), flush=True)
np.save("oof_xgb_opt.npy", oof_xgb)
np.save("test_xgb_opt.npy", tst_xgb)

import lightgbm as lgb

def lgb_objective(trial):
    p = dict(
        objective="binary", metric="auc", verbosity=-1,
        num_leaves=trial.suggest_int("num_leaves", 15, 255),
        max_depth=trial.suggest_int("max_depth", 4, 12),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 300),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        bagging_freq=1,
        lambda_l2=trial.suggest_float("lambda_l2", 1e-2, 10, log=True),
        n_estimators=2000,
    )
    m = lgb.LGBMClassifier(**p, random_state=SEED)
    m.fit(full[X_cols].iloc[tr0_full], y_full[tr0_full],
          eval_set=[(full[X_cols].iloc[va0], y_full[va0])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return roc_auc_score(y_full[va0], m.predict_proba(full[X_cols].iloc[va0])[:, 1])

print("=== Optuna LGBM ===", flush=True)
st2 = optuna.create_study(direction="maximize")
st2.optimize(lgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
print("LGBM best:", round(st2.best_value, 6), st2.best_params, flush=True)

def refit_lgbm(params):
    oof = np.zeros(n)
    tst = np.zeros(len(test_f))
    for tr, va in folds:
        tr_full = np.concatenate([tr, np.arange(n, len(full))])
        m = lgb.LGBMClassifier(**params, random_state=SEED)
        m.fit(full[X_cols].iloc[tr_full], y_full[tr_full],
              eval_set=[(full[X_cols].iloc[va], y_full[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict_proba(full[X_cols].iloc[va])[:, 1]
        tst += m.predict_proba(test_f[X_cols])[:, 1] / N_FOLDS
    return oof, tst

lgb_params = dict(objective="binary", metric="auc", verbosity=-1, bagging_freq=1,
                  n_estimators=2000, **st2.best_params)
oof_lgbm, tst_lgbm = refit_lgbm(lgb_params)
print("LGBM tune OOF:", round(roc_auc_score(y, oof_lgbm), 6), flush=True)
np.save("oof_lgbm_opt.npy", oof_lgbm)
np.save("test_lgbm_opt.npy", tst_lgbm)

from catboost import CatBoostClassifier

cat_idx = [X_cols.index(c) for c in cat_cols]

def cat_objective(trial):
    p = dict(
        loss_function="Logloss", eval_metric="AUC", task_type="GPU",
        depth=trial.suggest_int("depth", 4, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
        random_strength=trial.suggest_float("random_strength", 0.1, 10, log=True),
        bagging_temperature=trial.suggest_float("bagging_temperature", 0, 5),
        iterations=2000, od_wait=100, verbose=False,
    )
    m = CatBoostClassifier(**p, random_seed=SEED, cat_features=cat_idx)
    m.fit(full[X_cols].iloc[tr0_full], y_full[tr0_full],
          eval_set=(full[X_cols].iloc[va0], y_full[va0]), verbose=False)
    return roc_auc_score(y_full[va0], m.predict_proba(full[X_cols].iloc[va0])[:, 1])

print("=== Optuna CatBoost ===", flush=True)
st3 = optuna.create_study(direction="maximize")
st3.optimize(cat_objective, n_trials=N_TRIALS, show_progress_bar=False)
print("CAT best:", round(st3.best_value, 6), st3.best_params, flush=True)

def refit_cat(params):
    oof = np.zeros(n)
    tst = np.zeros(len(test_f))
    for tr, va in folds:
        tr_full = np.concatenate([tr, np.arange(n, len(full))])
        m = CatBoostClassifier(**params, random_seed=SEED, cat_features=cat_idx)
        m.fit(full[X_cols].iloc[tr_full], y_full[tr_full],
              eval_set=(full[X_cols].iloc[va], y_full[va]), verbose=False)
        oof[va] = m.predict_proba(full[X_cols].iloc[va])[:, 1]
        tst += m.predict_proba(test_f[X_cols])[:, 1] / N_FOLDS
    return oof, tst

cat_params = dict(loss_function="Logloss", eval_metric="AUC", task_type="GPU",
                  iterations=2000, od_wait=100, verbose=False, **st3.best_params)
oof_cat, tst_cat = refit_cat(cat_params)
print("CAT tune OOF:", round(roc_auc_score(y, oof_cat), 6), flush=True)
np.save("oof_cat_opt.npy", oof_cat)
np.save("test_cat_opt.npy", tst_cat)

print("DONE. 3 membres Optuna sauvegardes (oof/test npy).")
'''

ast.parse(code)

md = """# S6E9 v4 — Bibliothèque de membres Optuna (XGB / LGBM / CatBoost)

- Tuning Optuna (30 trials/algo) sur le fold 0 de la partition figée SKF(5, seed 42)
- Refit honnête 5 folds figés → OOF + test positionnels (stackables avec la communauté)
- Features enrichies v2 (digits + frequency + dataset original)
- Sortie : 3 paires `oof_*_opt.npy` / `test_*_opt.npy` pour le méta-stack
"""

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": code.splitlines(keepends=True)},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
os.makedirs('notebooks/kernel-v4', exist_ok=True)
json.dump(nb, open('notebooks/kernel-v4/s6e9-v4-optuna.ipynb', 'w', encoding='utf-8'), indent=1)

meta = {
  "id": "mrsaltyx/s6e9-v4-optuna-members",
  "title": "S6E9 v4 Optuna Members",
  "code_file": "s6e9-v4-optuna.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "dataset_sources": ["itzzomkar/ev-adoption-behavior-and-range-anxiety"],
  "competition_sources": ["playground-series-s6e9"],
  "kernel_sources": [],
  "category_ids": []
}
json.dump(meta, open('notebooks/kernel-v4/kernel-metadata.json', 'w'), indent=2)
print('kernel v4 pret, syntaxe OK')
