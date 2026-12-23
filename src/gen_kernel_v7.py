# Genere notebooks/kernel-v7/ : membres fingerprint (ledger joins + TE income fold-safe), XGB + LGBM, folds figes
import ast
import json
import os

code = '''# S6E9 v7 - membres "generator fingerprints" (marcmaldonado ledger)
# Features v2 (digits+freq+orig) + joins ledger structurels (sans target) +
# target-encoding fold-safe sur la valeur exacte d'income (+orig inclus dans les stats).
# XGB (params Optuna v4) + LGBM (params Optuna v4), folds figes SKF(5,42) -> OOF + test npy.
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

TARGET = "Will_Buy_EV"
SEED = 42
N_FOLDS = 5
SMOOTH = 300.0

CAND = ["/kaggle/input/competitions/playground-series-s6e9",
        "/kaggle/input/playground-series-s6e9", "./data", "."]
DATA_DIR = next(p for p in CAND if os.path.exists(os.path.join(p, "train.csv")))
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

ORIG_CAND = ["/kaggle/input/datasets/itzzomkar/ev-adoption-behavior-and-range-anxiety",
             "/kaggle/input/ev-adoption-behavior-and-range-anxiety", "./orig-dataset"]
ORIG_DIR = next((p for p in ORIG_CAND if os.path.exists(os.path.join(p, "EV_Adoption_and_Range_Anxiety_Dataset.csv"))), None)

LED_CAND = ["/kaggle/input/datasets/marcmaldonado/s6e9-generator-fingerprints",
            "/kaggle/input/s6e9-generator-fingerprints"]
LED_DIR = next((p for p in LED_CAND if os.path.exists(os.path.join(p, "income_value_ledger.csv"))), None)
print("ledger dir:", LED_DIR)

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
INC = "Annual_Income_USD"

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

# --- ledger structurel (aucune info de target) ---
if LED_DIR:
    led = pd.read_csv(os.path.join(LED_DIR, "income_value_ledger.csv"))
    led_s = led[["income", "is_original_value", "original_rows_with_this_income",
                 "nearest_original_income"]].copy()
    led_s["is_original_value"] = led_s["is_original_value"].astype("int8")
    for df in (full, test_f):
        df["_inc"] = df[INC].astype("float64")
        df = df.merge(led_s, left_on="_inc", right_on="income", how="left")
    # merge ci-dessus ne rebind pas df ; faire proprement :
    pass

# (merge propre)
if LED_DIR:
    led_s = led_s.drop(columns=["income"])
    full = full.merge(led_s, left_on="_inc", right_index=False, how="left",
                      suffixes=("", "_drop"))
    # pandas merge sur colonne : utiliser left_on="_inc" avec led indexe par income
print("ETAT INTERMEDIAIRE - ne pas executer tel quel")
'''

# NOTE: ce code est regenere proprement ci-dessous (voir CODE_FINAL)
CODE_FINAL = '''# S6E9 v7 - membres "generator fingerprints" (marcmaldonado ledger)
# Features v2 (digits+freq+orig) + joins ledger structurels (sans target) +
# target-encoding fold-safe sur la valeur exacte d'income (orig inclus dans les stats).
# XGB (params Optuna v4) + LGBM (params Optuna v4), folds figes SKF(5,42) -> OOF + test npy.
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

TARGET = "Will_Buy_EV"
SEED = 42
N_FOLDS = 5
SMOOTH = 300.0

CAND = ["/kaggle/input/competitions/playground-series-s6e9",
        "/kaggle/input/playground-series-s6e9", "./data", "."]
DATA_DIR = next(p for p in CAND if os.path.exists(os.path.join(p, "train.csv")))
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

ORIG_CAND = ["/kaggle/input/datasets/itzzomkar/ev-adoption-behavior-and-range-anxiety",
             "/kaggle/input/ev-adoption-behavior-and-range-anxiety", "./orig-dataset"]
ORIG_DIR = next((p for p in ORIG_CAND if os.path.exists(os.path.join(p, "EV_Adoption_and_Range_Anxiety_Dataset.csv"))), None)

LED_CAND = ["/kaggle/input/datasets/marcmaldonado/s6e9-generator-fingerprints",
            "/kaggle/input/s6e9-generator-fingerprints"]
LED_DIR = next((p for p in LED_CAND if os.path.exists(os.path.join(p, "income_value_ledger.csv"))), None)
print("ledger dir:", LED_DIR)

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
INC = "Annual_Income_USD"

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

# --- ledger structurel (aucune info de target) ---
if LED_DIR:
    led = pd.read_csv(os.path.join(LED_DIR, "income_value_ledger.csv"))
    led_s = led[["income", "is_original_value", "original_rows_with_this_income",
                 "nearest_original_income"]].copy()
    led_s["is_original_value"] = led_s["is_original_value"].astype("float32")
    led_s = led_s.rename(columns={"income": INC})
    before = len(full)
    full = full.merge(led_s, on=INC, how="left")
    assert len(full) == before
    test_f = test_f.merge(led_s, on=INC, how="left")
    for df in (full, test_f):
        df["inc_minus_nearest_orig"] = (df[INC] - df["nearest_original_income"]).astype("float32")
        df["is_original_value"] = df["is_original_value"].fillna(0).astype("int8")
        df["original_rows_with_this_income"] = df["original_rows_with_this_income"].fillna(0).astype("float32")
    print("ledger joint. NaN nearest:", full["nearest_original_income"].isna().mean(),
          test_f["nearest_original_income"].isna().mean())

# --- TE fold-safe sur la valeur exacte d'income ---
# stats calculees sur (folds de train) + orig (orig = donnees externes, toujours "train")
full["inc_val"] = full[INC].astype("float64")
test_f["inc_val"] = test_f[INC].astype("float64")
n_train = n
is_orig = np.zeros(len(full), dtype=bool)
if ORIG_DIR:
    is_orig[n_train:] = True

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(n), y))

def te_stats(idx_tr):
    d = full.iloc[np.concatenate([idx_tr, np.where(is_orig)[0]])]
    g = d.groupby("inc_val")[TARGET].agg(["sum", "count"])
    glob = d[TARGET].mean()
    return g, glob

def te_apply(df, g, glob):
    s = df["inc_val"].map(g["sum"])
    c = df["inc_val"].map(g["count"])
    c = c.fillna(0.0)
    s = s.fillna(0.0)
    rate = (s + SMOOTH * glob) / (c + SMOOTH)
    z = (rate - glob) / np.sqrt(glob * (1 - glob) / (c + 1.0) + 1e-12)
    return rate.astype("float32"), c.astype("float32"), z.astype("float32")

# version full-train pour le test (standard) et par-fold pour l'OOF
g_full, glob_full = te_stats(np.arange(n_train))
for nm, val in zip(["inc_te", "inc_n", "inc_z"], te_apply(test_f, g_full, glob_full)):
    test_f[nm] = val

te_oof = {nm: np.zeros(n_train, dtype="float32") for nm in ["inc_te", "inc_n", "inc_z"]}
for tr, va in folds:
    g, gl = te_stats(tr)
    for nm, val in zip(["inc_te", "inc_n", "inc_z"], te_apply(full.iloc[va], g, gl)):
        te_oof[nm][va] = val.to_numpy()

# pour le fit final : train rows utilisent leur TE OOF (honnete), orig rows leur TE full
full["inc_te"] = 0.0
full["inc_n"] = 0.0
full["inc_z"] = 0.0
full.loc[full.index[:n_train], "inc_te"] = te_oof["inc_te"]
full.loc[full.index[:n_train], "inc_n"] = te_oof["inc_n"]
full.loc[full.index[:n_train], "inc_z"] = te_oof["inc_z"]
if ORIG_DIR:
    r, c_, z_ = te_apply(full.iloc[n_train:], g_full, glob_full)
    full.loc[full.index[n_train:], "inc_te"] = r.to_numpy()
    full.loc[full.index[n_train:], "inc_n"] = c_.to_numpy()
    full.loc[full.index[n_train:], "inc_z"] = z_.to_numpy()

drop_cols = ["inc_val"]
full = full.drop(columns=[c for c in drop_cols if c in full.columns])
test_f = test_f.drop(columns=[c for c in drop_cols if c in test_f.columns])
if "income" in full.columns:
    full = full.drop(columns=["income"])
if "income" in test_f.columns:
    test_f = test_f.drop(columns=["income"])

X_cols = [c for c in full.columns if c != TARGET]
y_full = full[TARGET].to_numpy()
print("features:", len(X_cols), "| train+orig:", len(full))

import xgboost as xgb

XGB_P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
             device="cuda", max_cat_to_onehot=4, n_estimators=2000,
             early_stopping_rounds=100,
             max_depth=6, min_child_weight=3.546833641795657,
             learning_rate=0.02602701233863241, subsample=0.9085422890772946,
             colsample_bytree=0.7060110071665223, reg_lambda=0.6589958585977862,
             reg_alpha=0.4382824670730097)

def refit_xgb(params):
    oof = np.zeros(n)
    tst = np.zeros(len(test_f))
    for tr, va in folds:
        tr_full = np.concatenate([tr, np.where(is_orig)[0]])
        m = xgb.XGBClassifier(**params, random_state=SEED, enable_categorical=True)
        m.fit(full[X_cols].iloc[tr_full], y_full[tr_full],
              eval_set=[(full[X_cols].iloc[va], y_full[va])], verbose=False)
        oof[va] = m.predict_proba(full[X_cols].iloc[va])[:, 1]
        tst += m.predict_proba(test_f[X_cols])[:, 1] / N_FOLDS
    return oof, tst

oof_xgb, tst_xgb = refit_xgb(XGB_P)
print("XGB fingerprint OOF:", round(roc_auc_score(y, oof_xgb), 6), flush=True)
np.save("oof_fp_xgb.npy", oof_xgb)
np.save("test_fp_xgb.npy", tst_xgb)

import lightgbm as lgb

LGB_P = dict(objective="binary", metric="auc", verbosity=-1, bagging_freq=1,
             n_estimators=2000,
             num_leaves=58, max_depth=9, min_data_in_leaf=170,
             learning_rate=0.02132035447174409, feature_fraction=0.937791596030553,
             bagging_fraction=0.9150301906253369, lambda_l2=1.5013845669044017)

def refit_lgbm(params):
    oof = np.zeros(n)
    tst = np.zeros(len(test_f))
    for tr, va in folds:
        tr_full = np.concatenate([tr, np.where(is_orig)[0]])
        m = lgb.LGBMClassifier(**params, random_state=SEED)
        m.fit(full[X_cols].iloc[tr_full], y_full[tr_full],
              eval_set=[(full[X_cols].iloc[va], y_full[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict_proba(full[X_cols].iloc[va])[:, 1]
        tst += m.predict_proba(test_f[X_cols])[:, 1] / N_FOLDS
    return oof, tst

oof_lgbm, tst_lgbm = refit_lgbm(LGB_P)
print("LGBM fingerprint OOF:", round(roc_auc_score(y, oof_lgbm), 6), flush=True)
np.save("oof_fp_lgbm.npy", oof_lgbm)
np.save("test_fp_lgbm.npy", tst_lgbm)

print("DONE. 2 membres fingerprint sauvegardes (oof/test npy).")
'''

ast.parse(CODE_FINAL)

md = """# S6E9 v7 — Membres « generator fingerprints » (jour J)

- Features v2 (digits + freq + orig) **+ ledger marcmaldonado** (joins structurels sans target :
  `is_original_value`, `original_rows_with_this_income`, `nearest_original_income`, distance)
- **TE fold-safe** sur la valeur exacte d'income (`inc_te`, `inc_n`, `inc_z`), orig inclus dans les stats
- XGB + LGBM avec params Optuna v4, folds figés SKF(5,42) → OOF/test npy stackables
- `train_original_map.csv` (labels des lignes originales matchées) volontairement NON utilisé :
  mapping train-only, non reproductible sur test → risque de trou train/test
"""

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CODE_FINAL.splitlines(keepends=True)},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

meta = {
    "id": "mrsaltyx/s6e9-v7-fingerprint-members",
    "title": "s6e9-v7-fingerprint-members",
    "code_file": "s6e9-v7-fingerprint.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [
        "itzzomkar/ev-adoption-behavior-and-range-anxiety",
        "marcmaldonado/s6e9-generator-fingerprints",
    ],
    "competition_sources": ["playground-series-s6e9"],
    "kernel_sources": [],
    "category_ids": [],
}

os.makedirs("notebooks/kernel-v7", exist_ok=True)
json.dump(nb, open("notebooks/kernel-v7/s6e9-v7-fingerprint.ipynb", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
json.dump(meta, open("notebooks/kernel-v7/kernel-metadata.json", "w"), indent=2)
print("kernel v7 pret, syntaxe OK:", len(CODE_FINAL), "chars")
