# Genere notebooks/kernel-v5/ : v3 + loaders megayak (six vues + realmlp) + membres Optuna v4
import json
import os

CODE = r'''# S6E9 v5 — meta-stack fold-safe v2 (playbook S6E8)
# Membres : golem (17, frozen SKF(5,42)) + naji (8) + megayak (6 vues + ensemble + realmlp)
#           + nos v1/v2 + nos membres Optuna v4 (xgb/lgbm/cat tune).
# Stack LR en espace logit, CV honnete sur la partition figee, dedup corr>0.9995,
# candidat blend percentile vs meilleur membre. On soumet le meilleur OOF.
# ATTENTION megayak : leur partition de folds != SKF(5,42) -> on merge sur id,
# on n'utilise JAMAIS leurs colonnes fold / Will_Buy_EV.
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "Will_Buy_EV"
SEED = 42
N_FOLDS = 5
EPS = 1e-6

CAND = ["/kaggle/input/competitions/playground-series-s6e9",
        "/kaggle/input/playground-series-s6e9", "./data", "."]
DATA_DIR = next(p for p in CAND if os.path.exists(os.path.join(p, "train.csv")))
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
sample = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
y = (train[TARGET] == "Yes").astype(int).to_numpy()
n, nt = len(train), len(test)
print("train/test:", n, nt)

def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))

store = {}

def add(name, oof, tst):
    oof = np.asarray(oof, dtype=np.float64).reshape(-1)
    tst = np.asarray(tst, dtype=np.float64).reshape(-1)
    if len(oof) == n and len(tst) == nt and np.isfinite(oof).all() and np.isfinite(tst).all():
        if name not in store:
            store[name] = (oof, tst)
    else:
        print(f"[warn] ignore (shape/NaN): {name}", flush=True)

# --- golem : paires npy positionnelles ---
for op in glob.glob("/kaggle/input/**/oof_*.npy", recursive=True):
    if "golem" not in op.lower():
        continue
    m = os.path.basename(op)[4:-4]
    tp = os.path.join(os.path.dirname(op), f"test_{m}.npy")
    if os.path.exists(tp):
        add(f"golem_{m}", np.load(op), np.load(tp))

# --- naji : CSVs (id + colonne de score) ---
for op in glob.glob("/kaggle/input/**/*_oof.csv", recursive=True):
    if "s6e9-oof" not in op.lower().replace(os.sep, "/"):
        continue
    base = os.path.basename(op)[:-8]
    for suff in ["_test.csv", "_submission.csv"]:
        tp = os.path.join(os.path.dirname(op), base + suff)
        if os.path.exists(tp):
            break
    else:
        continue
    do = pd.read_csv(op)
    dt = pd.read_csv(tp)
    def score_col(df):
        cands = [c for c in df.columns if c != "id" and df[c].dtype != object]
        return cands[-1]
    add(f"naji_{base}", do[score_col(do)], dt[score_col(dt)])

# --- megayak : six vues + realmlp (merge sur id, JAMAIS fold/Will_Buy_EV) ---
EXCL = {"id", "fold", TARGET}
MEGAPAIR = [("oof_six_views.csv", "test_six_views.csv"),
            ("oof_realmlp_g.csv", "test_realmlp_g.csv")]
for of_, tf_ in MEGAPAIR:
    ol = glob.glob(f"/kaggle/input/**/{of_}", recursive=True)
    tl = glob.glob(f"/kaggle/input/**/{tf_}", recursive=True)
    if not (ol and tl):
        print(f"[warn] megayak absent: {of_}", flush=True)
        continue
    do = pd.read_csv(ol[0])
    dt = pd.read_csv(tl[0])
    do = train[["id"]].merge(do, on="id", how="left")
    dt = test[["id"]].merge(dt, on="id", how="left")
    for c in do.columns:
        if c in EXCL or c not in dt.columns or do[c].dtype == object:
            continue
        add(f"megayak_{c}", do[c], dt[c])

# --- nos kernels v1/v2 (kernel_sources) ---
for op in glob.glob("/kaggle/input/**/oof.npy", recursive=True):
    if "golem" in op.lower():
        continue
    tp = os.path.join(os.path.dirname(op), "test_proba.npy")
    if os.path.exists(tp):
        tagr = "ours_v2" if "v2" in op.lower() else "ours_v1"
        add(tagr, np.load(op), np.load(tp))

# --- nos membres Optuna v4 (kernel_source) ---
for op in glob.glob("/kaggle/input/**/oof_*_opt.npy", recursive=True):
    m = os.path.basename(op)[4:-4]
    tp = os.path.join(os.path.dirname(op), f"test_{m}.npy")
    if os.path.exists(tp):
        add(f"optuna_{m}", np.load(op), np.load(tp))

print(f"{len(store)} membres charges", flush=True)

# --- dedup spearman > 0.9995 ---
names = sorted(store)
ranks = {}
for nm in names:
    ranks[nm] = rankdata(store[nm][0]) / n
kept = []
import numpy as _np
for nm in names:
    r = ranks[nm]
    rn = (r - r.mean()) / (r.std() + 1e-12)
    ok = True
    for nm2 in kept:
        r2 = ranks[nm2]
        r2n = (r2 - r2.mean()) / (r2.std() + 1e-12)
        if abs(float(_np.mean(rn * r2n))) > 0.9995:
            print(f"[dedup] {nm} ~= {nm2}", flush=True)
            ok = False
            break
    if ok:
        kept.append(nm)
names = kept
print(f"{len(names)} membres apres dedup: {names}", flush=True)

O = np.column_stack([store[nm][0] for nm in names])
T = np.column_stack([store[nm][1] for nm in names])
OL, TL = logit(O), logit(T)

# AUC par membre (journal)
for i, nm in enumerate(names):
    print(f"  {nm:44s} AUC {roc_auc_score(y, O[:, i]):.6f}", flush=True)

# --- features : logit + desaccord ---
def make_feats(L):
    mu = L.mean(1)
    sd = L.std(1)
    return np.column_stack([L, mu, sd, mu * sd])

XA, XA_t = OL, TL
XB, XB_t = make_feats(OL), make_feats(TL)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(n), y))

def cv_stack(X, C):
    oof = np.zeros(n)
    for tr, va in folds:
        lr = LogisticRegression(C=C, max_iter=2000, n_jobs=-1)
        lr.fit(X[tr], y[tr])
        oof[va] = lr.predict_proba(X[va])[:, 1]
    return oof

results = {}
for label, X in [("A global", XA), ("B disag", XB)]:
    for C in [0.05, 0.5, 5.0]:
        oof = cv_stack(X, C)
        m = roc_auc_score(y, oof)
        results[(label, C)] = (m, oof, X)
        print(f"{label} C={C}: AUC {m:.6f}", flush=True)

best_key = max(results, key=lambda k: results[k][0])
best_m, best_oof, best_X = results[best_key]
print("meilleur candidat:", best_key, round(best_m, 6))

# --- candidat blend percentile : stack vs meilleur membre seul ---
best_single_i = int(np.argmax([roc_auc_score(y, O[:, i]) for i in range(O.shape[1])]))
print("meilleur membre seul:", names[best_single_i],
      round(roc_auc_score(y, O[:, best_single_i]), 6))

def pct(x):
    return rankdata(x) / len(x)

oof_b = pct(best_oof)
r_m = pct(O[:, best_single_i])
best_w, best_auc_b = 0.0, best_m
for w in np.arange(0.0, 0.51, 0.05):
    a = roc_auc_score(y, (1 - w) * oof_b + w * r_m)
    if a > best_auc_b:
        best_auc_b, best_w = a, w
print(f"blend percentile: w_single={best_w:.2f} AUC {best_auc_b:.6f}")

# --- fit final full-data + predictions test ---
label, C = best_key
Xf, Xf_t = (XA, XA_t) if label == "A global" else (XB, XB_t)
lr_full = LogisticRegression(C=C, max_iter=2000, n_jobs=-1).fit(Xf, y)
tst_stack = lr_full.predict_proba(Xf_t)[:, 1]
if best_w > 0:
    final_test = pct((1 - best_w) * pct(tst_stack) + best_w * pct(T[:, best_single_i]))
    final_oof = (1 - best_w) * oof_b + best_w * r_m
else:
    final_test = tst_stack
    final_oof = best_oof

np.save("oof_stack.npy", final_oof)
np.save("test_stack.npy", np.asarray(final_test))
sub = sample.copy()
sub[TARGET] = final_test
sub.to_csv("submission.csv", index=False)
print("soumission ecrite | OOF CV =", round(roc_auc_score(y, final_oof), 6))
'''

MD = """# S6E9 v5 — Méta-stack v2 fold-safe (playbook S6E8)

Pool : golem (17) + naji (8) + **megayak (6 vues + ensemble + RealMLP)** + nos v1/v2 + **nos 3 membres Optuna v4**.
Stack LR en espace logit, CV honnête sur la partition figée SKF(5,42), déduplication Spearman > 0.9995,
candidats A (global) / B (+ désaccord) / blend percentile vs meilleur membre.
Sélection au meilleur OOF — une seule soumission.
⚠️ Megayak : partition de folds différente → merge sur `id`, colonnes `fold` / `Will_Buy_EV` ignorées.
"""

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
         "source": CODE.splitlines(keepends=True)},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

meta = {
    "id": "mrsaltyx/s6e9-v5-meta-stack-v2",
    "title": "S6E9 v5 Meta Stack + Megayak + Optuna",
    "code_file": "s6e9-v5-stack.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [
        "dariushafshar/s6e9-golem-oof-library",
        "najiama/s6e9-oof",
        "megayak/s6e9-six-feature-views-oof-library",
    ],
    "competition_sources": ["playground-series-s6e9"],
    "kernel_sources": [
        "mrsaltyx/s6e9-ev-baseline-gpu",
        "mrsaltyx/s6e9-v2-xgb-enrichi",
        "mrsaltyx/s6e9-v4-optuna-members",
    ],
    "category_ids": [],
}

os.makedirs("notebooks/kernel-v5", exist_ok=True)
with open("notebooks/kernel-v5/s6e9-v5-stack.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
with open("notebooks/kernel-v5/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("notebooks/kernel-v5 genere:", len(CODE), "chars de code")
