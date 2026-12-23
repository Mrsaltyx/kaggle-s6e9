# Genere notebooks/kernel-v10/ : v9 + membres goodpjw2008 (residual GBDT LR-margin + leur stack)
import json
import os

CODE = open("src/v5_code.txt", encoding="utf-8").read()

CODE = CODE.replace(
    "# S6E9 v5 — meta-stack fold-safe v2 (playbook S6E8)",
    "# S6E9 v10 — meta-stack fold-safe final v3 : v9 + goodpjw2008 (residual_lgbm 0.946462, residual_xgb, glm, stack)",
    1,
)

EXTRA_LOADERS = '''
# --- medvax/blamerx : oof.csv (id,pred) + submission.csv (id,TARGET), merge sur id ---
mo = [p for p in glob.glob("/kaggle/input/**/oof.csv", recursive=True)
      if "medvax" in p.lower()]
if mo:
    ms = os.path.join(os.path.dirname(mo[0]), "submission.csv")
    if os.path.exists(ms):
        do = train[["id"]].merge(pd.read_csv(mo[0]), on="id", how="left")
        dt = test[["id"]].merge(pd.read_csv(ms), on="id", how="left")
        add("medvax_blamerx", do["pred"], dt[TARGET])
else:
    print("[warn] medvax absent", flush=True)

# --- heuljax GLM + XGB donor (parquets kernel_outputs, merge sur id) ---
for op in glob.glob("/kaggle/input/**/oof/*_OOF.parquet", recursive=True):
    base = os.path.basename(op)[:-len("_OOF.parquet")]
    td = os.path.join(os.path.dirname(os.path.dirname(op)), "test_preds",
                      base + "_TEST.parquet")
    if not os.path.exists(td):
        continue
    do = train[["id"]].merge(pd.read_parquet(op), on="id", how="left")
    dt = test[["id"]].merge(pd.read_parquet(td), on="id", how="left")
    bu = base.upper()
    nm = "heuljax_glm" if "LOGREG" in bu else ("heuljax_xgb_donor" if "XGB" in bu else "heuljax_" + base.lower())
    add(nm, do["oof_pred"], dt["test_pred"])

# --- HiRGE singles (paires oof_X.npy / test_blend_single_X.npy), blends exclus ---
for op in glob.glob("/kaggle/input/**/oof_*.npy", recursive=True):
    if "hirge" not in op.lower():
        continue
    m = os.path.basename(op)[4:-4]
    tp = os.path.join(os.path.dirname(op), f"test_blend_single_{m}.npy")
    if os.path.exists(tp):
        add(f"hirge_{m}", np.load(op), np.load(tp))

# --- HiRGE fingerprint ---
fpo = [p for p in glob.glob("/kaggle/input/**/fingerprint__oof__*.npy", recursive=True)
       if "hirge" in p.lower()]
if fpo:
    fpt = os.path.join(os.path.dirname(fpo[0]),
                       "fingerprint__test__test_hirge_fingerprint.npy")
    if os.path.exists(fpt):
        add("hirge_fingerprint", np.load(fpo[0]), np.load(fpt))

# --- nos membres fingerprint v7 (kernel_source) ---
for op in glob.glob("/kaggle/input/**/oof_fp_*.npy", recursive=True):
    m = os.path.basename(op)[4:-4]
    tp = os.path.join(os.path.dirname(op), f"test_{m}.npy")
    if os.path.exists(tp):
        add(f"ours_{m}", np.load(op), np.load(tp))

# --- goodpjw2008 : LR-margin residual GBDT + leur stack (merge sur id) ---
gp = [p for p in glob.glob("/kaggle/input/**/oof_mine.csv", recursive=True)
      if "lr-margin" in p.lower()]
if gp:
    d0 = os.path.dirname(gp[0])
    tm = os.path.join(d0, "test_mine.csv")
    do_m = train[["id"]].merge(pd.read_csv(gp[0]), on="id", how="left")
    dt_m = test[["id"]].merge(pd.read_csv(tm), on="id", how="left")
    for c in ["glm", "residual_lgbm", "residual_xgb"]:
        if c in do_m.columns and c in dt_m.columns:
            add(f"goodpjw_{c}", do_m[c], dt_m[c])
    op2 = os.path.join(d0, "oof_stack.csv")
    sp = os.path.join(d0, "submission.csv")
    if os.path.exists(op2) and os.path.exists(sp):
        do_s = train[["id"]].merge(pd.read_csv(op2)[["id", "stack"]], on="id", how="left")
        dt_s = pd.read_csv(sp)
        add("goodpjw_stack", do_s["stack"], dt_s[TARGET])
else:
    print("[warn] goodpjw absent", flush=True)

print(f"{len(store)} membres charges", flush=True)'''

CODE = CODE.replace(
    'print(f"{len(store)} membres charges", flush=True)',
    EXTRA_LOADERS,
    1,
)

MD = """# S6E9 v10 — Méta-stack final v3 (jour J)

v9 (golem + naji + megayak + medvax + heuljax GLM/XGB + HiRGE singles/fingerprint + v1/v2/v4/v7)
**+ goodpjw2008 LR-margin residual GBDT** (`residual_lgbm` OOF vérifié 0.946462, `residual_xgb` 0.946457,
`glm` 0.946342) **+ leur stack publié** (OOF 0.946638, lignage LB 0.94675).
Merge sur `id`. Sélection au meilleur OOF — une seule soumission.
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
    "id": "mrsaltyx/s6e9-v10-stack-final-v3",
    "title": "s6e9-v10-stack-final-v3",
    "code_file": "s6e9-v10-stack.ipynb",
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
        "medvax/s6e9-medvax-blamerx-oof-predictions",
        "tamerlanomralinov/s6e9-complete-oof-npy-hirge",
    ],
    "competition_sources": ["playground-series-s6e9"],
    "kernel_sources": [
        "mrsaltyx/s6e9-ev-baseline-gpu",
        "mrsaltyx/s6e9-v2-xgb-enrichi",
        "mrsaltyx/s6e9-v4-optuna-members",
        "mrsaltyx/s6e9-v7-fingerprint-members",
        "heuljax/kps6e09-generator-aware-ridge-logistic-regression",
        "heuljax/kps6e09-xgb-sample",
        "goodpjw2008/s6e9-lr-margin-gbdt-oof-stack-lb-0-94675",
    ],
    "category_ids": [],
}

os.makedirs("notebooks/kernel-v10", exist_ok=True)
with open("notebooks/kernel-v10/s6e9-v10-stack.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
with open("notebooks/kernel-v10/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
compile(CODE, "v10", "exec")
print("notebooks/kernel-v10 genere et syntaxe OK:", len(CODE), "chars")
