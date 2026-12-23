# Genere notebooks/kernel-v6/ : v5 + membre medvax/blamerx (OOF verifie 0.946312, merge sur id)
import json
import os

CODE = open("src/v5_code.txt", encoding="utf-8").read()

# Remplacer l'en-tete
CODE = CODE.replace(
    "# S6E9 v5 — meta-stack fold-safe v2 (playbook S6E8)",
    "# S6E9 v6 — meta-stack fold-safe v3 (playbook S6E8) : v5 + membre medvax/blamerx",
    1,
)

# Ajouter le loader medvax juste avant le comptage des membres
MEDVAX_LOADER = '''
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

print(f"{len(store)} membres charges", flush=True)'''

CODE = CODE.replace(
    'print(f"{len(store)} membres charges", flush=True)',
    MEDVAX_LOADER,
    1,
)

MD = """# S6E9 v6 — Méta-stack v3 fold-safe (jour J)

v5 (golem + naji + megayak + v1/v2 + Optuna v4) **+ membre medvax/blamerx**
(blend XGB fold-safe + window encodings, OOF vérifié 0.946312, lignage LB 0.94648).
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
    "id": "mrsaltyx/s6e9-v6-stack-medvax",
    "title": "s6e9-v6-stack-medvax",
    "code_file": "s6e9-v6-stack.ipynb",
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
    ],
    "competition_sources": ["playground-series-s6e9"],
    "kernel_sources": [
        "mrsaltyx/s6e9-ev-baseline-gpu",
        "mrsaltyx/s6e9-v2-xgb-enrichi",
        "mrsaltyx/s6e9-v4-optuna-members",
    ],
    "category_ids": [],
}

os.makedirs("notebooks/kernel-v6", exist_ok=True)
with open("notebooks/kernel-v6/s6e9-v6-stack.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
with open("notebooks/kernel-v6/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
compile(CODE, "v6", "exec")
print("notebooks/kernel-v6 genere et syntaxe OK:", len(CODE), "chars")
