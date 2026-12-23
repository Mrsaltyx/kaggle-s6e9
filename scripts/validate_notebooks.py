"""Validation syntaxique des notebooks et metadonnees Kaggle (sans execution).

Les notebooks demandent les donnees de la competition : on ne les execute pas,
on verifie seulement qu'ils sont des nbformat valides et que chaque
kernel-metadata.json est un JSON coherent avec son code_file.
"""
import json
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
errors: list[str] = []

notebooks = sorted(ROOT.glob("notebooks/**/*.ipynb"))
if not notebooks:
    errors.append("aucun notebook trouve sous notebooks/")

for path in notebooks:
    rel = path.relative_to(ROOT)
    try:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        if not code_cells:
            errors.append(f"{rel}: aucune cellule de code")
        print(f"OK {rel} ({len(nb.cells)} cellules)")
    except Exception as exc:  # nbformat.ValidationError, json.JSONDecodeError, ...
        errors.append(f"{rel}: {exc}")

    meta_path = path.parent / "kernel-metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("code_file") != path.name:
                errors.append(
                    f"{meta_path.relative_to(ROOT)}: code_file={meta.get('code_file')!r}"
                    f" != {path.name!r}"
                )
        except json.JSONDecodeError as exc:
            errors.append(f"{meta_path.relative_to(ROOT)}: JSON invalide: {exc}")

if errors:
    print("\n".join(f"ERREUR {e}" for e in errors), file=sys.stderr)
    sys.exit(1)
print(f"\n{len(notebooks)} notebooks valides.")
