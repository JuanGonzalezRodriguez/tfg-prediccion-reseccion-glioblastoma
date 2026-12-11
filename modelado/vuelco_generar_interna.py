#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

FOLD = "fold_0"
K = 3
SEMILLA = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtr-data", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()

    raiz = Path(a.gtr_data)
    ruta_cv = raiz / "cv_splits_5fold_444.json"
    bruto = ruta_cv.read_bytes()
    cv = json.loads(bruto)
    cortes = cv["metadata"]["age_tertile_cuts"]
    f0 = cv["folds"][FOLD]
    pool = sorted(f0["train"] + f0["val"])
    test = sorted(f0["test"])
    assert len(set(pool)) == len(pool) and not set(pool) & set(test), "fold_0 con solape"

    filas = {r["ID"]: r for r in csv.DictReader(open(raiz / "hucalike/tables/cohort_final.csv"))}

    def estrato(cid):
        r = filas[cid]
        edad = float(r["Age_at_scan_years"])
        return f"{r['GTR_over90percent']}|t{int(np.searchsorted(cortes, edad, side='right'))}"

    y = np.array([estrato(c) for c in pool])
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEMILLA)
    subfolds = []
    for tr, va in skf.split(np.zeros(len(pool)), y):
        subfolds.append({"train": [pool[i] for i in tr], "val": [pool[i] for i in va]})

    salida = {
        "fold_externo": FOLD,
        "k_interno": K,
        "semilla": SEMILLA,
        "estratos": "GTR_over90percent × tercil_edad (cortes de cv_splits_5fold_444)",
        "cv_splits_sha256": hashlib.sha256(bruto).hexdigest(),
        "train_val": pool,
        "test": test,
        "subfolds": subfolds,
    }
    Path(a.salida).write_text(json.dumps(salida, indent=1) + "\n")
    print(f"pool={len(pool)} test={len(test)} subfolds="
          f"{[(len(s['train']), len(s['val'])) for s in subfolds]}")
    pos = {c for c in pool if filas[c]["GTR_over90percent"] == "Y"}
    print("GTR en val por subfold:",
          [round(sum(c in pos for c in s["val"]) / len(s["val"]), 3) for s in subfolds])


if __name__ == "__main__":
    main()
