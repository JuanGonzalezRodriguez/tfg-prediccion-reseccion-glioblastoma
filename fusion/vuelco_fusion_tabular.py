#!/usr/bin/env python3
"""vuelco_fusion_tabular.py — entrada tabular de la fusión del vuelco."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bohb_tabular as BT
import vuelco_bohb as vb

FOLD_REENTRENO = vb.K_INTERNO   # 3


def ajusta(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xi = np.where(np.isnan(X), med, X)
    mu, sd = Xi.mean(axis=0), Xi.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return med, mu, sd


def aplica(X, med, mu, sd):
    return ((np.where(np.isnan(X), med, X) - mu) / sd).astype(np.float32)


def genera(anatomia, gtr_data):
    combo = f"anat_en_{anatomia}"
    D = BT.carga_anat(BT.COMBOS[combo], gtr_data)
    part = vb.cargar_particion(vb.INTERNA, gtr_data / "cv_splits_5fold_444.json")
    pos = {c: i for i, c in enumerate(D["ids"])}
    faltan = [c for c in part["train_val"] + part["test"] if c not in pos]
    if faltan:
        raise SystemExit(f"{len(faltan)} de la cohorte común sin features {anatomia}: {faltan[:5]}")

    claves = [(s, sf["train"], {"train": sf["train"], "val": sf["val"]})
              for s, sf in enumerate(part["subfolds"])]
    claves.append((FOLD_REENTRENO, part["train_val"],
                   {"train": part["train_val"], "test": part["test"]}))
    emb, pid, fold, rol, stats = [], [], [], [], {}
    for k, train, roles in claves:
        med, mu, sd = ajusta(D["X"][[pos[c] for c in train]])
        stats[str(k)] = {"n_train": len(train), "cols_constantes": int((sd == 1.0).sum())}
        for r, ids in roles.items():
            emb.append(aplica(D["X"][[pos[c] for c in ids]], med, mu, sd))
            pid += ids
            fold += [k] * len(ids)
            rol += [r] * len(ids)
    emb = np.vstack(emb)
    return {"emb": emb, "paciente_id": np.array(pid), "fold": np.array(fold, dtype=np.int64),
            "rol": np.array(rol), "columnas": np.array(D["cols"]), "combo": combo,
            "stats": stats, "n_cohorte": len(part["train_val"]) + len(part["test"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anatomia", default=vb.ANATOMIA_FUSION, choices=BT.ANATOMIAS)
    ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    gtr_data = Path(os.environ["GTR_DATA"]).resolve()
    salida = Path(a.salida or gtr_data / "vuelco" / "fusion" /
                  f"tabular_crudas_{a.anatomia}_vuelco.npz")
    salida.parent.mkdir(parents=True, exist_ok=True)

    r = genera(a.anatomia, gtr_data)
    if r["emb"].shape[1] != 111 or not np.isfinite(r["emb"]).all():
        raise SystemExit(f"forma {r['emb'].shape} o valores no finitos")
    np.savez(salida, emb=r["emb"], paciente_id=r["paciente_id"], fold=r["fold"], rol=r["rol"],
             columnas=r["columnas"])
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    meta = {"npz": salida.name, "sha256": sha, "anatomia": a.anatomia, "combo_columnas": r["combo"],
            "dim": int(r["emb"].shape[1]), "filas": int(r["emb"].shape[0]),
            "n_cohorte": r["n_cohorte"], "particion": vb.INTERNA.name,
            "particion_sha256": vb.sha256_fichero(vb.INTERNA),
            "claves_fold": {"0-2": "subfold interno (train/val)",
                            str(FOLD_REENTRENO): "reentreno (train = train+val, test)"},
            "preproceso": "mediana + z-score por columna ajustados en el train de cada clave",
            "por_clave": r["stats"], "columnas": r["columnas"].tolist()}
    salida.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"[fusion] {salida} dim={meta['dim']} filas={meta['filas']} sha256={sha[:16]}")
    for k, v in r["stats"].items():
        print(f"  clave {k}: n_train={v['n_train']} columnas constantes={v['cols_constantes']}")


if __name__ == "__main__":
    main()
