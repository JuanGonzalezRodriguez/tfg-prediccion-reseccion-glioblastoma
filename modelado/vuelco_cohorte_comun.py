#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parents[2]
CONFIG = RAIZ_REPO / "00_pipeline" / "config"
sys.path.insert(0, str(RAIZ_REPO / "modelado9"))


def sha(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def ids_imagen_cnn(g):
    ids = set()
    for r in csv.DictReader(open(g / "hucalike/tables/sri24_manifest.csv")):
        rutas = [r[k] for k in ("t1ce_path", "flair_path", "mask_path", "brainmask_path")]
        if r["cls_ready"] == "1" and all(Path(p).exists() for p in rutas):
            ids.add(r["ID"])
    return ids


def ids_imagen_fm(g):
    raiz = g / "preprocessed/sri24_t1ce_flair_t1_t2_1mm"
    lab = json.loads((raiz / "labelsTr.json").read_text())
    return {c for c in lab
            if (raiz / "nnUNetResEncUNetLPlans_3d_fullres" / f"{c}.b2nd").exists()
            and (raiz / "masks160" / f"{c}.npz").exists()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escribir", action="store_true")
    a = ap.parse_args()
    g = Path(os.environ["GTR_DATA"]).resolve()
    import bohb_tabular as BT

    universo = {r["ID"]: r for r in csv.DictReader(open(g / "hucalike/tables/cohort_final.csv"))}
    frentes = {
        "imagen_cnn_vit": ids_imagen_cnn(g),
        "imagen_fm": ids_imagen_fm(g),
        "baseline_sexo": set(BT.carga_anat(BT.COMBOS["baseline"], g)["ids"]),
        "radiomica": set(BT.carga_radiomica(BT.COMBOS["radiomica_en_t1ce"], g, False)["ids"]),
        "anat_atlas": set(BT.carga_anat(BT.COMBOS["anat_en_atlas"], g)["ids"]),
        "anat_fastsurfer": set(BT.carga_anat(BT.COMBOS["anat_en_fastsurfer"], g)["ids"]),
        "anat_lit": set(BT.carga_anat(BT.COMBOS["anat_en_lit"], g)["ids"]),
    }
    comun = set(universo)
    for v in frentes.values():
        comun &= v
    comun = sorted(comun)

    caidos = {}
    for cid in sorted(set(universo) - set(comun)):
        fuera = [k for k, v in frentes.items() if cid not in v]
        caidos[cid] = {"falta_en": fuera, "GTR": universo[cid]["GTR_over90percent"]}

    print(f"universo cohort_final = {len(universo)}")
    for k, v in frentes.items():
        print(f"  {k:16s} n={len(v)}  fuera del universo={len(v - set(universo))}")
    print(f"INTERSECCIÓN = {len(comun)}  (caen {len(caidos)})")
    for cid, d in caidos.items():
        print(f"  {cid}  GTR={d['GTR']}  falta en: {', '.join(d['falta_en'])}")

    ruta_cv = g / "cv_splits_5fold_444.json"
    base = json.loads((CONFIG / "vuelco_fold0_interna3.json").read_text())
    if base["cv_splits_sha256"] != sha(ruta_cv):
        raise SystemExit("cv_splits_5fold_444.json distinto del fijado")
    s = set(comun)
    part = {
        "fold_externo": base["fold_externo"], "k_interno": base["k_interno"],
        "semilla": base["semilla"], "estratos": base["estratos"],
        "cv_splits_sha256": base["cv_splits_sha256"],
        "origen": "vuelco_fold0_interna3.json restringido a la cohorte común (sin re-sorteo)",
        "origen_sha256": sha(CONFIG / "vuelco_fold0_interna3.json"),
        "cohorte_comun_n": len(comun),
        "cohorte_comun_sha256": hashlib.sha256(("\n".join(comun) + "\n").encode()).hexdigest(),
        "train_val": [c for c in base["train_val"] if c in s],
        "test": [c for c in base["test"] if c in s],
        "subfolds": [{"train": [c for c in sf["train"] if c in s],
                      "val": [c for c in sf["val"] if c in s]} for sf in base["subfolds"]],
    }
    assert len(part["train_val"]) + len(part["test"]) == len(comun)
    for sf in part["subfolds"]:
        assert set(sf["train"]) | set(sf["val"]) == set(part["train_val"])
        assert not set(sf["train"]) & set(sf["val"])
    gtr = {c for c in comun if universo[c]["GTR_over90percent"] == "Y"}

    def resumen(lst):
        return f"{len(lst)} ({len(lst) - len(set(lst) & gtr)} no-GTR / {len(set(lst) & gtr)} GTR)"
    print(f"train+val = {resumen(part['train_val'])};  test = {resumen(part['test'])}")
    for i, sf in enumerate(part["subfolds"]):
        print(f"  subfold {i}: train {resumen(sf['train'])}  val {resumen(sf['val'])}")
    print(f"caen del test: {sorted(set(base['test']) - s)}")

    if not a.escribir:
        print("(sin --escribir: no se escribe nada)")
        return
    (CONFIG / "vuelco_cohorte_comun.txt").write_text("\n".join(comun) + "\n")
    (CONFIG / "vuelco_cohorte_comun.json").write_text(json.dumps({
        "n": len(comun), "sha256_txt": sha(CONFIG / "vuelco_cohorte_comun.txt"),
        "n_por_frente": {k: len(v) for k, v in frentes.items()},
        "caidos": caidos, "universo": "hucalike/tables/cohort_final.csv",
    }, indent=1, ensure_ascii=False) + "\n")
    salida = CONFIG / "vuelco_fold0_interna3_comun.json"
    salida.write_text(json.dumps(part, indent=1) + "\n")
    print(f"escrito {salida.name} sha256={sha(salida)}")


if __name__ == "__main__":
    main()
