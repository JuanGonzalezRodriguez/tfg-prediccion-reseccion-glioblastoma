#!/usr/bin/env python3
"""HUCA fase 2 — radiómica de los 7, IDÉNTICA a UPENN."""
import os, sys, json, time, argparse, hashlib
import numpy as np, pandas as pd

GTR_DATA = os.environ.setdefault("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
HUCA = os.environ.setdefault("COHORT_ROOT", f"{GTR_DATA}/huca")
os.environ["DIR_SRI24_INPUT"] = f"{HUCA}/derivatives/sri24_input"   # antes de importar
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stages"))
import radiomica_sri24 as R

OUT = f"{HUCA}/features"
UP_PQ = f"{GTR_DATA}/features7/radiomica_sri24_444.parquet"
UP_PARAMS = f"{GTR_DATA}/features7/radiomica_sri24_444_params.json"
CAMPOS_COHORTE = {"sha256_insumos", "n_filas", "roi_nan", "segundos_paciente", "parquet_sha256"}


def extrae(ids, root, bw, phash, nproc, force):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(nproc, len(ids)), backend="loky", verbose=5)(
        delayed(R.trabajo)(p, bw, root, phash, force) for p in ids)
    err = [(p, m) for p, s, m in res if s == "error"]
    if err:
        sys.exit("errores de extracción: " + "; ".join(f"{p}: {m}" for p, m in err))
    filas = [pd.read_parquet(f"{root}/por_paciente/{p}.parquet") for p in ids]
    metas = {p: json.load(open(f"{root}/por_paciente/{p}.json")) for p in ids}
    return pd.concat(filas, ignore_index=True), metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=7)
    ap.add_argument("--repro", action="store_true", help="segunda extracción en otro root y comparación")
    a = ap.parse_args()
    fallos = []
    ids = [l.strip() for l in open(f"{HUCA}/cohort_ids.txt") if l.strip()]
    assert len(ids) == 7

    # 1. config congelada = la de UPENN
    up = json.load(open(UP_PARAMS))
    bw, bw_sha = R.carga_bw()
    params = R.parametros(bw, bw_sha); phash = R.jhash(params)
    if bw_sha != up["binwidths_file_sha256"]: fallos.append(f"binWidths sha {bw_sha[:12]} ≠ UPENN")
    if params["codigo_sha256"] != up["codigo_sha256"]: fallos.append("código del extractor ≠ UPENN")
    up_core = {k: v for k, v in up.items() if k not in CAMPOS_COHORTE}
    if R.jhash(up_core) != phash:
        dif = [k for k in set(up_core) | set(params) if up_core.get(k) != params.get(k)]
        fallos.append(f"parámetros ≠ UPENN en {dif}")
    if fallos: sys.exit("" + "; ".join(fallos))
    print(f"[huca_radiomica] config = UPENN: binWidths {bw_sha[:12]}, código "
          f"{params['codigo_sha256'][:12]}, PyRadiomics {params['pyradiomics']['version']}, "
          f"params {phash[:12]}", flush=True)

    # 2. extracción
    root = f"{OUT}/radiomica"; os.makedirs(root, exist_ok=True)
    t0 = time.time()
    df, metas = extrae(ids, root, bw, phash, a.nproc, force=False)
    seg = time.time() - t0
    esperadas = R.columnas_esperadas()
    df.insert(1, "en_brazo_tabular", True)

    # 3. columnas == parquet de UPENN (nombre y orden)
    import pyarrow.parquet as pq
    up_cols = pq.read_schema(UP_PQ).names
    ok_cols = list(df.columns) == up_cols
    if not ok_cols:
        fallos.append(f"columnas ≠ UPENN: faltan {sorted(set(up_cols) - set(df.columns))[:5]} "
                      f"sobran {sorted(set(df.columns) - set(up_cols))[:5]}")

    # 4. NaN: solo ROIs enteras < 64 vóxeles
    roi_nan = {p: m["roi_nan"] for p, m in metas.items()}
    nan_sueltos = {}
    for i, p in enumerate(ids):
        for roi in R.ROI_DEF:
            cols = [c for c in esperadas if c.split("_")[1] == roi]
            v = df.loc[i, cols].to_numpy(float)
            n = int(np.isnan(v).sum())
            if roi in roi_nan[p]:
                if n != len(cols): fallos.append(f"{p}/{roi}: ROI <64 pero {len(cols) - n} valores")
            elif n:
                nan_sueltos[f"{p}/{roi}"] = n
    if nan_sueltos: fallos.append(f"NaN sueltos (no por <64): {nan_sueltos}")
    vox = {p: {r: metas[p]["nvox"][r] for r in R.ROI_DEF} for p in ids}

    # 5. reproducibilidad
    repro = None
    if a.repro:
        root2 = f"{OUT}/radiomica_repro"
        df2, _ = extrae(ids, root2, bw, phash, a.nproc, force=True)
        df2.insert(1, "en_brazo_tabular", True)
        repro = bool(df.equals(df2))
        if not repro: fallos.append("la segunda extracción NO es idéntica")

    # 6. escritura
    fpq = f"{OUT}/radiomica_sri24_huca.parquet"
    R.escribe_atomico(fpq, lambda q: df.to_parquet(q, index=False))
    p = dict(params)
    p.update({"cohorte": "HUCA", "ids": ids, "n_filas": len(df), "n_columnas": len(esperadas),
              "params_hash": phash, "params_hash_igual_upenn": True,
              "binwidths_recalibrados": False, "columnas_identicas_upenn": ok_cols,
              "roi_nan": {k: v for k, v in roi_nan.items() if v}, "roi_vox": vox,
              "sha256_insumos": {k: m["sha256_insumos"] for k, m in metas.items()},
              "segundos_pared": round(seg), "reproducible_bit_a_bit": repro,
              "parquet_sha256": R.sha256(fpq), "fallos": fallos})
    R.escribe_atomico(f"{OUT}/radiomica_sri24_huca_params.json",
                      lambda q: json.dump(p, open(q, "w"), indent=1, default=str))
    print(f"[huca_radiomica] {fpq}: {df.shape[0]} filas × {len(esperadas)} features · "
          f"columnas = UPENN: {ok_cols} · ROI NaN: {p['roi_nan'] or 'ninguna'} · "
          f"repro: {repro} · {seg:.0f} s")
    if fallos:
        print("FALLOS:\n  " + "\n  ".join(fallos)); sys.exit(1)
    open(f"{fpq}.DONE", "w").write(p["parquet_sha256"] + "\n")
    print("radiómica HUCA idéntica a UPENN en configuración y columnas")


if __name__ == "__main__":
    main()
