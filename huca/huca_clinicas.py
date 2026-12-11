#!/usr/bin/env python3
"""HUCA fase 2 — tabla clínica/baseline de los 7, IDÉNTICA a UPENN."""
import csv, json, os, sys, time
import numpy as np, pandas as pd

GTR_DATA = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
HUCA = os.environ.get("COHORT_ROOT", f"{GTR_DATA}/huca")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{HUCA}/features"
UP_CLIN = f"{GTR_DATA}/features6/out/clinicas_nnunet_n444.csv"
RAD = f"{OUT}/radiomica_sri24_huca.parquet"
MODELOS = ["baseline"] + [f"radiomica_{m}_{s}" for m in ("en", "xgb", "tabpfn")
                          for s in ("t1ce", "flair", "ambas")]

sys.path.insert(0, f"{REPO}/features6")
import anat_lib as A
A.MASK_SRC["nnunet"] = (f"{HUCA}/seg/%s/mask.nii.gz", "nativo")   # la única diferencia
ET, MASK = 4, "nnunet"


def main():
    fallos = []
    ids = [l.strip() for l in open(f"{HUCA}/cohort_ids.txt") if l.strip()]
    assert len(ids) == 7

    # 1. clinicas (copia literal del bucle de features6/clinicas.py)
    filas = []
    for pid in ids:
        m, im = A.carga(A.ruta_mascara(pid, MASK))
        z = im.header.get_zooms()[:3]
        et = m == ET
        lado, mf = A.lado_del_tumor(et, im)
        filas.append({"ID": pid, "mask_source": MASK, "et_present": bool(et.any()),
                      "vol_ET_ml": round(A.vol_ml(et, z), 3), "vol_WT_ml": round(A.vol_ml(m > 0, z), 3),
                      "tumor_side": lado, "minor_fraction": round(mf, 4) if mf == mf else float("nan")})
    up_cols = list(pd.read_csv(UP_CLIN, nrows=0).columns)
    if list(filas[0]) != up_cols: fallos.append(f"clinicas: columnas {list(filas[0])} ≠ UPENN {up_cols}")
    fcl = f"{OUT}/clinicas_nnunet_huca.csv"
    with open(fcl + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=up_cols); w.writeheader(); w.writerows(filas)
    os.replace(fcl + ".tmp", fcl)

    def tabla(clin_csv, cohort_csv):
        an = pd.read_csv(clin_csv)
        coh = pd.read_csv(cohort_csv)
        df = an.merge(coh[["ID", "gtr_binary", "Age_at_scan_years"]], on="ID", how="inner",
                      validate="one_to_one")
        df = df[df["et_present"].astype(str) == "True"].reset_index(drop=True)
        df["Gender"] = df["ID"].map(coh.set_index("ID")["Gender"])
        return df
    up_tab = tabla(UP_CLIN, f"{GTR_DATA}/hucalike/tables/cohort_final.csv")
    df = tabla(fcl, f"{HUCA}/tables/cohort_final.csv")
    if list(df.columns) != list(up_tab.columns): fallos.append("tabla cruda: columnas ≠ UPENN")
    if len(df) != 7: fallos.append(f"tabla cruda: {len(df)} filas (sin ET: fuera)")
    if df["Gender"].isna().any() or not set(df["Gender"]) <= {"M", "F"}:
        fallos.append("sexo ausente o fuera de {M, F}")
    if df["Age_at_scan_years"].isna().any(): fallos.append("edad ausente")
    df.to_csv(f"{OUT}/tabla_baseline_huca.csv", index=False)

    # 3. contrato con los modelos guardados (sin predecir)
    sys.path.insert(0, f"{REPO}/modelado9")
    import joblib
    rad = pd.read_parquet(RAD)
    dfr = df.merge(rad.drop(columns=["en_brazo_tabular"]), on="ID", how="inner", validate="one_to_one")
    res = {}
    for mname in MODELOS:
        d = f"{GTR_DATA}/validacion_externa/{mname}"
        c = json.load(open(f"{d}/columnas.json"))
        base = df if mname == "baseline" else dfr
        falt = [k for k in c["columnas_entrada"] if k not in base.columns]
        r = {"n_entrada": len(c["columnas_entrada"]), "n_modelo": len(c["columnas_modelo"]),
             "entrada_faltan": falt[:10], "n_faltan": len(falt),
             "lados_fuera_de_train": sorted(set(df["tumor_side"]) - set(["L"] + c["lados_dummy"]))}
        if falt: fallos.append(f"{mname}: faltan {len(falt)} columnas de entrada")
        if r["lados_fuera_de_train"]: fallos.append(f"{mname}: lado no visto {r['lados_fuera_de_train']}")
        try:
            pipe = joblib.load(f"{d}/modelo.joblib")
            X = pipe.transforma(base)   # matriz de entrada, SIN predecir
            r["X_shape"] = list(X.shape)
            r["X_no_finitos"] = int((~np.isfinite(X)).sum())
            if X.shape != (7, len(c["columnas_modelo"])): fallos.append(f"{mname}: X {X.shape}")
            if r["X_no_finitos"]: fallos.append(f"{mname}: {r['X_no_finitos']} valores no finitos")
            if mname == "baseline":
                Xc = pipe._crudo_b3m3(df)
                r["columnas_modelo"] = c["columnas_modelo"]
                pd.DataFrame(Xc, columns=c["columnas_modelo"], index=df["ID"]).to_csv(
                    f"{OUT}/X_crudo_baseline_7.csv")
        except Exception as e:
            fallos.append(f"{mname}: no se pudo construir la matriz ({type(e).__name__}: {e})")
        res[mname] = r

    ver = {"ts": time.strftime("%F %T"), "n": len(df),
           "clinicas_columnas_identicas_upenn": list(filas[0]) == up_cols,
           "tabla_cruda_columnas": list(df.columns),
           "tabla_cruda_columnas_identicas_upenn": list(df.columns) == list(up_tab.columns),
           "modelos": res, "fallos": fallos}
    json.dump(ver, open(f"{OUT}/verificacion_baseline.json", "w"), indent=1, default=str)
    print(df[["ID", "vol_WT_ml", "Age_at_scan_years", "tumor_side", "Gender", "et_present"]].to_string(index=False))
    for k, r in res.items():
        print(f"  {k:24s} entrada {r['n_entrada']:6d} (faltan {r['n_faltan']}) → X {r.get('X_shape')} "
              f"no finitos {r.get('X_no_finitos')}")
    if fallos:
        print("FALLOS:\n  " + "\n  ".join(fallos)); sys.exit(1)
    json.dump({"ts": time.strftime("%F %T"), "n": 7}, open(f"{OUT}/DONE_baseline", "w"))
    print("tabla baseline HUCA: columnas idénticas a UPENN; contrato de los 10 modelos OK")


if __name__ == "__main__":
    main()
