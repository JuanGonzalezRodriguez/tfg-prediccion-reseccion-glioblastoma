"""HUCA — features anatómicas ATLAS de los 7, idénticas a UPENN."""
import csv, json, os, sys, time
import numpy as np, pandas as pd

GTR_DATA = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
HUCA = os.environ.get("COHORT_ROOT", f"{GTR_DATA}/huca")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{HUCA}/features"
TAG = "nnunet_sri24_atlas"
UP_ANAT = f"{GTR_DATA}/features6/out/anat_{TAG}.csv"
UP_MARCUS = f"{GTR_DATA}/features6/marcus5_{TAG}_n444.csv"
UP_MAPA = f"{GTR_DATA}/features6/out/mapa_fuga_{TAG}.json"
MODELOS = ["anat_en_atlas", "anat_atlas", "anat_tabpfn_atlas"]
FUSION_JSON = f"{GTR_DATA}/vuelco/fusion/tabular_crudas_atlas_vuelco.json"

sys.path.insert(0, f"{REPO}/features6")
import anat_lib as A
import features_anat as FA
import marcus5 as M5

A.MASK_SRC["nnunet_sri24"] = (f"{HUCA}/seg_sri24/%s/mask.nii.gz", "sri24")


def escribe(path, filas, campos):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos); w.writeheader(); w.writerows(filas)
    os.replace(tmp, path)


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = [l.strip() for l in open(f"{HUCA}/cohort_ids.txt") if l.strip()]
    assert len(ids) == 7
    for p in ids:
        assert os.path.exists(A.ruta_mascara(p, "nnunet_sri24")), f"{p}: sin máscara nnunet_sri24"
    assert A.compatibles("nnunet_sri24", "atlas")
    fallos = []

    # 1. features_anat (104 + covariables), --extended, mismo `una`
    t0 = time.time(); filas, largo = [], []
    for p in ids:
        f, l = FA.una(p, "nnunet_sri24", "atlas", True)
        filas.append(f); largo += l
    up_cols = list(pd.read_csv(UP_ANAT, nrows=0).columns)
    hu_cols = sorted({k for f in filas for k in f})
    if set(hu_cols) != set(up_cols):
        fallos.append(f"anat: columnas distintas de UPENN: faltan {sorted(set(up_cols) - set(hu_cols))[:10]} "
                      f"sobran {sorted(set(hu_cols) - set(up_cols))[:10]}")
    escribe(f"{OUT}/anat_{TAG}.csv", filas, up_cols)   # ORDEN de UPENN
    if largo:
        escribe(f"{OUT}/anat_{TAG}_extended.csv", largo, list(largo[0].keys()))
    mapa = FA.mapa_fuga(up_cols)
    json.dump(mapa, open(f"{OUT}/mapa_fuga_{TAG}.json", "w"), indent=1)
    if mapa != json.load(open(UP_MAPA)):
        fallos.append("mapa_fuga distinto del de UPENN")
    print(f"features_anat: {len(filas)} filas × {len(up_cols)} columnas ({time.time() - t0:.0f}s)")

    # 2. Marcus (mismo `una`)
    mk = [M5.una(p, "nnunet_sri24", "atlas") for p in ids]
    up_mk = list(pd.read_csv(UP_MARCUS, nrows=0).columns)
    hu_mk = sorted({k for f in mk for k in f})
    if set(hu_mk) != set(up_mk):
        fallos.append(f"marcus: columnas distintas: faltan {sorted(set(up_mk) - set(hu_mk))} "
                      f"sobran {sorted(set(hu_mk) - set(up_mk))}")
    escribe(f"{OUT}/marcus5_{TAG}_n7.csv", mk, up_mk)

    # 3. relectura: nombre y orden EXACTOS
    rd = list(pd.read_csv(f"{OUT}/anat_{TAG}.csv", nrows=0).columns)
    rm = list(pd.read_csv(f"{OUT}/marcus5_{TAG}_n7.csv", nrows=0).columns)
    ok_anat, ok_mk = rd == up_cols, rm == up_mk
    if not ok_anat: fallos.append("anat: el CSV releído no tiene el orden de UPENN")
    if not ok_mk: fallos.append("marcus: el CSV releído no tiene el orden de UPENN")

    # 4. tabla cruda como la recibe el modelo (= bohb_tabular.tabla_cruda)
    an = pd.read_csv(f"{OUT}/anat_{TAG}.csv")
    coh = pd.read_csv(f"{HUCA}/tables/cohort_final.csv")
    df = an.merge(coh[["ID", "gtr_binary", "Age_at_scan_years"]], on="ID", how="inner", validate="one_to_one")
    df = df.merge(pd.read_csv(f"{OUT}/marcus5_{TAG}_n7.csv")[
        ["ID", "grade", "feature_size", "feature_edema", "feature_periventricular",
         "feature_cc_bilateral", "feature_eloquent"]], on="ID", how="left", validate="one_to_one")
    sin_et = df.loc[df["et_present"].astype(str) != "True", "ID"].tolist()
    if sin_et: fallos.append(f"sin ET en la máscara SRI24 (UPENN los excluye del brazo): {sin_et}")
    df["Gender"] = df["ID"].map(coh.set_index("ID")["Gender"])

    sys.path.insert(0, f"{REPO}/modelado9")
    import joblib
    res = {}
    fus = json.load(open(FUSION_JSON))
    for m in MODELOS:
        d = f"{GTR_DATA}/validacion_externa/{m}"
        c = json.load(open(f"{d}/columnas.json"))
        falt = [k for k in c["columnas_entrada"] if k not in df.columns]
        r = {"n_entrada": len(c["columnas_entrada"]), "n_modelo": len(c["columnas_modelo"]),
             "entrada_faltan": falt,
             "modelo_cols_igual_fusion_atlas": c["columnas_modelo"] == fus["columnas"]}
        if falt: fallos.append(f"{m}: faltan columnas de entrada {falt[:5]}")
        if not r["modelo_cols_igual_fusion_atlas"]: fallos.append(f"{m}: columnas_modelo ≠ fusión atlas")
        lados_hu = sorted(df["tumor_side"].dropna().unique())
        r["lados_huca"] = lados_hu
        r["lados_fuera_de_train"] = [x for x in lados_hu if x not in ["L"] + c["lados_dummy"]]
        if r["lados_fuera_de_train"]: fallos.append(f"{m}: lado no visto en train {r['lados_fuera_de_train']}")
        try:
            pipe = joblib.load(f"{d}/modelo.joblib")
            X = pipe._crudo_b3m3(df)   # matriz cruda, SIN predecir (fase 3)
            r["X_shape"] = list(X.shape)
            r["X_nan_por_fila"] = np.isnan(X).sum(1).tolist()
            if X.shape != (7, len(c["columnas_modelo"])): fallos.append(f"{m}: X {X.shape}")
            if m == MODELOS[0]:
                pd.DataFrame(X, columns=c["columnas_modelo"], index=df["ID"]).to_csv(
                    f"{OUT}/X_crudo_atlas_111.csv")
        except Exception as e:
            fallos.append(f"{m}: no se pudo construir la matriz cruda ({type(e).__name__}: {e})")
        res[m] = r
    ver = {"ts": time.strftime("%F %T"), "n": len(ids), "tabla_anat": f"{OUT}/anat_{TAG}.csv",
           "n_columnas_anat": len(up_cols), "orden_anat_identico_upenn": ok_anat,
           "n_columnas_marcus": len(up_mk), "orden_marcus_identico_upenn": ok_mk,
           "mapa_fuga_identico_upenn": mapa == json.load(open(UP_MAPA)),
           "n_anat_m3": sum(1 for k in up_cols if mapa.get(k) in ("LIMPIA", "MEDIA", "ALTA") and k != "vol_ET_ml"),
           "modelos": res, "fallos": fallos}
    json.dump(ver, open(f"{OUT}/verificacion_columnas.json", "w"), indent=1, default=str)
    print(json.dumps(ver, indent=1, default=str)[:3000])
    if fallos:
        print("FALLOS:\n  " + "\n  ".join(fallos)); sys.exit(1)
    json.dump({"ts": time.strftime("%F %T"), "n": 7}, open(f"{OUT}/DONE", "w"))
    print("features atlas HUCA: columnas idénticas a UPENN en nombre y orden")


if __name__ == "__main__":
    main()
