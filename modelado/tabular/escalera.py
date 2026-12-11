"""BLOQUE 7 — la escalera de baselines anidados y las 4 puertas antifuga."""
import argparse, csv, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, r2_score

ROOT = S.ROOT
SEED = 42
GRID_C = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
GRID_L1 = [0.1, 0.5, 0.9]

def modelo(C, l1):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(solver="saga", l1_ratio=l1, C=C,
                                            max_iter=8000, random_state=SEED))

def selecciona(Xtr, ytr):
    """CV INTERNA sobre train+val. Nunca ve el test."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    mejor, best = None, -1
    for C in GRID_C:
        for l1 in GRID_L1:
            aucs = []
            for itr, ite in skf.split(Xtr, ytr):
                if len(set(ytr[ite])) < 2: continue
                m = modelo(C, l1).fit(Xtr[itr], ytr[itr])
                aucs.append(roc_auc_score(ytr[ite], m.predict_proba(Xtr[ite])[:, 1]))
            if aucs and np.mean(aucs) > best:
                best, mejor = np.mean(aucs), (C, l1)
    return mejor

def cv_escalera(X, y, folds, idx_of, ids, residualize_on=None):
    """Devuelve (y_true, y_prob, orden, hiperparámetros por fold) — OOF sobre los 5 folds."""
    yt, yp, order, hp = [], [], [], []
    for k in range(5):
        f = folds[f"fold_{k}"]
        tr = [idx_of[i] for i in f["train"] + f["val"] if i in idx_of]
        te = [idx_of[i] for i in f["test"] if i in idx_of]
        Xtr, Xte = X[tr].copy(), X[te].copy()
        med = np.nanmedian(Xtr, axis=0)   # imputación SOLO de train
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
        if residualize_on is not None:   # ortogonalización fold-interna
            V = residualize_on
            Vtr = np.hstack([np.ones((len(tr), 1)), V[tr]])
            Vte = np.hstack([np.ones((len(te), 1)), V[te]])
            B = np.linalg.pinv(Vtr) @ Xtr   # coeficientes SOLO de train
            Xtr, Xte = Xtr - Vtr @ B, Xte - Vte @ B
        C, l1 = selecciona(Xtr, y[tr])
        m = modelo(C, l1).fit(Xtr, y[tr])
        yp.extend(m.predict_proba(Xte)[:, 1]); yt.extend(y[te]); order.extend(te)
        hp.append({"fold": k, "C": C, "l1_ratio": l1})
    return np.array(yt), np.array(yp), np.array(order), hp

def carga(features_csv, marcus_csv):
    an = pd.read_csv(features_csv)
    coh = pd.read_csv(f"{ROOT}/hucalike/tables/cohort_final.csv")[
        ["ID", "gtr_binary", "Age_at_scan_years"]]
    df = an.merge(coh, on="ID", how="inner", validate="one_to_one")
    if marcus_csv and os.path.exists(marcus_csv):
        mk = pd.read_csv(marcus_csv)[
            ["ID", "grade", "feature_size", "feature_edema", "feature_periventricular",
             "feature_cc_bilateral", "feature_eloquent"]]
        df = df.merge(mk, on="ID", how="left", validate="one_to_one")
    n0 = len(df)
    df = df[df["et_present"].astype(str) == "True"].reset_index(drop=True)
    print(f"  cohorte del brazo: {len(df)} con ET (de {n0}; "
          f"{n0-len(df)} sin ET en esta máscara -> fuera, política NaN de las Fases 1-3)")
    return df

def bloques(df, mapa_fuga):
    """Devuelve los bloques de columnas de cada peldaño."""
    v = df["vol_WT_ml"].to_numpy(float)
    V = np.stack([v, np.log(v + 1.0), np.cbrt(v)], 1)   # lin+log+cbrt
    A = df["Age_at_scan_years"].to_numpy(float)[:, None]
    lado = pd.get_dummies(df["tumor_side"], prefix="side", drop_first=True).to_numpy(float)
    anat = [c for c in df.columns if c in mapa_fuga and mapa_fuga[c] in
            ("LIMPIA", "MEDIA", "ALTA") and c != "vol_ET_ml"]
    limpias = [c for c in anat if c.endswith("d_centroide_mm")]
    medias  = [c for c in anat if c.endswith("d_minima_mm")]
    altas   = [c for c in anat if c.endswith("frac_invadida")]
    vols    = [c for c in anat if c.endswith("vol_estructura_ml")]
    def M(cols): return df[cols].to_numpy(float) if cols else np.zeros((len(df), 0))
    marcus = ["feature_size", "feature_edema", "feature_periventricular",
              "feature_cc_bilateral", "feature_eloquent"]
    B3 = np.hstack([V, A, lado])
    esc = [("B1  volumen (lin+log+cbrt)", V),
           ("B2  + edad",                 np.hstack([V, A])),
           ("B3  + lado  [REFERENCIA]",   B3)]
    if "grade" in df.columns:
        esc += [("M1  B3 + grade de Marcus", np.hstack([B3, df[["grade"]].to_numpy(float)])),
                ("M1b B3 + las 5 binarias",  np.hstack([B3, M(marcus)]))]
    esc += [("M2  B3 + LIMPIAS (d_centroide)", np.hstack([B3, M(limpias)])),
            ("M2b + MEDIA (d_minima)",         np.hstack([B3, M(limpias), M(medias)])),
            ("M3  + TODAS las anatomicas",     np.hstack([B3, M(limpias + medias + altas + vols)]))]
    info = {"n_limpias": len(limpias), "n_medias": len(medias), "n_altas": len(altas),
            "n_vols": len(vols), "n_anat": len(limpias + medias + altas + vols)}
    return esc, B3, M(limpias + medias + altas + vols), V, info

# las 4 puertas antifuga
def puertas(y, folds, idx_of, ids, B3, BLOQUE, V, p_B3, p_M3, esc_res):
    g = {}
    g["1_estratificada"] = {k: esc_res[k] for k in esc_res if k.startswith(("M2", "M3"))}
    # 2 — ortogonalización fold-interna del bloque contra B3
    yo, p_orto, oo, _ = cv_escalera(BLOQUE, y, folds, idx_of, ids, residualize_on=B3)
    ys, p_solo, os_, _ = cv_escalera(BLOQUE, y, folds, idx_of, ids)
    lo_o, hi_o = S.boot_ci_auc(y[oo], p_orto)
    g["2_ortogonalizacion"] = {
        "auroc_bloque_solo": round(S.auc(y[os_], p_solo), 4),
        "auroc_bloque_ortogonal_a_B3": round(S.auc(y[oo], p_orto), 4),
        "ic_ortogonal": [round(lo_o, 4), round(hi_o, 4)],
        "sobrevive": bool(lo_o > 0.5)}
    # 3 — ¿predice el bloque el volumen? (Ridge de log(vol), fold-interna)
    r2 = []
    logv = np.log(V[:, 0] + 1.0)
    for k in range(5):
        f = folds[f"fold_{k}"]
        tr = [idx_of[i] for i in f["train"] + f["val"] if i in idx_of]
        te = [idx_of[i] for i in f["test"] if i in idx_of]
        Xtr, Xte = BLOQUE[tr].copy(), BLOQUE[te].copy()
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
        m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, logv[tr])
        r2.append(r2_score(logv[te], m.predict(Xte)))
    g["3_predice_volumen"] = {"R2_log_volumen": round(float(np.mean(r2)), 4),
                              "es_proxy_de_volumen": bool(np.mean(r2) > 0.60)}
    # 4 — control negativo: bloque barajado ENTRE pacientes
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y))
    Xshuf = np.hstack([B3, BLOQUE[perm]])
    _, p_shuf, _, _ = cv_escalera(Xshuf, y, folds, idx_of, ids)
    d_real = S.auc(y, p_M3) - S.auc(y, p_B3)
    d_shuf = S.auc(y, p_shuf) - S.auc(y, p_B3)
    g["4_barajado"] = {"delta_M3_real": round(d_real, 4), "delta_M3_barajado": round(d_shuf, 4),
                       "colapsa": bool(d_shuf <= 0.02),
                       "aplica": bool(d_real > 0.02)}
    return g

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-csv", required=True)
    ap.add_argument("--marcus-csv", default="")
    ap.add_argument("--mapa-fuga", required=True)
    ap.add_argument("--arm", required=True, help="etiqueta del brazo, p.ej. automatica_atlas")
    ap.add_argument("--rol", default="continuidad", choices=["primario", "continuidad", "robustez"])
    ap.add_argument("--out-dir", default=f"{ROOT}/modelado7/out")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"ESCALERA — brazo {a.arm}  [{a.rol.upper()}]")
    if a.rol != "primario":
        print("  NO es el resultado primario del TFG: el primario es el "
              "brazo (nnunet, fastsurfer).")
    df = carga(a.features_csv, a.marcus_csv)
    mapa = json.load(open(a.mapa_fuga))
    y = (1 - df["gtr_binary"].astype(int)).to_numpy()   # NO-GTR, como Fases 2-3
    ids = df["ID"].tolist(); idx_of = {p: i for i, p in enumerate(ids)}
    folds = json.load(open(f"{ROOT}/cv_splits_5fold_444.json"))["folds"]
    esc, B3, BLOQUE, V, info = bloques(df, mapa)
    print(f"  eventos (no-GTR): {int(y.sum())}/{len(y)} ({100*y.mean():.1f} %) | "
          f"anatómicas: {info['n_anat']} (limpias {info['n_limpias']}, medias "
          f"{info['n_medias']}, altas {info['n_altas']}, vols {info['n_vols']})")

    filas, oof, res, prev = [], {"ID": ids, "y_no_gtr": y.tolist()}, {}, None
    pred_de = {}
    for etiqueta, X in esc:
        yt, yp, order, hp = cv_escalera(X, y, folds, idx_of, ids)
        yy = y[order]
        lo, hi = S.boot_ci_auc(yy, yp)
        f = {"brazo": a.arm, "rol": a.rol, "peldano": etiqueta, "n_cols": X.shape[1],
             "n": len(yy), "auroc": round(S.auc(yy, yp), 4),
             "ic_lo": round(lo, 4), "ic_hi": round(hi, 4)}
        if prev is not None:
            c = S.compara_anidados(yy, yp, prev, etiqueta)
            f.update({k: c[k] for k in ["delta", "ic_delta_lo", "ic_delta_hi",
                                        "delong_p", "perm_p", "aporta", "mde_80"]})
        filas.append(f); res[etiqueta] = f
        p = np.full(len(ids), np.nan); p[order] = yp
        oof[f"p_{etiqueta.split()[0]}"] = p.tolist()
        pred_de[etiqueta] = (yy, yp)
        prev = yp
        print(f"  {etiqueta:<34} AUROC {f['auroc']:.4f} [{lo:.3f}, {hi:.3f}]"
              + (f"  Δ {f['delta']:+.4f} [{f['ic_delta_lo']:+.4f}, {f['ic_delta_hi']:+.4f}]"
                 f"  DeLong p={f['delong_p']:.3f}  {'APORTA' if f['aporta'] else '—'}"
                 if "delta" in f else "")+f"   ({time.time()-t0:.0f}s)", flush=True)

    bases = [k for k in res if k.startswith("B")]
    mejor_base = max(bases, key=lambda k: res[k]["auroc"])
    yb, pb = pred_de[mejor_base]
    print(f"\n  mejor baseline = '{mejor_base}' (AUROC {res[mejor_base]['auroc']:.4f}); "
          f"peldaños M contra ÉL (listón estricto):")
    for k in [x for x in res if x.startswith("M")]:
        yk, pk = pred_de[k]
        c = S.compara_anidados(yk, pk, pb, k, n_perm=1000)
        for f in filas:
            if f["peldano"] == k:
                f["delta_vs_mejor_base"] = c["delta"]
                f["ic_mb_lo"], f["ic_mb_hi"] = c["ic_delta_lo"], c["ic_delta_hi"]
                f["delong_p_mejor_base"] = c["delong_p"]
                f["aporta_vs_mejor_base"] = c["aporta"]
        print(f"    {k:<34} Δ {c['delta']:+.4f} [{c['ic_delta_lo']:+.4f}, "
              f"{c['ic_delta_hi']:+.4f}]  DeLong p={c['delong_p']:.3f}  "
              f"{'APORTA' if c['aporta'] else '—'}")

    print("\n  4 puertas antifuga sobre M3...", flush=True)
    p_B3 = np.array(oof["p_B3"])[[idx_of[i] for i in ids]]
    p_M3 = np.array(oof["p_M3"])[[idx_of[i] for i in ids]]
    g = puertas(y, folds, idx_of, ids, B3, BLOQUE, V, p_B3, p_M3, res)
    veredicto = {"a_ic_excluye_0": bool(res["M3  + TODAS las anatomicas"].get("aporta", False)),
                 "b_sobrevive_ortogonalizacion": g["2_ortogonalizacion"]["sobrevive"],
                 "c_no_es_proxy_de_volumen": not g["3_predice_volumen"]["es_proxy_de_volumen"],
                 "d_colapsa_al_barajar": g["4_barajado"]["colapsa"]}
    g["veredicto_M3"] = veredicto
    g["senal_anatomica_genuina"] = bool(all(veredicto.values()))

    base = f"{a.out_dir}/escalera_{a.arm}"
    pd.DataFrame(filas).to_csv(base + ".csv", index=False)
    pd.DataFrame(oof).to_csv(base + "_oof.csv", index=False)
    json.dump({"arm": a.arm, "rol": a.rol, "n": len(y), "eventos": int(y.sum()),
               "info_bloques": info, "puertas": g, "mejor_baseline": mejor_base,
               "mde_80_declarado": S.mde(-0.053, 0.079)[0]},
              open(base + "_puertas.json", "w"), indent=1, default=str)
    print(f"\n  puerta 2 ortogonalización: bloque solo {g['2_ortogonalizacion']['auroc_bloque_solo']:.4f}"
          f" -> ⊥B3 {g['2_ortogonalizacion']['auroc_bloque_ortogonal_a_B3']:.4f}")
    print(f"  puerta 3 R² log(volumen) desde el bloque: {g['3_predice_volumen']['R2_log_volumen']:.4f}")
    print(f"  puerta 4 Δ real {g['4_barajado']['delta_M3_real']:+.4f} vs "
          f"barajado {g['4_barajado']['delta_M3_barajado']:+.4f}")
    print(f"  VEREDICTO M3: {veredicto} -> señal anatómica genuina = {g['senal_anatomica_genuina']}")
    print(f"\n-> {base}.csv | {base}_oof.csv | {base}_puertas.json   ({time.time()-t0:.0f}s)")
