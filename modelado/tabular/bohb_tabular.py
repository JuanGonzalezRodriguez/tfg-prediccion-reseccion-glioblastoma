#!/usr/bin/env python3
"""búsqueda bayesiana de baseline, anatómicas y radiómica sobre fold_0"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import platform

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RAIZ_REPO = HERE.parent
sys.path.insert(0, str(RAIZ_REPO / "00_pipeline" / "lib"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RAIZ_REPO / "modelado7"))
import vuelco_bohb as vb
import escalera as E
import radiomica_G as RG
import vuelco_pipeline as VP

INTERNA = vb.INTERNA
SEMILLA = 42
K_MRMR = [10, 25, 50, 100]
PREFIJOS = {"t1ce": ("T1GD_",), "flair": ("FLAIR_",), "ambas": ("T1GD_", "FLAIR_")}

CLINICAS = "features6/out/clinicas_nnunet_n444.csv"
ANATOMIAS = {"atlas": "nnunet_sri24_atlas", "fastsurfer": "nnunet_fastsurfer",
             # 3.ª anatomía: FastSurfer-LIT, brazo con sus excluidos declarados
             "lit": "nnunet_fastsurfer_lit"}
# Clínicas: SOLO elastic-net
COMBOS = {"baseline": {"tipo": "b3", "modelo": "en", "tabla": CLINICAS, "sexo": True}}
for a, anat in ANATOMIAS.items():
    COMBOS[f"anat_en_{a}"] = {"tipo": "m3", "modelo": "en", "anat": anat, "sexo": True}
    COMBOS[f"anat_{a}"] = {"tipo": "m3", "modelo": "xgb", "anat": anat, "sexo": True}
    COMBOS[f"anat_tabpfn_{a}"] = {"tipo": "m3", "modelo": "tabpfn", "anat": anat, "sexo": True}
for mod in PREFIJOS:
    for m in ("en", "xgb", "tabpfn"):
        COMBOS[f"radiomica_{m}_{mod}"] = {"tipo": "rad", "modelo": m, "mod": mod, "sexo": True,
                                          "tabla_clinica": CLINICAS, "mrmr": m != "en"}


def tabla_cruda(c, root):
    """La tabla de entrada del combo, como la recibiría HUCA: features + edad + sexo."""
    if "anat" in c:
        df = E.carga(f"{root}/features6/out/anat_{c['anat']}.csv",
                     f"{root}/features6/marcus5_{c['anat']}_n444.csv")
    else:
        df = E.carga(f"{root}/{c.get('tabla') or c['tabla_clinica']}", None)
    sexo = pd.read_csv(f"{root}/hucalike/tables/cohort_final.csv").set_index("ID")["Gender"]
    df = df.copy()
    df["Gender"] = df["ID"].map(sexo)
    if df["Gender"].isna().any() or not set(df["Gender"]) <= {"M", "F"}:
        raise SystemExit("sexo ausente o fuera de {M, F} en cohort_final.csv")
    return df


def carga_anat(c, root):
    df = tabla_cruda(c, root)
    mapa = (json.load(open(f"{root}/features6/out/mapa_fuga_{c['anat']}.json"))
            if "anat" in c else {})
    esc, b3, *_ = E.bloques(df, mapa)
    x = np.asarray(b3 if c["tipo"] == "b3" else esc[-1][1], float)
    y = (1 - df["gtr_binary"].astype(int)).to_numpy()
    # nombres explícitos para HUCA, con la MISMA lógica que escalera.bloques
    lados = sorted(df["tumor_side"].dropna().unique().tolist())[1:]   # drop_first
    anat = [k for k in df.columns if k in mapa and mapa[k] in ("LIMPIA", "MEDIA", "ALTA")
            and k != "vol_ET_ml"]
    anat_cols = ([k for k in anat if k.endswith("d_centroide_mm")]
                 + [k for k in anat if k.endswith("d_minima_mm")]
                 + [k for k in anat if k.endswith("frac_invadida")]
                 + [k for k in anat if k.endswith("vol_estructura_ml")]) if c["tipo"] == "m3" else []
    nombres = (["vol_WT_ml", "log1p_vol_WT_ml", "cbrt_vol_WT_ml", "Age_at_scan_years"]
               + [f"side_{k}" for k in lados] + anat_cols)
    entrada = ["vol_WT_ml", "Age_at_scan_years", "tumor_side"] + anat_cols
    probe = VP.PipelineTabular("probe", c["tipo"], c["modelo"], entrada, nombres, None,
                               np.zeros(len(nombres)), lados=lados, anat_cols=anat_cols)
    if not np.array_equal(probe._crudo_b3m3(df), x, equal_nan=True):
        raise SystemExit("la reconstrucción con nombres no coincide con escalera.bloques")
    if c.get("sexo"):   # sexo_M justo tras los dummies de lado
        n_pre = 4 + len(lados)
        x = np.hstack([x[:, :n_pre], (df["Gender"] == "M").to_numpy(float)[:, None],
                       x[:, n_pre:]])
        nombres = nombres[:n_pre] + ["sexo_M"] + nombres[n_pre:]
        entrada = entrada[:3] + ["Gender"] + entrada[3:]
        probe = VP.PipelineTabular("probe", c["tipo"], c["modelo"], entrada, nombres, None,
                                   np.zeros(len(nombres)), lados=lados, anat_cols=anat_cols,
                                   sexo=True)
        if not np.array_equal(probe._crudo_b3m3(df), x, equal_nan=True):
            raise SystemExit("la reconstrucción con sexo no coincide")
    return {"ids": df["ID"].tolist(), "X": x, "y": y, "cols": nombres, "entrada": entrada,
            "lados": lados, "anat_cols": anat_cols}


def carga_radiomica(c, root, smoke):
    if vb.sha256_fichero(RG.PARQUET) != RG.SHA_PARQUET:
        raise SystemExit("parquet radiómico distinto del auditado")
    r = pd.read_parquet(RG.PARQUET)
    pref = PREFIJOS[c["mod"]]
    cols = [x for x in r.columns if x.startswith(pref)]
    if "T1GD_" not in pref:   # las 42 de forma describen la máscara
        cols += [x for x in r.columns if x.startswith("T1GD_") and "_original_shape_" in x]
    if smoke:
        cols = cols[:600]
    B = carga_anat({"tipo": "b3", "modelo": c["modelo"], "tabla": c["tabla_clinica"],
                    "sexo": True}, root)
    if not set(B["ids"]) <= set(r["ID"]):
        raise SystemExit("pacientes del bloque clínico sin radiómica")
    R = r.set_index("ID").loc[B["ids"], cols].to_numpy(np.float64)
    return {"ids": B["ids"], "X": np.hstack([B["X"], R]), "y": B["y"],
            "cols": B["cols"] + cols, "entrada": B["entrada"] + cols, "lados": B["lados"],
            "anat_cols": [], "n_clin": B["X"].shape[1], "rad_cols": cols}


def indices(ids_brazo, lista):
    pos = {c: i for i, c in enumerate(ids_brazo)}
    return np.array([pos[c] for c in lista if c in pos], dtype=int)


def muestrea(trial, c):
    if c["modelo"] == "tabpfn":
        return {}
    if c["modelo"] == "en":
        return {"C": trial.suggest_float("C", 1e-3, 30.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95)}
    p = {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
    }
    if c["tipo"] == "rad":
        p["k"] = trial.suggest_categorical("k", K_MRMR)
    return p


def peso_xgb(y_train):
    """scale_pos_weight = n_neg/n_pos del train que se va a ajustar (positiva = no-GTR)."""
    n1 = int(np.sum(y_train))
    n0 = len(y_train) - n1
    if not n0 or not n1:
        raise SystemExit("clase vacía en un train")
    return n0 / n1


def construye(c, p, n_jobs, y_train):
    """Estimador BALANCEADO con la y de ESTE train."""
    if c["modelo"] == "en":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             LogisticRegression(solver="saga", l1_ratio=p["l1_ratio"], C=p["C"],
                                                max_iter=8000, random_state=E.SEED,
                                                class_weight="balanced"))
    if c["modelo"] == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(max(1, n_jobs))
        return TabPFNClassifier(device="cpu", n_estimators=8, random_state=SEMILLA,
                                ignore_pretraining_limits=True, balance_probabilities=True)
    from xgboost import XGBClassifier
    hp = {k: v for k, v in p.items() if k != "k"}
    return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEMILLA,
                         n_jobs=n_jobs, scale_pos_weight=peso_xgb(y_train), **hp)


class Preparador:
    """Ajuste de todo lo no paramétrico; se cachea por partición, no por trial."""

    def __init__(self, c, D):
        self.c, self.D, self.cache = c, D, {}

    def _ajusta(self, clave, ia):
        if clave in self.cache:
            return self.cache[clave]
        X, y = self.D["X"][ia], self.D["y"][ia]
        if self.c["tipo"] == "rad":
            nc = self.D["n_clin"]
            med = np.nanmedian(X[:, :nc], axis=0)
            prep = RG.prep_fit(X[:, nc:])
            usa_mrmr = self.c["modelo"] == "xgb" or self.c.get("mrmr", False)
            rank = RG.mrmr_rank(RG.prep_apply(prep, X[:, nc:]), y) if usa_mrmr else None
            info = {"med": np.where(np.isnan(med), 0.0, med), "prep": prep, "rank": rank}
        else:
            med = np.nanmedian(X, axis=0)
            info = {"med": np.where(np.isnan(med), 0.0, med)}
        self.cache[clave] = info
        return info

    def transforma(self, info, p, X):
        if self.c["tipo"] != "rad":
            return np.where(np.isnan(X), info["med"], X)
        nc = self.D["n_clin"]
        C = np.where(np.isnan(X[:, :nc]), info["med"], X[:, :nc])
        Z = RG.prep_apply(info["prep"], X[:, nc:])
        Z = Z[:, info["rank"][: p["k"]]] if info["rank"] is not None else Z
        return np.hstack([C, Z])

    def matrices(self, clave, ia, ib, p):
        info = self._ajusta(clave, ia)
        return (self.transforma(info, p, self.D["X"][ia]),
                self.transforma(info, p, self.D["X"][ib]), info)


def objetivo(c, D, part, prep, n_jobs):
    y = D["y"]
    def corre(trial):
        p = muestrea(trial, c)
        aucs = []
        for s, sf in enumerate(part["subfolds"]):
            ia, ib = indices(D["ids"], sf["train"]), indices(D["ids"], sf["val"])
            Xa, Xb, _ = prep.matrices(s, ia, ib, p)
            m = construye(c, p, n_jobs, y[ia]).fit(Xa, y[ia])
            aucs.append(float(roc_auc_score(y[ib], m.predict_proba(Xb)[:, 1])))
            trial.report(statistics.fmean(aucs), s)
        trial.set_user_attr("auroc_subfolds", aucs)
        return statistics.fmean(aucs)
    return corre


def versiones():
    import sklearn
    v = {"python": platform.python_version(), "numpy": np.__version__,
         "pandas": pd.__version__, "sklearn": sklearn.__version__,
         "joblib": joblib.__version__, "optuna": optuna.__version__}
    for mod in ("xgboost", "tabpfn"):
        try:
            v[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return v


def empaqueta(c, nombre, D, info, p, estimador):
    """PipelineTabular con TODO lo ajustado en train+val."""
    if c["tipo"] == "rad":
        idx = np.asarray(info["prep"]["idx"])
        med = np.asarray(info["prep"]["med"], float)
        if info["rank"] is not None:
            sel = np.asarray(info["rank"][: p["k"]])
            idx, med = idx[sel], med[sel]
        nc = D["n_clin"]
        return VP.PipelineTabular(nombre, c["tipo"], c["modelo"], D["entrada"],
                                  D["cols"][:nc] + [D["rad_cols"][i] for i in idx], estimador,
                                  np.concatenate([info["med"], med]), lados=D["lados"],
                                  seleccion=idx.tolist(), sexo=True, rad_cols=D["rad_cols"])
    return VP.PipelineTabular(nombre, c["tipo"], c["modelo"], D["entrada"], D["cols"],
                              estimador, info["med"], lados=D["lados"],
                              anat_cols=D["anat_cols"], sexo=bool(c.get("sexo")))


def cierre(mejor, nombre, c, D, part, prep, ctx):
    """mejor = {"params", "number", "value"}: del estudio o, en TabPFN, sin búsqueda."""
    p = dict(mejor["params"])
    y = D["y"]
    ia, ib = indices(D["ids"], part["train_val"]), indices(D["ids"], part["test"])
    ids_test = [D["ids"][i] for i in ib]
    Xa, Xb, info = prep.matrices("tv", ia, ib, p)
    modelo = construye(c, p, ctx["n_jobs"], y[ia]).fit(Xa, y[ia])
    pipe = empaqueta(c, nombre, D, info, p, modelo)
    if not np.allclose(pipe.transforma(ctx["crudo_test"](ids_test)), Xb, equal_nan=True):
        raise SystemExit("el pipeline empaquetado no reproduce la matriz de test")

    salida = ctx["dir"] / "test"
    if (salida / ".EVALUADO").exists():
        if not (salida / "predictions.csv").exists():
            raise SystemExit(f"{salida} tiene .EVALUADO sin predictions.csv")
        print("[bohb] test ya evaluado: se reutiliza, no se repite", flush=True)
        q = pd.read_csv(salida / "predictions.csv")
        auc = float(roc_auc_score(q["label"], q["prob"]))
    else:
        salida.mkdir(parents=True, exist_ok=True)
        probs = modelo.predict_proba(Xb)[:, 1]
        auc = float(roc_auc_score(y[ib], probs))
        vb.escribe_predicciones(salida / "predictions.csv", ids_test, probs, y[ib])
        (salida / ".EVALUADO").write_text("evaluación única del test apartado\n")

    nombre_oof = f"oof_{nombre}_sri24.csv"
    oof = ctx["oof_dir"] / nombre_oof
    ids_fichero = ctx["dir"] / "ids_brazo.txt"
    ids_fichero.write_text("\n".join(D["ids"]) + "\n")
    vb.make_oof(salida / "predictions.csv", nombre, f"bohb:{nombre}@sri24", "no_gtr",
                ctx["gtr_data"] / "cv_splits_5fold_444.json", oof, cohorte_ids=ids_fichero)

    destino = ctx["validacion"]
    destino.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, destino / "modelo.joblib")
    (destino / "vuelco_pipeline.py").write_bytes((HERE / "vuelco_pipeline.py").read_bytes())
    (destino / "columnas.json").write_text(json.dumps(
        {"columnas_entrada": pipe.columnas_entrada, "columnas_modelo": pipe.columnas_modelo,
         "lados_dummy": pipe.lados, "sexo": "sexo_M = 1 si Gender == 'M'" if pipe.sexo else None},
        indent=1, ensure_ascii=False) + "\n")
    (destino / nombre_oof).write_bytes(oof.read_bytes())
    commit = subprocess.run(["git", "-C", str(RAIZ_REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False).stdout.strip()
    balanceo = {"en": "class_weight=balanced (n/(2·n_c) del train)",
                "xgb": f"scale_pos_weight=n_neg/n_pos del train = {peso_xgb(y[ia]):.6f}",
                "tabpfn": "balance_probabilities=True (frecuencias del contexto = train)"}
    vb.guardar_modelo_huca(destino, ["modelo.joblib", "vuelco_pipeline.py", "columnas.json",
                                     nombre_oof], {
        "combo": nombre, **{k: v for k, v in c.items()}, "hiperparametros": p,
        "busqueda": (f"TabPFN por defecto; k de mRMR por rejilla {K_MRMR} con CV "
                     f"interna de 3" if c.get("mrmr") else
                     "ninguna: TabPFN por defecto") if c["modelo"] == "tabpfn"
                    else f"TPE multivariante {vb.N_TRIALS} trials, sin poda", "balanceo": balanceo[c["modelo"]],
        "rejilla_k_cv_interna": mejor.get("rejilla_k"),
        "trial": mejor["number"], "score_cv_interna": mejor["value"],
        "n_train": int(len(ia)), "n_test": int(len(ib)),
        "n_columnas_entrada": len(pipe.columnas_entrada),
        "n_columnas_modelo": len(pipe.columnas_modelo),
        "auroc_test_apartado": None if ctx["smoke"] else auc,
        "commit": commit, "particion_sha256": vb.sha256_fichero(INTERNA), "smoke": ctx["smoke"],
        "versiones": versiones(), "salida": "P(no-GTR) = pipe.predict_proba(df_crudo)",
        "carga": "sys.path.insert(0, <este dir>); joblib.load('modelo.joblib')",
    })
    if ctx["smoke"]:
        (destino / ".SMOKE").write_text("smoke: NO APTO para HUCA ni para el análisis\n")
    resultado = "oculta en smoke" if ctx["smoke"] else f"{auc:.4f}"
    print(f"[bohb] {nombre}: test apartado AUROC={resultado} (n={len(ib)}); modelo en {destino}",
          flush=True)


def cv_tabpfn(c, D, part, prep, n_jobs, p):
    y, aucs = D["y"], []
    for s, sf in enumerate(part["subfolds"]):
        ia, ib = indices(D["ids"], sf["train"]), indices(D["ids"], sf["val"])
        Xa, Xb, _ = prep.matrices(s, ia, ib, p)
        m = construye(c, p, n_jobs, y[ia]).fit(Xa, y[ia])
        aucs.append(float(roc_auc_score(y[ib], m.predict_proba(Xb)[:, 1])))
        print(f"[bohb] TabPFN {p or ''} subfold {s}: Val/AUROC {aucs[-1]:.4f}", flush=True)
    return aucs


def sin_busqueda(c, D, part, prep, n_jobs):
    """TabPFN: sin espacio de hiperparámetros propio."""
    if not c.get("mrmr"):
        aucs = cv_tabpfn(c, D, part, prep, n_jobs, {})
        return {"params": {}, "number": None, "value": statistics.fmean(aucs)}
    rejilla = {}
    for k in K_MRMR:
        rejilla[k] = statistics.fmean(cv_tabpfn(c, D, part, prep, n_jobs, {"k": k}))
        print(f"[bohb] TabPFN mRMR k={k}: CV interna {rejilla[k]:.4f}", flush=True)
    k = max(K_MRMR, key=lambda q: (rejilla[q], -q))
    return {"params": {"k": k}, "number": None, "value": rejilla[k],
            "rejilla_k": {str(q): v for q, v in rejilla.items()}}


def crudo_de(c, D, gtr_data):
    """Filas CRUDAS (las que recibiría HUCA) por ID, para comprobar el empaquetado."""
    if c["tipo"] == "rad":
        cl = tabla_cruda({"tabla": c["tabla_clinica"]}, gtr_data).set_index("ID")
        r = pd.read_parquet(RG.PARQUET, columns=["ID"] + D["rad_cols"]).set_index("ID")
        df = cl.join(r, how="inner")
        return lambda ids: df.loc[ids].reset_index()
    df = tabla_cruda(c, gtr_data).set_index("ID")
    return lambda ids: df.loc[ids].reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combo", choices=COMBOS)
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    if a.listar:
        print("\n".join(COMBOS))
        return
    if not a.combo:
        ap.error("--combo o --listar")

    gtr_data = Path(os.environ["GTR_DATA"]).resolve()
    arbol = "vuelco_smoke" if a.smoke else "vuelco"
    salida = gtr_data / arbol / "tabular" / a.combo
    salida.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        (salida / ".SMOKE").write_text("smoke: fuera del árbol canónico\n")
    elif (salida / ".SMOKE").exists():
        raise SystemExit(f"{salida} lleva .SMOKE")

    part = vb.cargar_particion(INTERNA, gtr_data / "cv_splits_5fold_444.json")
    c = COMBOS[a.combo]
    D = carga_radiomica(c, gtr_data, a.smoke) if c["tipo"] == "rad" else carga_anat(c, gtr_data)
    vb.exige_cohorte(D["ids"], a.combo)
    comun = set(part["train_val"]) | set(part["test"])
    fila = np.array([i for i, x in enumerate(D["ids"]) if x in comun], dtype=int)
    D = {**D, "ids": [D["ids"][i] for i in fila], "X": D["X"][fila], "y": D["y"][fila]}
    ctx = {"dir": salida, "gtr_data": gtr_data, "smoke": a.smoke, "n_jobs": a.n_jobs,
           "crudo_test": crudo_de(c, D, gtr_data),
           "oof_dir": gtr_data / arbol / "oof",
           "validacion": gtr_data / (arbol if a.smoke else "") / "validacion_externa" / a.combo}
    n_test = int(len(indices(D["ids"], part["test"])))
    print(f"[bohb] {a.combo}: n={len(D['ids'])}, columnas={D['X'].shape[1]}, test={n_test}",
          flush=True)
    if vb.producto_completo(ctx["validacion"], ["modelo.joblib", "vuelco_pipeline.py",
                                                "columnas.json"], f"oof_{a.combo}_sri24.csv",
                            n_test):
        print(f"[bohb] {a.combo}: producto completo; nada que hacer", flush=True)
        return
    prep = Preparador(c, D)
    if c["modelo"] == "tabpfn":
        mejor = sin_busqueda(c, D, part, prep, a.n_jobs)
    else:
        estudio = vb.crear_estudio(a.combo, salida / "estudio.db", 1, vb.K_INTERNO,
                                   smoke=a.smoke, poda=False,
                                   firma_estudio=vb.firma("cohorte_comun_20261118_tpe_sin_poda"))
        vb.corre_estudio(estudio, 2 if a.smoke else vb.N_TRIALS,
                         objetivo(c, D, part, prep, a.n_jobs))
        estados = [t.state for t in estudio.get_trials(deepcopy=False)]
        n_comp = estados.count(optuna.trial.TrialState.COMPLETE)
        if optuna.trial.TrialState.PRUNED in estados or n_comp != (2 if a.smoke else vb.N_TRIALS):
            raise SystemExit(f"{a.combo}: sin poda tenían que ser todos COMPLETE "
                             f"({n_comp} COMPLETE, {estados.count(optuna.trial.TrialState.PRUNED)} PRUNED)")
        print(f"[bohb] {a.combo}: {n_comp} trials COMPLETE, 0 PRUNED (sin poda)", flush=True)
        b = estudio.best_trial
        mejor = {"params": b.params, "number": b.number, "value": b.value}
    cierre(mejor, a.combo, c, D, part, prep, ctx)


if __name__ == "__main__":
    main()
