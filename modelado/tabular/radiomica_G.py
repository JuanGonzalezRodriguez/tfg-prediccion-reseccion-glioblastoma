#!/usr/bin/env python3
"""BLOQUE G, Paso 5: modelado radiómico."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "modelado7"))
import stats as S
import escalera as E

ROOT = S.ROOT
SEED = 42
PARQUET = f"{ROOT}/features7/radiomica_sri24_444.parquet"
SHA_PARQUET = "d747c0d685875c73a9189bf209589eb84c6083febe8c0c864911138cfca2c476"
STACK = f"{ROOT}/modelado9/out/stack_matrix_ampliado.csv"
SMOKE = os.environ.get("RADIOMICA_G_SMOKE") == "1"
OUT = os.environ.get("RADIOMICA_G_OUT") or f"{ROOT}/modelado9/out/oof_G"
assert not SMOKE or "RADIOMICA_G_OUT" in os.environ, "el smoke exige RADIOMICA_G_OUT"
DESC = f"{OUT}/descriptivo"
INFORME = f"{ROOT}/modelado9/out/informe_G"
B3_COL = "base_vol_edad_lado"
MDE = 0.095

NAN_MAX, MODA_MAX = 0.10, 0.95
K_GRID, K_MAX, N_BINS_MI = [10, 25, 50, 100], 100, 10

GRID = {
    "en": [{"C": C, "l1": l1} for C in E.GRID_C for l1 in E.GRID_L1],   # 21
    "rf": [{"min_samples_leaf": m, "max_depth": d} for m in (1, 5, 10) for d in (None, 6)],
    "xgb": [{"max_depth": d, "min_child_weight": w} for d in (2, 3, 4) for w in (1, 5)],
    "tabpfn": [{}],
}
CONFIGS = {
    # nombre                 modelo    mrmr   B3     etiqueta    destino
    "en":                   ("en",     False, False, "real",     OUT),
    "rf":                   ("rf",     False, False, "real",     OUT),
    "rf_mrmr":              ("rf",     True,  False, "real",     OUT),
    "xgb":                  ("xgb",    False, False, "real",     OUT),
    "xgb_mrmr":             ("xgb",    True,  False, "real",     OUT),
    "tabpfn":               ("tabpfn", False, False, "real",     OUT),
    "tabpfn_mrmr":          ("tabpfn", True,  False, "real",     OUT),
    "en_b3":                ("en",     False, True,  "real",     OUT),
    "en_barajado_CONTROL":  ("en",     False, False, "barajada", OUT),
    "rf_mrmr_FUGA_global":  ("rf",     True,  False, "global",   DESC),
}
PRIMARIO = "en"
if SMOKE:
    GRID = {m: g[:2] if m != "en" else [{"C": 0.1, "l1": 0.5}] for m, g in GRID.items()}
    K_GRID = [10, 25]
N_JOBS = int(os.environ.get("RADIOMICA_G_JOBS", "60"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


SHA_CODIGO = sha256(os.path.abspath(__file__))


def carga():
    """Los 437, en el orden de stack_matrix_ampliado, con fold, etiqueta y B3 crudo."""
    assert sha256(PARQUET) == SHA_PARQUET, "parquet distinto del auditado"
    R = pd.read_parquet(PARQUET)
    sm = pd.read_csv(STACK)
    d = sm[sm[B3_COL].notna()].reset_index(drop=True)
    ids = d["paciente_id"].tolist()
    assert len(ids) == 437 and set(ids) == set(R.loc[R["en_brazo_tabular"], "ID"])
    R = R.set_index("ID").loc[ids]
    cols = [c for c in R.columns if c != "en_brazo_tabular"]
    X = R[cols].to_numpy(np.float64)
    y = d["y_no_gtr"].to_numpy(int)
    fold = d["fold"].to_numpy(int)
    folds = json.load(open(f"{ROOT}/cv_splits_5fold_444.json"))["folds"]
    for k in range(5):
        te = set(folds[f"fold_{k}"]["test"])
        assert all((i in te) == (f == k) for i, f in zip(ids, fold)), f"fold {k} no cuadra"
    df = E.carga(f"{ROOT}/features6/out/anat_nnunet_fastsurfer.csv",
                 f"{ROOT}/features6/marcus5_nnunet_fastsurfer_n444.csv")
    mapa = json.load(open(f"{ROOT}/features6/out/mapa_fuga_nnunet_fastsurfer.json"))
    _, B3, _, _, _ = E.bloques(df, mapa)
    pos = {p: i for i, p in enumerate(df["ID"])}
    B3 = B3[[pos[i] for i in ids]]
    assert np.isfinite(B3).all()
    if SMOKE:
        X, cols = X[:, :600], cols[:600]
    return dict(ids=ids, X=X, cols=cols, y=y, fold=fold, B3=B3, folds=folds, sm=d)


def particion(D, k):
    tv = np.where(D["fold"] != k)[0]   # train+val del fold externo (∩ 437)
    te = np.where(D["fold"] == k)[0]
    return tv, te


def subfolds(y_tv):
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y_tv)), y_tv))


# pasos 1-3 (no supervisados)
def max_frac_igual(X):
    """Fracción del valor más repetido de cada columna (X sin NaN)."""
    s = np.sort(X, axis=0)
    run = np.ones(X.shape[1], int); mx = np.ones(X.shape[1], int)
    for i in range(1, len(s)):
        run = np.where(s[i] == s[i - 1], run + 1, 1)
        mx = np.maximum(mx, run)
    return mx / len(X)


def prep_fit(Xtr):
    keep = np.isnan(Xtr).mean(0) <= NAN_MAX
    idx = np.where(keep)[0]
    med = np.nanmedian(Xtr[:, idx], axis=0)
    Xi = np.where(np.isnan(Xtr[:, idx]), med, Xtr[:, idx])
    ok = (Xi.var(0) > 0) & (max_frac_igual(Xi) <= MODA_MAX)
    return {"idx": idx[ok], "med": med[ok]}


def prep_apply(P, X):
    Z = X[:, P["idx"]]
    return np.where(np.isnan(Z), P["med"], Z)


def _mi(J):
    """J: conteos conjuntos (..., a, b) -> I en nats, 0·log0 = 0."""
    n = J.sum(axis=(-2, -1), keepdims=True)
    pxy = J / n
    px = pxy.sum(-1, keepdims=True); py = pxy.sum(-2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(pxy > 0, pxy * np.log(pxy / (px * py)), 0.0)
    return t.sum(axis=(-2, -1))


def mrmr_rank(Xtr, ytr, K=K_MAX, nb=N_BINS_MI):
    """mRMR-MID voraz; devuelve los índices (columnas de Xtr) de las K primeras."""
    n, p = Xtr.shape
    qs = np.quantile(Xtr, np.linspace(0, 1, nb + 1)[1:-1], axis=0)   # cortes SOLO del train
    codes = np.zeros((n, p), np.int8)
    for q in qs:
        codes += (Xtr > q).astype(np.int8)
    O = np.zeros((n, p, nb), np.float32)
    np.put_along_axis(O, codes[:, :, None].astype(np.int64), 1.0, axis=2)
    O = O.reshape(n, p * nb)
    Y = np.stack([ytr == 0, ytr == 1], 1).astype(np.float32)
    rel = _mi((Y.T @ O).reshape(2, p, nb).transpose(1, 0, 2).astype(np.float64))
    sel = [int(np.argmax(rel))]
    red = np.zeros(p)
    for _ in range(1, K):
        s = sel[-1]
        J = (O[:, s * nb:(s + 1) * nb].T @ O).reshape(nb, p, nb).transpose(1, 0, 2)
        red += _mi(J.astype(np.float64))
        score = rel - red / len(sel)
        score[sel] = -np.inf
        sel.append(int(np.argmax(score)))
    return np.array(sel)


def construye(modelo, hp, n_jobs=1):
    if modelo == "en":
        return E.modelo(hp["C"], hp["l1"])
    if modelo == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", random_state=SEED,
                                      n_jobs=n_jobs, **hp)
    if modelo == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.5, reg_lambda=1.0, tree_method="hist",
                             eval_metric="logloss", random_state=SEED, n_jobs=n_jobs, **hp)
    if modelo == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return TabPFNClassifier(device=dev, n_estimators=8, random_state=SEED,
                                ignore_pretraining_limits=True)
    raise ValueError(modelo)


def ajusta_predice(modelo, hp, Xa, ya, Xb, n_jobs=1):
    m = construye(modelo, hp, n_jobs).fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1], m


def _tarea(modelo, hp, Xa, ya, Xb, yb):
    p, _ = ajusta_predice(modelo, hp, Xa, ya, Xb)
    return roc_auc_score(yb, p) if len(set(yb)) > 1 else np.nan


# un ajuste
class Ajustes:
    """Caché de prep y mRMR por (fold, sub-fold, etiqueta). El prep es no supervisado:"""
    def __init__(self, D):
        self.D, self.prep, self.rank = D, {}, {}

    def P(self, key, rows):
        if key not in self.prep:
            self.prep[key] = prep_fit(self.D["X"][rows])
        return self.prep[key]

    def R(self, key, rows, yfit, P):
        if key not in self.rank:
            t = time.time()
            self.rank[key] = mrmr_rank(prep_apply(P, self.D["X"][rows]), yfit)
            print(f"      mRMR {key}: {time.time()-t:.1f}s  (p={len(P['idx'])})", flush=True)
        return self.rank[key]


def matrices(A, key, rows_a, rows_b, ya, mrmr, glob=None):
    """Xa, Xb de un ajuste (prep y, si toca, mRMR SOLO con rows_a). glob = (P, rank) global"""
    D = A.D
    P = glob[0] if glob else A.P(key, rows_a)
    Xa, Xb = prep_apply(P, D["X"][rows_a]), prep_apply(P, D["X"][rows_b])
    rank = None
    if mrmr:
        rank = glob[1] if glob else A.R(key, rows_a, ya, P)
    return P, Xa, Xb, rank


def plan_fold(A, cfg, k, yfit, glob=None):
    """Las tareas de la CV interna del fold k (5 sub-folds × candidatos)."""
    modelo, mrmr, b3, etiqueta, _ = CONFIGS[cfg]
    D = A.D
    tv, te = particion(D, k)
    lt = "real" if etiqueta in ("real", "global") else etiqueta
    cand = [(kk, hp) for kk in (K_GRID if mrmr else [None]) for hp in GRID[modelo]]
    tareas, mapa = [], []
    for s, (ia, ib) in enumerate(subfolds(yfit[tv])):
        ra, rb = tv[ia], tv[ib]
        _, Xa, Xb, rank = matrices(A, (k, s, lt), ra, rb, yfit[ra], mrmr, glob)
        Zs = {}
        for ci, (kk, hp) in enumerate(cand):
            if kk not in Zs:
                Za, Zb = (Xa[:, rank[:kk]], Xb[:, rank[:kk]]) if mrmr else (Xa, Xb)
                if b3:
                    Za, Zb = np.hstack([D["B3"][ra], Za]), np.hstack([D["B3"][rb], Zb])
                Zs[kk] = (Za, Zb)
            Za, Zb = Zs[kk]
            tareas.append((modelo, hp, Za, yfit[ra], Zb, yfit[rb])); mapa.append(ci)
    return {"k": k, "tv": tv, "te": te, "lt": lt, "cand": cand, "tareas": tareas, "mapa": mapa,
            "y_real_tv": D["y"][tv]}


def elige(plan, aucs):
    cand = plan["cand"]
    media = np.full(len(cand), -np.inf)
    for ci in range(len(cand)):
        v = [a for a, m in zip(aucs, plan["mapa"]) if m == ci and a == a]
        if v:
            media[ci] = np.mean(v)
    best = int(np.argmax(media))   # empate -> el primero de la rejilla
    return best, media


def reajuste(A, cfg, plan, yfit, best, glob=None):
    """Matrices del reajuste en train+val entero (prep y mRMR rehechos sobre train+val)."""
    modelo, mrmr, b3, _, _ = CONFIGS[cfg]
    D = A.D
    tv, te = plan["tv"], plan["te"]
    kk, hp = plan["cand"][best]
    P, Xa, Xb, rank = matrices(A, (plan["k"], "tv", plan["lt"]), tv, te, yfit[tv], mrmr, glob)
    sel = rank[:kk] if mrmr else np.arange(Xa.shape[1])
    Za, Zb = Xa[:, sel], Xb[:, sel]
    nombres = [D["cols"][j] for j in P["idx"][sel]]
    if b3:
        Za, Zb = np.hstack([D["B3"][tv], Za]), np.hstack([D["B3"][te], Zb])
        nombres = [f"B3_{i}" for i in range(D["B3"].shape[1])] + nombres
    return (modelo, hp, Za, yfit[tv], Zb), nombres, len(P["idx"])


def yfit_real_tv(plan):
    return plan["y_real_tv"]


def traza_fold(cfg, plan, best, media, m, nombres, n_filtros, n_entrada, t):
    modelo, mrmr = CONFIGS[cfg][:2]
    kk, hp = plan["cand"][best]
    traza = {"fold": plan["k"], "k": kk, "hp": hp, "inner_auc": float(media[best]),
             "inner_auc_rejilla": [[c[0], c[1], float(a)] for c, a in zip(plan["cand"], media)],
             "n_entrada": int(n_entrada), "n_tras_filtros": int(n_filtros), "t_s": round(t, 1)}
    if CONFIGS[cfg][3] == "barajada":
        sd, _, r = semilla_barajado(yfit_real_tv(plan), plan["k"])
        traza.update(semilla_barajado=sd, corr_perm_real=round(r, 4))
    if mrmr:
        traza["features"] = nombres
    elif modelo == "en":
        coef = m[-1].coef_.ravel()
        traza["features"] = [nombres[j] for j in np.where(coef != 0)[0]]   # lo que elige el L1
        traza["n_coef_no_cero"] = int((coef != 0).sum())
    elif modelo in ("rf", "xgb"):
        imp = m.feature_importances_
        traza["top25_importancia"] = [nombres[j] for j in np.argsort(-imp, kind="stable")[:25]]
    return traza


def _par(modelo, fn, args):
    """TabPFN va en serie (una GPU); el resto, en paralelo con modelos de 1 hilo."""
    if modelo == "tabpfn":
        return [fn(*a) for a in args]
    return Parallel(n_jobs=N_JOBS, backend="loky")(delayed(fn)(*a) for a in args)


def corre_folds(A, cfg, ks, glob=None):
    """CV interna de TODOS los folds pendientes en una sola tanda paralela, y después los"""
    modelo = CONFIGS[cfg][0]
    t0 = time.time()
    ys = {k: etiqueta_ajuste(A.D, cfg, k) for k in ks}
    planes = {k: plan_fold(A, cfg, k, ys[k], glob) for k in ks}
    plana = [(k, i) for k in ks for i in range(len(planes[k]["tareas"]))]
    print(f"    {cfg}: {len(plana)} ajustes internos en {len(ks)} folds", flush=True)
    aucs = _par(modelo, _tarea, [planes[k]["tareas"][i] for k, i in plana])
    elegido, refits = {}, []
    for k in ks:
        best, media = elige(planes[k], [a for (kk, _), a in zip(plana, aucs) if kk == k])
        args, nombres, nf = reajuste(A, cfg, planes[k], ys[k], best, glob)
        elegido[k] = (best, media, nombres, nf, args[2].shape[1])
        refits.append(args)
        planes[k]["tareas"] = None
    outs = _par(modelo, lambda *a: ajusta_predice(*a), refits) if modelo == "tabpfn" else \
        Parallel(n_jobs=min(len(ks), N_JOBS), backend="loky")(delayed(ajusta_predice)(*a) for a in refits)
    res = {}
    for k, (p, m) in zip(ks, outs):
        best, media, nombres, nf, ne = elegido[k]
        traza = traza_fold(cfg, planes[k], best, media, m, nombres, nf, ne, time.time() - t0)
        res[k] = (planes[k]["te"], p, traza)
        print(f"    {cfg} fold {k}: k={traza['k']} hp={traza['hp']} inner {traza['inner_auc']:.3f}",
              flush=True)
    return res


def semilla_barajado(y_tv, k):
    """G-47: la permutación tiene que ser ORTOGONAL a la etiqueta real. Se toma la primera"""
    lim = 1.0 / np.sqrt(len(y_tv) - 1)
    for j in range(1000):
        s = SEED + k + 100 * j
        yp = np.random.default_rng(s).permutation(y_tv)
        r = float(np.corrcoef(yp, y_tv)[0, 1])
        if abs(r) < lim:
            return s, yp, r
    raise RuntimeError("sin permutación ortogonal")


def etiqueta_ajuste(D, cfg, k):
    """La etiqueta con la que se AJUSTA en el fold k. Barajada: se permuta SOLO el train+val"""
    y = D["y"].copy()
    if CONFIGS[cfg][3] == "barajada":
        tv, _ = particion(D, k)
        _, y[tv], _ = semilla_barajado(D["y"][tv], k)
    return y


def corre_config(A, cfg):
    D = A.D
    modelo, mrmr, b3, etiqueta, dest = CONFIGS[cfg]
    os.makedirs(dest, exist_ok=True)
    cache = f"{OUT}/_cache/{SHA_CODIGO[:12]}/{cfg}"
    os.makedirs(cache, exist_ok=True)
    glob = None
    if etiqueta == "global":
        Pg = prep_fit(D["X"])
        glob = (Pg, mrmr_rank(prep_apply(Pg, D["X"]), D["y"]))
        A.prep[("todos", "global", "real")], A.rank[("todos", "global", "real")] = glob
    yp = np.full(len(D["y"]), np.nan); trazas = []
    fc = lambda k: f"{cache}/fold{k}.json"
    pend = [k for k in range(5) if not os.path.exists(fc(k))]
    if pend:
        for k, (te, p, traza) in corre_folds(A, cfg, pend, glob).items():
            r = {"te": te.tolist(), "p": p.tolist(), "traza": traza}
            json.dump(r, open(fc(k) + ".tmp", "w")); os.replace(fc(k) + ".tmp", fc(k))
    for k in range(5):
        r = json.load(open(fc(k)))
        yp[np.array(r["te"])] = np.array(r["p"]); trazas.append(r["traza"])
    assert np.isfinite(yp).all() and ((yp >= 0) & (yp <= 1)).all() and len(yp) == 437
    o = pd.DataFrame({"paciente_id": D["ids"], "fold": D["fold"], "y_prob": yp, "y_true": D["y"],
                      "brazo": f"radiomica_{cfg}", "config": f"radiomica_{cfg}@sri24",
                      "evento": "no_gtr", "espacio": "sri24"})
    f = f"{dest}/oof_radiomica_{cfg}_sri24.csv"
    o.to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)
    meta = {"config": cfg, "modelo": modelo, "mrmr": mrmr, "b3": b3, "etiqueta": etiqueta,
            "auroc": round(roc_auc_score(D["y"], yp), 4), "sha_codigo": SHA_CODIGO,
            "sha_parquet": SHA_PARQUET, "fecha": datetime.now().isoformat(timespec="seconds"),
            "grid": GRID[modelo], "k_grid": K_GRID if mrmr else None, "folds": trazas,
            "maquina": os.uname().nodename}
    if modelo == "tabpfn":
        import tabpfn, torch
        meta.update(tabpfn=tabpfn.__version__, torch=torch.__version__,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    vram_pico_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)
                    if torch.cuda.is_available() else None)
    json.dump(meta, open(f"{dest}/features_radiomica_{cfg}_sri24.json", "w"), indent=1)
    print(f"  {cfg}: AUROC OOF {meta['auroc']:.4f} -> {f}", flush=True)
    return f


def guarda_rankings(A):
    if not A.rank:
        return
    f = f"{OUT}/mrmr_rankings_sri24.json"
    prev = json.load(open(f)) if os.path.exists(f) else {}
    for (k, s, lt), r in A.rank.items():
        P = A.prep[(k, s, lt)]
        prev[f"{lt}|fold{k}|{s}"] = [A.D["cols"][j] for j in P["idx"][r]]
    json.dump(prev, open(f, "w"), indent=0)


def medir(D):
    A = Ajustes(D)
    k = 0
    tv, te = particion(D, k)
    t = time.time(); P = A.P((k, "tv", "real"), tv); t_prep = time.time() - t
    print(f"  prep (pasos 1-3) sobre train+val: {t_prep:.1f}s, {len(P['idx'])} de {D['X'].shape[1]} sobreviven")
    t = time.time(); traza = corre_folds(A, "rf_mrmr", [k])[k][2]
    t_fold = time.time() - t
    print(f"  fold completo rf_mrmr: {t_fold:.1f}s")
    # EN sin selección: un ajuste a la C más alta (el más lento con saga)
    Xa = prep_apply(P, D["X"][tv])
    tiempos_en = {}
    for C in (0.01, 1.0, 10.0):
        t = time.time(); E.modelo(C, 0.5).fit(Xa, D["y"][tv]); tiempos_en[C] = round(time.time() - t, 1)
    print(f"  un ajuste EN (saga, {Xa.shape[1]} features, l1 0,5) por C: {tiempos_en}")
    return {"t_prep": t_prep, "t_fold_rf_mrmr": t_fold, "traza": traza, "t_en": tiempos_en}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medir", action="store_true")
    ap.add_argument("--config", action="append", choices=list(CONFIGS))
    ap.add_argument("--todas", action="store_true")
    a = ap.parse_args()
    print(f"[radiomica_G] {datetime.now():%F %T}  sha código {SHA_CODIGO[:12]}  máquina {os.uname().nodename}")
    D = carga()
    print(f"  437 × {D['X'].shape[1]}; no-GTR {D['y'].sum()}; B3 {D['B3'].shape}")
    if a.medir:
        r = medir(D)
        json.dump(r, open(f"{os.environ.get('MEDIR_OUT', '/dev/null')}", "w"), default=str)
        return
    cfgs = list(CONFIGS) if a.todas else (a.config or [])
    A = Ajustes(D)
    for c in cfgs:
        print(f"== {c}", flush=True)
        corre_config(A, c)
        guarda_rankings(A)


if __name__ == "__main__":
    main()
