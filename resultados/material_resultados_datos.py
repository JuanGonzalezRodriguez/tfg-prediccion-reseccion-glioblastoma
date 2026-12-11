#!/usr/bin/env python3
"""Datos del capítulo 7 (MATERIAL_RESULTADOS.md)."""
import os, json, sqlite3
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AU
G = Path(os.environ["GTR_DATA"]).resolve(); R = Path(__file__).resolve().parents[1]
OUT = R / "resultados/figuras_TFG_final/datos"; OUT.mkdir(parents=True, exist_ok=True)
SHA = "e5abc3018f8265cac6e3448117ca11aaddb864f3cd3bd5c69ca25af83eecd274"
TAB = ["baseline", "anat_en_atlas", "anat_atlas", "anat_tabpfn_atlas"] + [f"radiomica_{c}_{m}" for c in ("en", "xgb", "tabpfn") for m in ("t1ce", "flair", "ambas")]
LIT = ["anat_en_lit", "anat_lit", "anat_tabpfn_lit"]; FS = ["anat_en_fastsurfer", "anat_fastsurfer", "anat_tabpfn_fastsurfer"]
IMG = [f"{q}_{m}" for q in ("fm", "cnn", "vit") for m in ("t1ce", "flair", "ambas")]; FUS = ["fusion_" + n for n in IMG]
M34 = TAB + LIT + IMG + FUS; TODOS = M34 + FS; assert len(M34) == 34
frente = lambda n: ("clinico" if n == "baseline" else "fusion" if n.startswith("fusion") else "anatomico" if n.startswith("anat") else "radiomica" if n.startswith("rad") else "imagen")
dirm = lambda n: G / ("vuelco/epimeteo" if "fm_" in n else "validacion_externa") / n
def oof(n):
    o = pd.read_csv(dirm(n) / f"oof_{n}_sri24.csv").set_index("paciente_id"); assert set(o.evento) == {"no_gtr"}; return o
def db(n):
    if n.startswith(("fm_", "fusion_fm_")): return G / "vuelco/epimeteo" / n / "estudio.db"
    if frente(n) in ("imagen", "fusion"): return G / "vuelco/img" / f"{n}_sri24" / "estudio.db"
    return G / "vuelco/tabular" / n / "estudio.db"

# bootstrap pareado
b = oof("baseline"); y = b.y_true.to_numpy(int); P = {}
for n in TODOS:
    o = oof(n).loc[b.index]; assert (o.y_true.to_numpy() == y).all() and len(o) == 86; P[n] = o.y_prob.to_numpy(float)
assert y.sum() == 31
rng = np.random.default_rng(42); BA, BP = {n: [] for n in TODOS}, {n: [] for n in TODOS}
for _ in range(4000):
    i = rng.integers(0, 86, 86)
    if len(set(y[i].tolist())) < 2: continue
    for n in TODOS: BA[n].append(AU(y[i], P[n][i])); BP[n].append(AP(y[i], P[n][i]))
BA = {n: np.array(v) for n, v in BA.items()}; BP = {n: np.array(v) for n, v in BP.items()}; NB = len(BA["baseline"])
au = {n: AU(y, P[n]) for n in TODOS}; ap = {n: AP(y, P[n]) for n in TODOS}
q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
def par(a, r, metr="auroc"):
    B, pt = (BA, au) if metr == "auroc" else (BP, ap); d = B[a] - B[r]; lo, hi = q(d)
    return pt[a] - pt[r], lo, hi, float((d <= 0).mean())
filas = []
for n in TODOS:
    da, dal, dah, _ = par(n, "baseline"); dp, dpl, dph, _ = par(n, "baseline", "auprc")
    filas.append(dict(modelo=n, frente=frente(n), en_tfg=n in M34, auroc=au[n], auroc_lo=q(BA[n])[0], auroc_hi=q(BA[n])[1], auprc=ap[n], auprc_lo=q(BP[n])[0], auprc_hi=q(BP[n])[1],
                      d_auroc=da, d_auroc_lo=dal, d_auroc_hi=dah, d_auprc=dp, d_auprc_lo=dpl, d_auprc_hi=dph))
A = pd.DataFrame(filas).set_index("modelo")
v3 = pd.read_csv(R / "resultados/figuras_TFGv3/datos/delta_pareado_34.csv").set_index("modelo")
dm = (A.loc[v3.index, ["d_auroc_lo", "d_auroc_hi", "d_auprc_lo", "d_auprc_hi"]] - v3[["d_auroc_lo", "d_auroc_hi", "d_auprc_lo", "d_auprc_hi"]]).abs().max().max()
print("reproduce delta_pareado_34 (máx |Δ IC|):", dm); assert dm < 1e-12
TA = pd.read_csv(G / "huca/fase3/tablas/tabla_A_upenn.csv").set_index("modelo")
assert (A.auroc - TA.auroc[A.index]).abs().max() < 1e-12 and (A.auprc - TA.auprc[A.index]).abs().max() < 1e-12
A.to_csv(OUT / "tabla_A_upenn_completa.csv"); print("bootstrap válidos", NB)
F = []
for n in IMG:
    f = "fusion_" + n
    for ref, et in ((n, "imagen sola"), ("anat_en_atlas", "anat_en_atlas (0,711)"), ("anat_tabpfn_atlas", "anat_tabpfn_atlas (0,718)")):
        d, lo, hi, pl = par(f, ref); F.append(dict(fusion=f, frente_ref=et, ref=ref, auroc_fusion=au[f], auroc_ref=au[ref], d_auroc=d, lo=lo, hi=hi, p_d_menor_igual_0=pl))
F = pd.DataFrame(F); F.to_csv(OUT / "delta_fusiones.csv", index=False); print(F.round(3).to_string())

# desarrollo (A1) y CV vs test (C2)
def estudio(n):
    p = db(n)
    if not p.exists(): return None
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    st = dict(c.execute("select state, count(*) from trials group by state").fetchall())
    best = c.execute("select max(v.value) from trials t join trial_values v using(trial_id) where t.state='COMPLETE'").fetchone()[0]
    t = c.execute("select datetime_start, datetime_complete from trials where datetime_complete is not null").fetchall(); c.close()
    h = sum((datetime.fromisoformat(b_) - datetime.fromisoformat(a_)).total_seconds() for a_, b_ in t) / 3600
    return dict(COMPLETE=st.get("COMPLETE", 0), PRUNED=st.get("PRUNED", 0), FAIL=st.get("FAIL", 0), best_db=best, horas_busqueda=h)
D = []
for n in TODOS:
    h = json.loads((dirm(n) / "hiperparametros.json").read_text()); assert h["particion_sha256"] == SHA and h["n_test"] == 86 and h["n_train"] == 350 and not h["smoke"]
    e = estudio(n); me = h.get("mejores_epocas")
    if me is not None: assert h["epocas_reentreno"] == int(np.median(me)) + 1, n
    if e and e["best_db"] is not None: assert abs(e["best_db"] - h["score_cv_interna"]) < 1e-9, (n, e["best_db"], h["score_cv_interna"])
    modelo = h.get("modelo") or h.get("arquitectura") or "fm"
    D.append(dict(modelo=n, frente=frente(n), en_tfg=n in M34, algoritmo=modelo, busqueda=("BOHB (TPE + Hyperband)" if frente(n) in ("imagen", "fusion") else "sin búsqueda (rejilla k mRMR)" if modelo == "tabpfn" and h.get("mrmr") else "sin búsqueda" if modelo == "tabpfn" else "TPE sin poda"),
                  score_cv_interna=h["score_cv_interna"], auroc_test=au[n], brecha=h["score_cv_interna"] - au[n], trial=h.get("trial"),
                  hiperparametros=json.dumps(h["hiperparametros"], ensure_ascii=False), rejilla_k=json.dumps(h.get("rejilla_k_cv_interna")) if h.get("rejilla_k_cv_interna") else "",
                  COMPLETE=e and e["COMPLETE"], PRUNED=e and e["PRUNED"], FAIL=e and e["FAIL"], horas_busqueda=e and e["horas_busqueda"],
                  mejores_epocas=json.dumps(me) if me else "", epocas_reentreno=h.get("epocas_reentreno"), sd_prob_test=float(np.std(P[n], ddof=1)), n_columnas_modelo=h.get("n_columnas_modelo")))
D = pd.DataFrame(D).set_index("modelo"); D.to_csv(OUT / "desarrollo_hiperparametros.csv"); print(D.drop(columns=["hiperparametros"]).round(3).to_string())
r = D[D.en_tfg]; print("Spearman CV-test (34):", r[["score_cv_interna", "auroc_test"]].corr("spearman").iloc[0, 1], "brecha media", r.brecha.mean())
print("horas búsqueda por frente:\n", D.groupby("frente").horas_busqueda.agg(["sum", "median"]))
