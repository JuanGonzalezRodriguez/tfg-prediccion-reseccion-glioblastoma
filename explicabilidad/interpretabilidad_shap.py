#!/usr/bin/env python3
"""SHAP de 5 tabulares sobre el test de 86 (evento no-GTR)."""
import importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_pipeline/tools"))
import huca_fase3 as H
G, VE = H.G, H.VE; OUT = G / "interpretabilidad"; NS = int(os.environ.get("NSAMPLES", 512))
part = json.loads((Path(__file__).resolve().parents[1] / "00_pipeline/config/vuelco_fold0_interna3_comun.json").read_text())
for n in sys.argv[1:]:
    d = VE / n; hp = json.loads((d / "hiperparametros.json").read_text())
    spec = importlib.util.spec_from_file_location("vuelco_pipeline", d / "vuelco_pipeline.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.modules["vuelco_pipeline"] = m
    pipe = joblib.load(d / "modelo.joblib"); o = H.oof_de(d, n); t = H.tablas_upenn(hp).set_index("ID")
    X = pipe.transforma(t.loc[o.index].reset_index()); Xt = pipe.transforma(t.loc[part["train_val"]].reset_index()); e = pipe.estimador
    p = e.predict_proba(X)[:, 1]; assert np.abs(p - o.y_prob).max() < 1e-6; t0 = time.time()
    if hp["modelo"] == "en":
        sc, lr = e[0], e[-1]; assert list(lr.classes_) == [0, 1]; Z, Zt = sc.transform(X), sc.transform(Xt)
        S = lr.coef_[0] * (Z - Zt.mean(0)); base = float(lr.intercept_[0] + lr.coef_[0] @ Zt.mean(0)); fx = np.log(p / (1 - p)); esc = "log-odds"
    elif hp["modelo"] == "xgb":
        import xgboost as xgb
        c = e.get_booster().predict(xgb.DMatrix(X), pred_contribs=True); S, base = c[:, :-1], float(c[0, -1]); fx = np.log(p / (1 - p)); esc = "log-odds"
    else:
        from sklearn.cluster import KMeans
        mu, sd = Xt.mean(0), np.where(Xt.std(0) > 0, Xt.std(0), 1); Zt = (Xt - mu) / sd
        km = KMeans(8, random_state=42, n_init=10).fit(Zt); idx = [int(np.argmin(((Zt - k) ** 2).sum(1))) for k in km.cluster_centers_]
        w = np.bincount(km.labels_, minlength=8) / len(Zt)
        f = lambda A: e.predict_proba(A)[:, 1]
        sh, k = map(int, os.environ.get("SHARD", "0/1").split("/"))
        if sh >= 0:
            import shap
            from shap.utils._legacy import DenseData
            ex = shap.KernelExplainer(f, DenseData(Xt[idx], [str(i) for i in range(X.shape[1])], None, w)); np.random.seed(42)
        parc = OUT / f"shap_parcial_{n}_{sh}.npy"
        if sh >= 0 and k > 1: np.save(parc, np.asarray(ex.shap_values(X[sh::k], nsamples=NS, l1_reg="num_features(30)" if X.shape[1] > 40 else 0, silent=True))); print(n, "parcial", sh, flush=True); continue
        if sh < 0:
            S = np.zeros(X.shape); [S.__setitem__(slice(i, None, k), np.load(OUT / f"shap_parcial_{n}_{i}.npy")) for i in range(k)]
        else: S = np.asarray(ex.shap_values(X, nsamples=NS, l1_reg="num_features(30)" if X.shape[1] > 40 else 0, silent=True))
        base = float(ex.expected_value) if sh >= 0 else float(w @ f(Xt[idx]) / w.sum()); fx = p; esc = "probabilidad"   # = fnull de KernelExplainer
    dif = float(np.abs(S.sum(1) + base - fx).max()); print(n, "aditividad máx", dif, round(time.time() - t0), "s", flush=True); assert dif < 1e-3
    np.savez_compressed(OUT / f"shap_{n}.npz", S=S, X=X, base=base, cols=np.array(pipe.columnas_modelo), ids=np.array(o.index), y=o.y_true.to_numpy(), escala=esc)
