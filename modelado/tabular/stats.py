"""BLOQUE 7 — estadística de comparación pareada."""
import importlib.util, os
import numpy as np
from sklearn.metrics import roc_auc_score

def _raiz():
    """Raiz de los DATOS (GTR_DATA), con ASSERT. No la del codigo."""
    testigos = ("cv_splits_5fold_444.json", "hucalike/tables/cohort_final.csv")
    cand = []
    if os.environ.get("GTR_DATA"):
        cand.append(os.environ["GTR_DATA"])
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        d = os.path.dirname(d)
        cand.append(d)
    for c in cand:
        if all(os.path.exists(os.path.join(c, t)) for t in testigos):
            return c
    raise SystemExit(
        "[raiz] ABORTADO: ninguna raiz candidata contiene los datos.\n"
        f"  probadas: {cand}\n"
        f"  se exigen: {list(testigos)}\n"
        "  Exporta GTR_DATA=/ruta/a/gtr_cohort, o ejecuta la copia que vive junto a\n"
        "  los datos (gtr_cohort/modeladoN), no la del repo."
    )


ROOT = _raiz()
_P = f"{ROOT}/PROYECTO_GTR/02_foundation_model/evaluation/probe_incremental.py"
_spec = importlib.util.spec_from_file_location("probe_incremental", _P)
_pi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pi)

delong_p       = _pi.delong_p   # (p, delta) pareado
boot_ci_auc    = _pi.boot_ci_auc   # IC95 del AUROC (4000 remuestreos)
boot_ci_delta  = _pi.boot_ci_delta
cv_probe       = _pi.cv_probe
SEED, NBOOT    = _pi.SEED, _pi.NBOOT

def auc(y, p):
    return float(roc_auc_score(y, p))

def permutacion_delta(y, pa, pb, n=2000, seed=SEED):
    """p por permutación: se baraja la ETIQUETA y se recalcula el Δ. Tercera vía,"""
    rng = np.random.default_rng(seed)
    obs = auc(y, pa) - auc(y, pb)
    y = np.asarray(y); nulo = []
    for _ in range(n):
        ys = rng.permutation(y)
        nulo.append(auc(ys, pa) - auc(ys, pb))
    nulo = np.asarray(nulo)
    return float((np.abs(nulo) >= abs(obs)).mean()), obs

def mde(lo, hi, potencia=0.80):
    """Efecto mínimo detectable a partir del IC95 de un Δ ya medido."""
    se = (hi - lo) / 2.0 / 1.959964
    z = {0.80: 0.8416, 0.90: 1.2816}[potencia]
    return float((1.959964 + z) * se), float(se)

def compara_anidados(y, p_nuevo, p_previo, etiqueta="", n_perm=2000):
    """Veredicto de un peldaño frente al ANTERIOR. 'aporta' exige que el IC95"""
    a_n, a_p = auc(y, p_nuevo), auc(y, p_previo)
    lo, hi = boot_ci_delta(y, p_nuevo, p_previo)
    pdl, _ = delong_p(y, p_nuevo, p_previo)
    pperm, _ = permutacion_delta(y, p_nuevo, p_previo, n=n_perm)
    aporta = bool(lo > 0 or hi < 0)
    m, se = mde(lo, hi)
    return {"peldano": etiqueta, "auroc": round(a_n, 4), "auroc_previo": round(a_p, 4),
            "delta": round(a_n - a_p, 4), "ic_delta_lo": round(lo, 4), "ic_delta_hi": round(hi, 4),
            "delong_p": round(pdl, 4) if pdl == pdl else float("nan"),
            "perm_p": round(pperm, 4), "aporta": aporta,
            "mde_80": round(m, 4), "se_delta": round(se, 4)}
