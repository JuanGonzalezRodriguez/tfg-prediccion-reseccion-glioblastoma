#!/usr/bin/env python3
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

G = Path(os.environ["GTR_DATA"]).resolve()
_spec = importlib.util.spec_from_file_location(
    "probe_incremental", G / "PROYECTO_GTR/02_foundation_model/evaluation/probe_incremental.py")
_pi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pi)
SEED, NBOOT = _pi.SEED, _pi.NBOOT
OBSOLETOS = [
    (G / "vuelco" / "_obsoletos_hyperband_20261124" / "oof",
     "tabulares CON Hyperband (cohorte 436, 2026-11-18)",
     "No es canónica: misma receta y cohorte, pero con Hyperband "
     "podando por subfolds. Los TabPFN no tenían búsqueda: deben coincidir con los nuevos."),
    (G / "vuelco" / "_obsoletos_sinbalanceo_20261111" / "oof",
     "versión obsoleta SIN balanceo (2026-11-10)",
     "No es canónica. Se deja para trazabilidad."),
    (G / "vuelco" / "_obsoletos_tabpfn_sinmrmr_20261116" / "oof",
     "TabPFN radiómico SIN mRMR (2026-11-11)",
     "No es canónica: con 8 estimadores TabPFN no veía el 16-58 % de "
     "las columnas radiómicas. Se deja para trazabilidad."),
    (G / "vuelco" / "_obsoletos_sinsexo_20261117" / "oof",
     "versión SIN sexo (baseline, anatómicas y radiómica, 2026-11-11/16)",
     "No es canónica: el bloque clínico no llevaba el sexo, el baseline "
     "y la radiómica usaban 437 (intersección con FastSurfer) en lugar de su n máximo, y la "
     "radiómica no llevaba el bloque clínico dentro. Se deja para trazabilidad."),
]


def boot(y, p, seed=SEED, n=NBOOT):
    """IC95 de AUROC y AUPRC con los mismos índices (el bucle de boot_ci_auc)."""
    rng = np.random.default_rng(seed)
    au, ap = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) > 1:
            au.append(roc_auc_score(y[i], p[i]))
            ap.append(average_precision_score(y[i], p[i]))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(au), q(ap)


def carga(directorio):
    oofs = {}
    for f in sorted(Path(directorio).glob("oof_*_sri24.csv")):
        d = pd.read_csv(f)
        if set(d["evento"]) != {"no_gtr"} or set(d["espacio"]) != {"sri24"}:
            raise SystemExit(f"{f.name}: evento/espacio distinto de no_gtr/sri24")
        if not d["paciente_id"].is_unique or d["y_prob"].isna().any():
            raise SystemExit(f"{f.name}: ids repetidos o y_prob vacía")
        oofs[f.name[len("oof_"):-len("_sri24.csv")]] = d.set_index("paciente_id")
    return oofs


def fila(nombre, d):
    y, p = d["y_true"].to_numpy(int), d["y_prob"].to_numpy(float)
    (al, ah), (pl, ph) = boot(y, p)
    return {"frente": nombre, "n": len(y), "no_gtr": int(y.sum()),
            "prevalencia": y.mean(), "auroc": roc_auc_score(y, p), "auroc_lo": al,
            "auroc_hi": ah, "auprc": average_precision_score(y, p), "auprc_lo": pl,
            "auprc_hi": ph, "auprc_menos_prev": average_precision_score(y, p) - y.mean()}


def tabla_md(df):
    out = ["| Frente | n | no-GTR | Prevalencia (suelo AUPRC) | AUROC [IC95] | AUPRC [IC95] | "
           "AUPRC − prevalencia |", "|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        out.append(f"| {r.frente} | {r.n} | {r.no_gtr} | {r.prevalencia:.3f} | "
                   f"{r.auroc:.3f} [{r.auroc_lo:.3f}; {r.auroc_hi:.3f}] | "
                   f"{r.auprc:.3f} [{r.auprc_lo:.3f}; {r.auprc_hi:.3f}] | "
                   f"{r.auprc_menos_prev:+.3f} |")
    return "\n".join(out)


def main():
    oofs = carga(G / "vuelco" / "oof")
    if not oofs:
        raise SystemExit("no hay OOF en vuelco/oof")
    t1 = pd.DataFrame([fila(k, d) for k, d in oofs.items()])
    base = {k: d for k, d in oofs.items() if "_lit" not in k}
    comunes = sorted(set.intersection(*(set(d.index) for d in base.values())))
    lit_fuera = [k for k in oofs if "_lit" in k and not set(comunes) <= set(oofs[k].index)]
    en_t2 = {k: d for k, d in oofs.items() if k not in lit_fuera}

    def interseccion(grupo, ids):
        ys = {k: d.loc[ids, "y_true"].to_numpy(int) for k, d in grupo.items()}
        if any((v != next(iter(ys.values()))).any() for v in ys.values()):
            raise SystemExit("y_true distinta entre frentes en la intersección")
        return pd.DataFrame([fila(k, d.loc[ids]) for k, d in grupo.items()]), ys
    t2, ys = interseccion(en_t2, comunes)
    t1["tabla"], t2["tabla"] = "propio_n", f"interseccion_{len(comunes)}"
    partes = [t1, t2]
    t2b = None
    if lit_fuera:
        comunes_lit = sorted(set.intersection(*(set(d.index) for d in oofs.values())))
        t2b, ys_b = interseccion(oofs, comunes_lit)
        t2b["tabla"] = f"interseccion_con_lit_{len(comunes_lit)}"
        partes.append(t2b)

    md = ["# Informe del vuelco — AUROC y AUPRC por frente", "",
          "Generado por `modelado9/informe_vuelco.py`. Clase positiva = **no-GTR**. "
          f"IC95 bootstrap de pacientes, {NBOOT} réplicas, semilla {SEED}; AUROC y AUPRC con los "
          "mismos remuestreos. **El suelo del AUPRC es la prevalencia, no 0,5.** "
          "MDE ≈ 0,21 en AUROC con n ≈ 86: las diferencias entre frentes "
          "menores que eso no son detectables.", "",
          "## 1. Cada frente con su propio test", "", tabla_md(t1), "",
          f"## 2. Intersección común (n = {len(comunes)}, prevalencia "
          f"{ys[next(iter(ys))].mean():.3f}) — la tabla para comparar frentes", "",
          tabla_md(t2), ""]
    if t2b is not None:
        md += [f"## 2b. Intersección con LIT (n = {len(comunes_lit)}, prevalencia "
               f"{ys_b[next(iter(ys_b))].mean():.3f})", "",
               f"Los frentes LIT ({', '.join(lit_fuera)}) no cubren los {len(comunes)} de la "
               "tabla 2: aquí todos los frentes "
               "sobre la intersección que incluye LIT.", "", tabla_md(t2b), ""]
    n_sec = 3
    for directorio, titulo, motivo in OBSOLETOS:
        if not directorio.exists():
            continue
        obs = carga(directorio)
        t3 = pd.DataFrame([fila(k, d) for k, d in obs.items()])
        t3["tabla"] = f"obsoleta:{directorio.parent.name}"
        partes.append(t3)
        md += [f"## {n_sec}. Registro: {titulo}", "", motivo, "", tabla_md(t3), ""]
        n_sec += 1
    pd.concat(partes).to_csv(G / "vuelco" / "informe_vuelco.csv", index=False)
    (G / "vuelco" / "informe_vuelco.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
