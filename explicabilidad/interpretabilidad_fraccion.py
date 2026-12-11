#!/usr/bin/env python3
"""Fracción de Grad-CAM (clase no-GTR) dentro del tumor, test de 86."""
import os, json
from pathlib import Path
import numpy as np, pandas as pd, torch, nibabel as nib
import torch.nn.functional as F
G = Path(os.environ["GTR_DATA"]).resolve(); I = G / "interpretabilidad"
O = Path(__file__).resolve().parents[1] / "resultados/figuras_TFGv3/datos"; OUT = []
up = pd.read_csv(G / "hucalike/tables/sri24_manifest.csv").set_index("ID"); hu = pd.read_csv(G / "huca/tables/sri24_manifest.csv").set_index("ID")
y = pd.read_csv(G / "validacion_externa/baseline/oof_baseline_sri24.csv").set_index("paciente_id").y_true
M = ["fusion_fm_ambas", "fm_t1ce", "cnn_t1ce", "fusion_vit_t1ce"]; Z = {m: np.load(I / f"cam_{m}.npz") for m in M}
pred = {"fusion_fm_ambas": 0, "fm_t1ce": 0, "cnn_t1ce": 0, "fusion_vit_t1ce": 0}
ms = {}
def mask(p):
    if p not in ms:
        r = (hu if p.startswith("HUCA") else up).loc[p]
        ms[p] = [torch.from_numpy(np.asarray(nib.load(r[k]).dataobj) > 0).cuda().float() for k in ("mask_path", "brainmask_path")]
    return ms[p]
for m in M:
    z = Z[m]; ids = list(z["ids"])
    of = pd.read_csv(G / ("vuelco/epimeteo" if "fm_" in m else "validacion_externa") / m / f"oof_{m}_sri24.csv").set_index("paciente_id").y_prob
    pq = pd.Series(z["p"], ids); hp = pd.read_csv(G / f"huca/fase3/pred/{m}.csv").set_index("ID").p_no_gtr
    dm = max((pq[of.index] - of).abs().max(), (pq[hp.index] - hp).abs().max()); print(m, "dmax P(no-GTR) vs OOF/HUCA", dm); pred[m] = dm
    for k in ("no_gtr", "gtr"):
        for p, c in zip(ids, z["cam_" + k]):
            t, b = mask(p); u = F.interpolate(torch.from_numpy(c)[None, None].cuda().float(), t.shape, mode="trilinear", align_corners=False)[0, 0]
            g = F.adaptive_avg_pool3d(t[None, None], c.shape); te = F.interpolate(g, t.shape, mode="trilinear", align_corners=False)[0, 0]
            s, sb = float(u.sum()), float((u * b).sum())
            OUT.append(dict(modelo=m, clase=k, ID=p, nulo=s <= 1e-12, f_vol=float((u * t).sum()) / s if s > 1e-12 else np.nan,
                f_cerebro=float((u * t * b).sum()) / sb if sb > 1e-12 else np.nan, ref=float((t * b).sum() / b.sum()),
                techo=float((te * t * b).sum() / (te * b).sum()), fuera_cerebro=1 - sb / s if s > 1e-12 else np.nan))
d = pd.DataFrame(OUT); d["cohorte"] = np.where(d.ID.str.startswith("HUCA"), "HUCA", "UPENN"); d["y"] = d.ID.map(y); d.to_csv(O / "fraccion_por_paciente.csv", index=False)
rng = np.random.default_rng(42); R = []
for (m, k), g in d[d.cohorte == "UPENN"].groupby(["modelo", "clase"], sort=False):
    assert len(g) == 86; v = g[~g.nulo & g.f_cerebro.notna()]; D = (v.f_cerebro / v.ref).to_numpy(); n = len(v); ix = rng.integers(0, n, (4000, n)) if n else None
    R.append(dict(modelo=m, clase=k, n=n, nulos=int(86 - n), f=v.f_cerebro.mean(), lo=np.percentile(v.f_cerebro.to_numpy()[ix].mean(1), 2.5), hi=np.percentile(v.f_cerebro.to_numpy()[ix].mean(1), 97.5),
        ref=v.ref.mean(), techo=v.techo.mean(), dif_lo=np.percentile((v.f_cerebro - v.ref).to_numpy()[ix].mean(1), 2.5), dif_hi=np.percentile((v.f_cerebro - v.ref).to_numpy()[ix].mean(1), 97.5), mediana_ratio=np.median(D), f_vol=v.f_vol.mean(), fuera_cerebro=v.fuera_cerebro.mean()))
R = pd.DataFrame(R); R.to_csv(O / "fraccion_resumen.csv", index=False); print(R.round(3).to_string())
