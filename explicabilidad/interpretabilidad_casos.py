#!/usr/bin/env python3
"""Grad-CAM + IG de cnn_t1ce (mejor imagen sola, AUROC 0,638) en 4 casos del test de 86."""
import os, sys, json
os.environ["GATE_SPACE"] = "sri24"
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "01_custom_models/scripts"), str(R / "01_custom_models")]
import numpy as np, pandas as pd, torch, nibabel as nib
import torch.nn.functional as F
import bohb_img as B
G = Path(os.environ["GTR_DATA"]).resolve(); I = G / "interpretabilidad"; dev = torch.device("cuda")
N = "cnn_t1ce"; d = G / "validacion_externa" / N; h = json.loads((d / "hiperparametros.json").read_text())
o = pd.read_csv(d / f"oof_{N}_sri24.csv").set_index("paciente_id"); assert len(o) == 86
nog, gtr = o[o.y_true == 1].y_prob.sort_values(), o[o.y_true == 0].y_prob.sort_values()
CASOS = {"no-GTR, acierto": nog.index[-1], "no-GTR, fallo": nog.index[0], "GTR, acierto": gtr.index[0], "GTR, fallo": gtr.index[-1]}
assert nog.iloc[-1] > .5 > nog.iloc[0] and gtr.iloc[0] < .5 < gtr.iloc[-1]; print(CASOS)
m, _ = B.build_model(h["arquitectura"], in_channels=1, use_coords=False, model_cfg=h["model_cfg"], device=torch.device("cpu"))
m.load_state_dict(torch.load(d / "modelo.pth", map_location="cpu", weights_only=True)); m = m.to(dev).eval()
for p in m.parameters(): p.requires_grad_(False)
part = B.vb.cargar_particion(B.INTERNA, G / "cv_splits_5fold_444.json"); up = B.G.load_cohort()[0]; up = up[up.ID.isin(part["test"])]
man = pd.read_csv(G / "hucalike/tables/sri24_manifest.csv").set_index("ID"); col = [c for c in man.columns if "t1ce" in c.lower() and "path" in c.lower()][0]
cam = np.load(I / f"cam_{N}.npz"); cids = list(cam["ids"])
def desenfoca(x, s=10.0):
    r = int(3 * s); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype); g = torch.exp(-t * t / (2 * s * s)); g /= g.sum(); n = x.shape[1]
    for ej in range(3):
        fo = [1, 1, 1]; fo[ej] = 2 * r + 1; pa = [0, 0, 0]; pa[ej] = r
        x = F.conv3d(x, g.view(1, 1, *fo).expand(n, 1, *fo), padding=pa, groups=n)
    return x
D = {"casos": json.dumps(CASOS)}
for k, pid in CASOS.items():
    x = B.G._loader(up[up.ID == pid].copy(), "gtr_label", ["t1ce"], "val", False, 1, num_workers=0, aug_policy=B.AUG).dataset[0][0][None].to(dev)
    p = float(1 - torch.sigmoid(m(x).reshape(()))); assert abs(p - o.y_prob[pid]) < 1e-4, (pid, p, o.y_prob[pid])
    b = desenfoca(x); s = torch.zeros_like(x); K = 64
    for j in range(K):
        xx = (b + (x - b) * ((j + .5) / K)).requires_grad_(True); s += torch.autograd.grad(-m(xx).sum(), xx)[0] / K   # −logit(GTR) = logit(no-GTR)
    a = (s * (x - b))[0].sum(0); tot = float(-m(x).sum() + m(b).sum()); comp = float(a.sum()); print(k, pid, "P", round(p, 3), "completitud", comp, "vs", tot, flush=True)
    g = a.cpu().numpy().astype(np.float32)
    r = man.loc[pid]; im = nib.load(r[col]); img = im.get_fdata(); t = np.asarray(nib.load(r.mask_path).dataobj) > 0; br = np.asarray(nib.load(r.brainmask_path).dataobj) > 0
    assert img.shape == g.shape, (img.shape, g.shape); z = int(t.sum((0, 1)).argmax())
    c = cam["cam_no_gtr"][cids.index(pid)]; u = F.interpolate(torch.from_numpy(c)[None, None].float(), img.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    sm = F.avg_pool3d(torch.from_numpy(g)[None, None], 5, 1, 2)[0, 0].numpy(); ab = np.abs(g)
    D.update({f"img_{pid}": img[:, :, z], f"tum_{pid}": t[:, :, z], f"cer_{pid}": br[:, :, z], f"z_{pid}": z, f"p_{pid}": p, f"y_{pid}": int(o.y_true[pid]),
              f"cam_{pid}": u[:, :, z] / (u.max() or 1), f"ig_{pid}": sm[:, :, z], f"comp_{pid}": np.array([comp, tot]),
              f"igf_{pid}": float((ab * t).sum() / ab.sum()), f"camf_{pid}": float((u * t * br).sum() / (u * br).sum()) if (u * br).sum() > 0 else np.nan,
              f"ref_{pid}": float((t & br).sum() / br.sum()), f"vol_{pid}": float(t.sum() / 1000)})
np.savez_compressed(I / f"casos_{N}.npz", **D); print("OK", I / f"casos_{N}.npz")
