#!/usr/bin/env python3
import os, sys, json
os.environ["GATE_SPACE"] = "sri24"
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "01_custom_models/scripts"), str(R / "01_custom_models")]
import numpy as np, pandas as pd, torch
import bohb_img as B
from src.models.fusion import FusionViT
G = Path(os.environ["GTR_DATA"]).resolve(); OUT = G / "interpretabilidad"; OUT.mkdir(exist_ok=True)
SEL = json.loads((OUT / "pacientes.json").read_text()); dev = torch.device("cuda")
part = B.vb.cargar_particion(B.INTERNA, G / "cv_splits_5fold_444.json"); up = B.G.load_cohort()[0]; up = up[up.ID.isin(part["test"])]
hu = pd.read_csv(G / "huca/tables/sri24_manifest.csv").assign(gtr_label=lambda d: d.gtr_binary)
def desenfoca(x, s=10.0):
    """Referencia de IG: la propia imagen muy desenfocada (gaussiana σ = 10 vóxeles)."""
    r = int(3 * s); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype); g = torch.exp(-t * t / (2 * s * s)); g /= g.sum()
    n = x.shape[1]
    for ej in range(3):
        fo = [1, 1, 1]; fo[ej] = 2 * r + 1; pa = [0, 0, 0]; pa[ej] = r
        x = torch.nn.functional.conv3d(x, g.view(1, 1, *fo).expand(n, 1, *fo), padding=pa, groups=n)
    return x
for n in ("cnn_t1ce", "fusion_vit_t1ce"):
    d = G / "validacion_externa" / n; h = json.loads((d / "hiperparametros.json").read_text()); fus = h["fusion"] is not None
    m, _ = B.build_model(h["arquitectura"], in_channels=1, use_coords=False, model_cfg=h["model_cfg"], device=torch.device("cpu"))
    if fus: m = FusionViT(m, 111, norm_entrada=False)
    m.load_state_dict(torch.load(d / "modelo.pth", map_location="cpu", weights_only=True)); m = m.to(dev).eval()
    for p in m.parameters(): p.requires_grad_(False)
    ems = {"up": B.G._carga_fusion(G / "vuelco/fusion/tabular_crudas_atlas_vuelco.npz", False)["emb"], "hu": B.G._carga_fusion(G / "huca/fase3/tabular_crudas_atlas_huca.npz", False)["emb"]} if fus else {}
    est = {}
    if not fus:
        def gancho(mod, a, o): o = o.requires_grad_(True); est["f"] = o; return o
        orig = m.features; m.features = lambda x: gancho(None, None, orig(x).detach())
    else:
        def pre(mod, a): t = a[0].detach().requires_grad_(True); est["f"] = t; return (t,) + a[1:]
        capa = m.base.transformer.layers[-1].register_forward_pre_hook(pre)
    f_ = lambda x, e: m(x, e) if fus else m(x)
    ids, pr, cams, ig = [], [], {"no_gtr": [], "gtr": []}, {}
    for co, df in (("up", up), ("hu", hu)):
        ds = B.G._loader(df.copy(), "gtr_label", ["t1ce"], "val", False, 1, num_workers=0, aug_policy=B.AUG).dataset
        for i in range(len(ds.df)):
            pid = ds.df.ID[i]; x = ds[i][0][None].to(dev); e = torch.from_numpy(ems[co].vector(pid, 3, "test").copy())[None].to(dev) if fus else None
            z = f_(x, e).reshape(()); ids.append(pid); pr.append(float(1 - torch.sigmoid(z)))
            g = torch.autograd.grad(z, est["f"])[0][0]; a = est["f"][0]
            if fus: g, a = g[1:].T.reshape(-1, 5, 6, 5), a[1:].T.reshape(-1, 5, 6, 5)
            c = (g.mean((1, 2, 3))[:, None, None, None] * a).sum(0)
            cams["gtr"].append(c.clamp(min=0).detach().cpu().numpy()); cams["no_gtr"].append((-c).clamp(min=0).detach().cpu().numpy())
            est.clear()
    P = pd.Series(pr, ids); o = pd.read_csv(d / f"oof_{n}_sri24.csv").set_index("paciente_id").y_prob; q = pd.read_csv(G / f"huca/fase3/pred/{n}.csv").set_index("ID").p_no_gtr
    dm = max((P[o.index] - o).abs().max(), (P[q.index] - q).abs().max()); print(n, "dmax", dm, flush=True); assert dm < 1e-4
    # IG: quitar los detach
    if fus: capa.remove()
    else: m.features = orig
    for pid in SEL.values():
        co, df = ("hu", hu) if pid.startswith("HUCA") else ("up", up)
        x = B.G._loader(df[df.ID == pid].copy(), "gtr_label", ["t1ce"], "val", False, 1, num_workers=0, aug_policy=B.AUG).dataset[0][0][None].to(dev)
        e = torch.from_numpy(ems[co].vector(pid, 3, "test").copy())[None].to(dev) if fus else None; s = torch.zeros_like(x); K = 64; b = desenfoca(x)
        for k in range(K):
            xx = (b + (x - b) * ((k + .5) / K)).requires_grad_(True); s += torch.autograd.grad(-f_(xx, e).sum(), xx)[0] / K
        a = (s * (x - b))[0]; tot = float(-f_(x, e).sum() + f_(b, e).sum()); print("  IG", pid, "completitud", float(a.sum()), "vs", tot, flush=True)
        ig["ig_" + pid] = a.sum(0).cpu().numpy().astype(np.float32); ig["comp_" + pid] = np.array([float(a.sum()), tot])
    np.savez_compressed(OUT / f"cam_{n}.npz", ids=np.array(ids), p=np.array(pr), **{"cam_" + k: np.stack(v) for k, v in cams.items()}, **ig)
