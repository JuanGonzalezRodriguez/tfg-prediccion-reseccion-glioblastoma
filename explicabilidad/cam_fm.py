import json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
import eval_heldout as E
from omegaconf import OmegaConf
from datasets.blosc2io import Blosc2IO
torch.cuda.set_per_process_memory_fraction(0.20)
root, sub, sal, igs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(",")
K = root / "runs" / sub / "checkpoints/final"; dev = torch.device("cuda"); cy = K / "config.yaml"
m = E.build_model(cy, dev); E.load_weights(m, K / "0/best-final.ckpt")
for p in m.parameters(): p.requires_grad_(False)
import models.resenc as MR
fus = "fusion" in str(OmegaConf.load(str(cy)).model._target_); MP = MR
if fus:
    import models.resenc_fusion as MP
orig = MP.masked_avg_pool; est = {}; modo = {"cam": True}
def mp(f, k):
    if modo["cam"]: f = f.detach().requires_grad_(True); est["f"] = f
    return orig(f, k)
MP.masked_avg_pool = mp
def desenfoca(x, s=10.0):
    """Referencia de IG: la propia imagen muy desenfocada (gaussiana σ = 10 vóxeles)."""
    r = int(3 * s); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype); g = torch.exp(-t * t / (2 * s * s)); g /= g.sum()
    n = x.shape[1]
    for ej in range(3):
        fo = [1, 1, 1]; fo[ej] = 2 * r + 1; pa = [0, 0, 0]; pa[ej] = r
        x = torch.nn.functional.conv3d(x, g.view(1, 1, *fo).expand(n, 1, *fo), padding=pa, groups=n)
    return x
def entrada(cfg, cid):
    dr = Path(cfg.data.module.data_root_dir); ch = [int(c) for c in cfg.data.module.channels]
    a = np.asarray(Blosc2IO.load(str(dr / "nnUNetResEncUNetLPlans_3d_fullres" / f"{cid}.b2nd"), mode="r")[0][...])[ch]
    n = len(ch); a = np.concatenate([a, E.carga_mascara(dr / "masks160", cid, a.shape[1:])], 0)
    if fus:
        from datasets._emb_tabular import EmbTabular
        v = EmbTabular(cfg.data.module.fusion_emb).vector(cid, 3, "test"); c = np.zeros((1, *a.shape[1:]), np.float32); c.reshape(-1)[:len(v)] = v; a = np.concatenate([a, c], 0)
    return torch.from_numpy(a)[None].to(dev, torch.float32), n
ids, pr, cam, ig = [], [], {"no_gtr": [], "gtr": []}, {}; cfgs = {}; ent = {}
for cp in (str(cy), sys.argv[5]):
    cfg = OmegaConf.load(cp); t = json.load(open(Path(cfg.data.module.data_root_dir) / "heldout_test.json"))[0]["test"]
    for cid in t:
        ent[cid] = cfg; x, n = entrada(cfg, cid)
        l = m(x)[0]; ids.append(cid); pr.append(float(F.softmax(l, -1)[0]))
        g = torch.autograd.grad(l[0] - l[1], est["f"])[0][0]; a = est["f"][0]   # margen no-GTR − GTR
        c = (g.mean((1, 2, 3))[:, None, None, None] * a).sum(0).detach().cpu().numpy().transpose(2, 1, 0)
        cam["no_gtr"].append(np.maximum(c, 0)); cam["gtr"].append(np.maximum(-c, 0)); est.clear()
print("CAM hecho; pico GB", torch.cuda.max_memory_reserved() / 1e9, flush=True)
modo["cam"] = False; N = 256
try:
    for cid in igs:
        x, n = entrada(ent[cid], cid); s = torch.zeros_like(x[:, :n]); im0 = x[:, :n]; b = desenfoca(im0)
        def f(im):
            l = m(torch.cat([im, x[:, n:]], 1))[0]; return l[0] - l[1]
        for k in range(N):
            xx = (b + (im0 - b) * ((k + .5) / N)).requires_grad_(True); s += torch.autograd.grad(f(xx), xx)[0] / N
        a = (s * (im0 - b))[0]
        with torch.no_grad(): tot = float(f(x[:, :n]) - f(b))
        print("IG", cid, float(a.sum()), "vs", tot, flush=True); ig["ig_" + cid] = a.sum(0).cpu().numpy().transpose(2, 1, 0).astype(np.float32); ig["comp_" + cid] = np.array([float(a.sum()), tot])
except torch.cuda.OutOfMemoryError as e: print("IG no cabe en el tope propio de 19 GB:", str(e)[:120], flush=True)
print("pico GB", torch.cuda.max_memory_reserved() / 1e9, flush=True)
np.savez_compressed(sal, ids=np.array(ids), p=np.array(pr), **{"cam_" + k: np.stack(v) for k, v in cam.items()}, **ig)
