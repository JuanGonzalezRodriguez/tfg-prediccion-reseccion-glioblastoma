#!/usr/bin/env python3
"""GATE de validación del pipeline de imagen (controles positivos/negativo)."""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.optim as optim

from src.utils import seed_everything, get_device, ensure_dir, save_json
from src.data.manifest import load_valid_manifest
from src.data.splits import load_folds, build_fold_dataframes
from src.data.dataloader import create_brats_dataloader
from src.models.registry import build_model
from src.losses import build_criterion
from src.engine import train_model, evaluate

GTR_DATA = Path(os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort"))
SPLITS = GTR_DATA / "cv_splits_5fold_444.json"
GATE_SPACE = os.environ.get("GATE_SPACE", "cls")
if GATE_SPACE == "cls":
    COHORT_CSV = GTR_DATA / "hucalike/tables/cls_manifest.csv"
    OUT = GTR_DATA / "outputs/gate_cls"
    RESULTS = GTR_DATA / "hucalike/results/gate_cls"
elif GATE_SPACE == "sri24":
    COHORT_CSV = GTR_DATA / "hucalike/tables/sri24_manifest.csv"
    OUT = GTR_DATA / "outputs/gate_sri24"
    RESULTS = GTR_DATA / "hucalike/results/gate_sri24"
elif GATE_SPACE == "upenn":
    COHORT_CSV = GTR_DATA / "hucalike/tables/cohort_final.csv"
    OUT = GTR_DATA / "outputs/gate"
    RESULTS = GTR_DATA / "hucalike/results"
else:
    raise SystemExit(f"GATE_SPACE={GATE_SPACE!r}: usa 'cls', 'sri24' o 'upenn'")
LABELS_CACHE = RESULTS / "gate_labels.csv"
N_COHORT = 444
TARGET_SHAPE = (128, 128, 128)
SEED = 42
RUN_SEED = SEED
FUSION = None
LR_FUSION = 1e-3
REQ_PATHS = ["t1ce_path", "flair_path", "mask_path"]


def _laterality(mask_path, t1ce_path):
    """Lado del centroide del WT relativo al centroide cerebral, en COORDENADAS"""
    m = nib.load(mask_path); mask = m.get_fdata() > 0; aff = m.affine
    if mask.sum() == 0: return None
    tvox = np.argwhere(mask).mean(0)
    tworld = aff @ np.array([*tvox, 1.0])
    img = nib.load(t1ce_path).get_fdata()
    bvox = np.argwhere(img > 0).mean(0)
    bworld = aff @ np.array([*bvox, 1.0])
    return int(tworld[0] > bworld[0])   # eje x mundo = lateralidad

def _wt_volume(mask_path):
    return int((nib.load(mask_path).get_fdata() > 0).sum())

def compute_labels(df):
    rows = []
    for _, r in df.iterrows():
        lat = _laterality(r["mask_path"], r["t1ce_path"])
        vol = _wt_volume(r["mask_path"])
        sex = 1 if str(r.get("Gender", "")).strip().upper().startswith("M") else 0
        gtr = 1 if str(r["GTR_over90percent"]).strip().upper() == "Y" else 0
        rows.append(dict(ID=r["ID"], lat_label=lat, wt_vol=vol, sex_label=sex, gtr_label=gtr))
    out = pd.DataFrame(rows)
    med = out["wt_vol"].median()
    out["vol_label"] = (out["wt_vol"] > med).astype(int)
    rng = np.random.default_rng(SEED)
    out["gtr_shuffled"] = rng.permutation(out["gtr_label"].values)
    out.attrs["vol_median"] = med
    ensure_dir(RESULTS); out.to_csv(LABELS_CACHE, index=False)
    return out, med

def load_cohort(logger=None):
    df = load_valid_manifest(COHORT_CSV, required_path_columns=REQ_PATHS, logger=logger)
    if "cls_ready" in df.columns:
        df = df[df["cls_ready"] == 1].reset_index(drop=True)
    if len(df) != N_COHORT and os.environ.get("GATE_ALLOW_PARTIAL") != "1":
        raise SystemExit(f"[gate] {COHORT_CSV.name}: {len(df)} pacientes con imágenes, "
                         f"no {N_COHORT}. ¿Falta la tirada de cls_input? "
                         f"(GATE_ALLOW_PARTIAL=1 solo para pruebas)")
    lab = pd.read_csv(LABELS_CACHE) if LABELS_CACHE.exists() else None
    if lab is not None and set(df["ID"]) <= set(lab["ID"]):
        med = lab["wt_vol"].median()
    else:
        lab, med = compute_labels(df)
    df = df.merge(lab, on="ID", how="inner")
    return df, med


# runner compartido
POOLS = ("avg", "max", "gem", "masked_avg")


def _loader(df, target_col, modalities, phase, is_train, batch_size, num_workers=8,
            return_mask=False, aug_policy="legacy"):
    return create_brats_dataloader(
        df=df, phase=phase, modalities=modalities, target_shape=TARGET_SHAPE,
        tumor_region="whole_tumor", batch_size=batch_size, num_workers=num_workers,
        is_train=is_train, target_column=target_col, return_mask=return_mask,
        aug_policy=aug_policy)

def _carga_fusion(path, barajado):
    """EmbTabular (02_foundation_model/datasets/_emb_tabular.py): UNA implementación"""
    import importlib.util, hashlib
    f = ROOT.parent / "02_foundation_model/datasets/_emb_tabular.py"
    spec = importlib.util.spec_from_file_location("_emb_tabular", f)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    return dict(emb=mod.EmbTabular(path, barajado=barajado), path=str(path),
                barajado=bool(barajado), sha16=sha, lr=LR_FUSION)


class _ConEmbedding(torch.utils.data.Dataset):
    """Envuelve el BraTSDataset de D: el 2.º elemento (el centroide, que la fusión no"""
    def __init__(self, base, emb, fold, rol):
        self.base, self.emb, self.fold, self.rol = base, emb, fold, rol
        self.ids = base.df["ID"].tolist()
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        s = self.base[i]
        v = torch.from_numpy(self.emb.vector(self.ids[i], self.fold, self.rol).copy())
        return (s[0], v) + tuple(s[2:])


def _con_embedding(loader, fold, rol):
    from torch.utils.data import DataLoader
    return DataLoader(_ConEmbedding(loader.dataset, FUSION["emb"], fold, rol),
                      batch_size=loader.batch_size, shuffle=(rol == "train"),
                      num_workers=loader.num_workers)


def _build_fusion(arch, in_channels, pool, device):
    from src.models.fusion import FusionCNN
    if arch != "simple3dcnn":
        raise SystemExit(f"[gate] la fusión del Bloque E es para la CNN (no {arch})")
    base, _ = build_model(arch, in_channels=in_channels, use_coords=False,
                          model_cfg={"pool_mode": pool}, device=torch.device("cpu"), logger=None)
    return FusionCNN(base, FUSION["emb"].dim, norm_entrada=True).to(device)


def _write_predictions(path, ids, fold, y_true, y_prob, split):
    y_pred = (np.array(y_prob) > 0.5).astype(int)
    pd.DataFrame(dict(ID=ids, fold=fold, y_true=y_true, y_prob=y_prob,
                      y_pred=y_pred, split=split)).to_csv(path, index=False)

def run_experiment(exp, df, target_col, train_ids, val_ids, test_ids, *, device,
                   modalities=("t1ce",), use_coords=False, pos_weight=None,
                   epochs=30, patience=12, lr=5e-5, batch_size=4, aug=True,
                   eval_on_train=False, fold="fold_0", pool="avg", arch="simple3dcnn",
                   logger=None):
    seed_everything(RUN_SEED)
    outdir = ensure_dir(OUT / exp / fold)
    rj = outdir / "results.json"
    if rj.exists() and (outdir / f"predictions_{exp}_{fold}.csv").exists() \
            and os.environ.get("GATE_FORCE") != "1":
        r = json.load(open(rj))
        print(f"  [{exp}/{fold}] SKIP: ya hecho ({rj})")
        return {**r["metrics"], "val_auroc": r["val_metrics"]["auroc"]}
    n_smoke = int(os.environ.get("GATE_SMOKE_TRAIN", "0") or 0)
    if n_smoke:
        train_ids, val_ids = list(train_ids)[:n_smoke], list(val_ids)[:max(12, n_smoke)]
        print(f"  [{exp}/{fold}] SMOKE: train={len(train_ids)} val={len(val_ids)} (NO es un resultado)")
    sub = lambda ids: df[df["ID"].isin(ids)].copy()
    train_df, val_df, test_df = sub(train_ids), sub(val_ids), sub(test_ids)
    for d, s in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        d["split"] = s
    tr_phase = "train" if aug else "val"
    need_mask = (pool == "masked_avg")   # solo este pooling necesita la máscara
    train_loader = _loader(train_df, target_col, list(modalities), tr_phase, True, batch_size,
                           return_mask=need_mask)
    val_loader = _loader(val_df, target_col, list(modalities), "val", False, batch_size,
                         return_mask=need_mask)
    eval_df = train_df if eval_on_train else test_df
    eval_loader = _loader(eval_df, target_col, list(modalities), "val", False, batch_size,
                          return_mask=need_mask)

    if FUSION is not None:
        k = int(str(fold).split("_")[-1])
        train_loader = _con_embedding(train_loader, k, "train")
        val_loader = _con_embedding(val_loader, k, "val")
        eval_loader = _con_embedding(eval_loader, k, "train" if eval_on_train else "test")
        model, uses_coords = _build_fusion(arch, len(modalities), pool, device), True
        fus = {id(p) for p in model.params_fusion()}
        resto = [p for p in model.parameters() if p.requires_grad and id(p) not in fus]
        criterion = build_criterion("bce", pos_weight=pos_weight, device=device)
        optimizer = optim.Adam([{"params": resto, "lr": lr},
                                {"params": model.params_fusion(), "lr": FUSION["lr"]}], lr=lr)
    else:
        model, uses_coords = build_model(arch, in_channels=len(modalities),
                                         use_coords=use_coords,
                                         model_cfg={} if arch == "vit3d" else {"pool_mode": pool},
                                         device=device, logger=logger)
        criterion = build_criterion("bce", pos_weight=pos_weight, device=device)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    history = train_model(model, train_loader, val_loader, criterion, optimizer, device,
                          uses_coords, num_epochs=epochs, patience=patience,
                          ckpt_path=outdir / "best.pth", select_by="val_auc", logger=logger)
    res = evaluate(model, eval_loader, device, uses_coords, criterion=criterion, desc=exp, logger=logger)
    ids = eval_df["ID"].tolist(); split = eval_df["split"].iloc[0] if len(eval_df) else "test"
    _write_predictions(outdir / f"predictions_{exp}_{fold}.csv", ids, fold,
                       res["labels"], res["probs"], split)
    val_res = evaluate(model, val_loader, device, uses_coords, criterion=criterion,
                       desc=f"{exp}[val]", logger=logger)
    n_fb = int(getattr(getattr(model, "global_pool", None), "n_fallback", 0))
    if n_fb:
        print(f"  [{exp}] masked_avg cayó a avg (máscara vacía en el grid) {n_fb} veces")
    save_json({"exp": exp, "fold": fold, "target": target_col, "use_coords": uses_coords,
               "smoke_train": n_smoke or None,
               "pool": pool, "arch": arch, "pos_weight": pos_weight, "aug": aug,
               "seed": RUN_SEED, "modalities": list(modalities), "space": GATE_SPACE,
               "epochs": epochs, "lr": lr, "masked_avg_fallbacks": n_fb,
               "fusion": None if FUSION is None else {k: v for k, v in FUSION.items() if k != "emb"},
               "history": history, "metrics": res["metrics"], "conf_matrix": res["conf_matrix"],
               "val_metrics": val_res["metrics"]},
              outdir / "results.json")
    return {**res["metrics"], "val_auroc": val_res["metrics"]["auroc"]}


def cmd_labels(args):
    df = load_valid_manifest(COHORT_CSV, required_path_columns=REQ_PATHS)
    lab, med = compute_labels(df)
    print(f"[labels] n={len(lab)}  mediana WT={med:.0f} vox")
    for c in ["lat_label", "vol_label", "sex_label", "gtr_label", "gtr_shuffled"]:
        vc = lab[c].value_counts().to_dict()
        print(f"  {c}: {vc}  balance={min(vc.values())/max(sum(vc.values()),1):.2f}")
    n_none = lab["lat_label"].isna().sum()
    if n_none: print(f"  lateralidad None (máscara vacía): {n_none}")
    print(f"  cache -> {LABELS_CACHE}")

def cmd_overfit(args):
    device = get_device(); print(f"device={device}")
    df, _ = load_cohort()
    pos = df[df.gtr_label == 1]["ID"].tolist()[:10]
    neg = df[df.gtr_label == 0]["ID"].tolist()[:10]
    ids20 = pos + neg
    print(f"[overfit] 20 pacientes (10 GTR-Y + 10 GTR-N), use_coords=False, pool={args.pool}, "
          f"sin aug, sin early stop, lr=1e-3, {args.epochs} épocas, eval sobre LOS MISMOS 20")
    m = run_experiment(f"overfit20_{args.pool}", df, "gtr_label", ids20, ids20, ids20, device=device,
                       use_coords=False, pos_weight=None, epochs=args.epochs, patience=0,
                       lr=1e-3, batch_size=4, aug=False, eval_on_train=True, fold="overfit", pool=args.pool)
    acc = m["accuracy"]
    print(f"\n[overfit] accuracy de ENTRENAMIENTO (sobre los 20) = {acc:.3f}  AUROC={m['auroc']:.3f}")
    verdict = "BUCLE OK (>0.95) — sigue con el resto" if acc > 0.95 else \
              "BUG en el bucle/normalización/emparejamiento — PARA (diagnostica con FASE 5)"
    print(f"[overfit] VEREDICTO: {verdict}")
    return 0 if acc > 0.95 else 1


def cmd_diagnose(args):
    """FASE 5 D1-D3 sobre los 20 del overfit: alineamiento, estadísticas de batch,"""
    device = get_device(); df, _ = load_cohort()
    pos = df[df.gtr_label == 1]["ID"].tolist()[:10]
    neg = df[df.gtr_label == 0]["ID"].tolist()[:10]
    ids20 = pos + neg
    df20 = df[df["ID"].isin(ids20)].copy().reset_index(drop=True)
    order_ids = df20["ID"].tolist(); order_lab = df20["gtr_label"].tolist()
    loader = _loader(df20, "gtr_label", ["t1ce"], "val", False, batch_size=4, num_workers=2)

    print("=== D1/D2: estadísticas por muestra + alineamiento (orden preservado, shuffle=False) ===")
    imgs_flat = []; got_labels = []; k = 0
    for images, coords, y in loader:
        for b in range(images.size(0)):
            v = images[b]
            print(f"  {order_ids[k]}: shape={tuple(v.shape)} min={v.min():.2f} max={v.max():.2f} "
                  f"mean={v.mean():.3f} std={v.std():.3f} NaN={bool(torch.isnan(v).any())} "
                  f"label_loader={int(y[b])} label_df={order_lab[k]} "
                  f"{'OK' if int(y[b])==order_lab[k] else 'DESALINEADO'}")
            imgs_flat.append(v.flatten()[::5000].cpu().numpy()); k += 1
        got_labels.extend([int(t) for t in y])
    imgs_flat = np.array(imgs_flat)
    # ¿son distintas las imágenes entre pacientes?
    corr = np.corrcoef(imgs_flat)
    off = corr[~np.eye(len(corr), dtype=bool)]
    print(f"  correlación imagen-imagen entre pacientes: media={off.mean():.3f} max={off.max():.3f} "
          f"(si ~1.0 -> imágenes casi idénticas)")

    print("\n=== varianza de FEATURES y SALIDA entre pacientes (modelo sin entrenar) ===")
    model, _ = build_model("simple3dcnn", 1, use_coords=False, device=device)
    model.eval()
    feats = []; outs = []
    with torch.no_grad():
        for images, coords, y in loader:
            images = images.to(device)
            # replica el forward hasta el pooling para inspeccionar features
            x = model.pool1(model.relu1(model.bn1(model.conv1(images))))
            x = model.pool2(model.relu2(model.bn2(model.conv2(x))))
            x = model.pool3(model.relu3(model.bn3(model.conv3(x))))
            x = model.pool4(model.relu4(model.bn4(model.conv4(x))))
            x = torch.flatten(model.global_pool(x), 1)
            feats.append(x.cpu().numpy())
            outs.extend(model.fc(x).view(-1).cpu().tolist())
    feats = np.concatenate(feats, 0)
    print(f"  features 128-dim: forma={feats.shape}")
    print(f"  std de cada feature ENTRE pacientes: media={feats.std(0).mean():.4f} "
          f"max={feats.std(0).max():.4f} (si ~0 -> el pooling colapsó la señal)")
    print(f"  std de la SALIDA (logit) entre pacientes: {np.std(outs):.4f} "
          f"(si ~0 -> salida constante, no puede aprender)")

    print("\n=== D3: flujo de gradiente (10 pasos, lr=1e-3) ===")
    model.train()
    crit = build_criterion("bce", pos_weight=None, device=device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    for step in range(10):
        for images, coords, y in loader:
            images = images.to(device); y = y.to(device).float().view(-1)
            opt.zero_grad(); out = model(images).view(-1)
            loss = crit(out, y); loss.backward()
            gnorm = sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None) ** 0.5
            opt.step()
        print(f"  paso {step}: loss={loss.item():.4f} grad_norm={gnorm:.4f}")
    return 0


def cmd_diagcls(args):
    import inspect, yaml
    from src.data import preprocessing as PP
    df, _ = load_cohort()
    sub = df.sample(n=args.n, random_state=SEED).reset_index(drop=True)
    mods = list(args.modalities)
    loader = _loader(sub, "lat_label", mods, "val", False, batch_size=2, num_workers=2,
                     return_mask=True)
    malos = []
    print(f"=== 1-2. {args.n} pacientes [{GATE_SPACE}] canales {mods} ===")
    k = 0
    for images, coords, y, mask in loader:
        for b in range(images.size(0)):
            pid = sub.loc[k, "ID"]; lab_df = int(sub.loc[k, "lat_label"]); v = images[b]
            m = mask[b].bool()
            brain = torch.from_numpy(nib.load(sub.loc[k, "brainmask_path"]).get_fdata() > 0) \
                if "brainmask_path" in sub.columns else v[0] != 0
            tx = torch.nonzero(m)[:, 0].float().mean().item()
            bx = torch.nonzero(brain)[:, 0].float().mean().item()
            lado = int(tx > bx)   # eje 0 crece hacia R (RAS)
            fin = bool(torch.isfinite(v).all())
            fondo = float(v[:, ~brain].abs().max()) if (~brain).any() else 0.0
            st = " ".join(f"{c}:[{v[i].min():.1f},{v[i].max():.1f}] μ{v[i][brain].mean():+.2f} σ{v[i][brain].std():.2f}"
                          for i, c in enumerate(mods))
            ok = (int(y[b]) == lab_df) and (lado == lab_df) and fin
            print(f"  {'OK ' if ok else 'MAL'} {pid} y_loader={int(y[b])} y_df={lab_df} "
                  f"lado_tensor={lado} finito={fin} |fondo|max={fondo:.1e}  {st}")
            if not ok: malos.append(pid)
            k += 1

    print("\n=== 3. flip L-R ===")
    np.random.seed(SEED)
    vol = np.zeros((1, 64, 64, 64), np.float32); vol[:, :32, :32, :32] = 1.0
    flips = 0
    for _ in range(2000):
        a = PP.apply_spatial_augmentations2(vol, prob=1.0)[0]
        c = [np.nonzero(a)[ax].mean() for ax in range(3)]
        flips += int(any(ci > 32 for ci in c))
    src = inspect.getsource(PP.apply_spatial_augmentations2)
    usa = "apply_spatial_augmentations2" in inspect.getsource(
        __import__("src.data.dataset", fromlist=["x"]))
    print(f"  CNN/ViT: dataset usa apply_spatial_augmentations2={usa}; "
          f"np.flip en su código={'np.flip(' in src.split('"""')[-1]}; "
          f"sorteos idénticos a un espejo: {flips}/2000")
    fm_ok = True
    cfgdir = ROOT.parent / "02_foundation_model/cli_configs/data"
    for f in sorted(list(cfgdir.glob("gtr_cls_*.yaml")) + list(cfgdir.glob("gtr_sri24_*.yaml"))):
        ma = yaml.safe_load(open(f))["data"]["module"]["train_transforms"]["mirror_axes"]
        fm_ok &= 2 not in ma
        print(f"  FM {f.name}: mirror_axes={ma} -> {'sin L-R' if 2 not in ma else 'INCLUYE L-R'}")
    flip_ok = usa and flips == 0 and fm_ok
    print(f"\n[diagcls] alineamiento: {args.n - len(malos)}/{args.n} OK {malos or ''} | "
          f"flip L-R desactivado en las 3: {flip_ok}")
    return 0 if (not malos and flip_ok) else 1


# FASES 2-4: controles positivos, control negativo y GTR real
NIVELES = {
    "lat": ("lat_label", 0.95),
    "vol": ("vol_label", 0.85),
    "sex": ("sex_label", 0.75),
    "neg": ("gtr_shuffled", None),
    "gtr": ("gtr_label", None),
}

FUGA_MASCARA = {"lat", "vol"}


def _folds(df):
    fj = json.load(open(SPLITS))["folds"]
    have = set(df["ID"])
    return {k: {p: [i for i in v[p] if i in have] for p in ("train", "val", "test")}
            for k, v in fj.items()}


def exp_name(level, pool, modalities=("t1ce",), arch="simple3dcnn", tag=""):
    """Nombre del experimento = su directorio en OUT. ÚNICA fuente del nombre: la usan"""
    mtag = "" if tuple(modalities) == ("t1ce",) else "_" + "".join(m[0] for m in modalities)
    atag = "" if arch == "simple3dcnn" else f"_{arch}"   # el histórico (CNN) no cambia de nombre
    stag = "" if RUN_SEED == SEED else f"_s{RUN_SEED}"   # D-SEM; 42 conserva el nombre histórico
    ftag = "" if FUSION is None else ("_fusbar" if FUSION["barajado"] else "_fus")
    return f"{level}_{pool}{mtag}{atag}{ftag}{tag}{stag}"


def _run_level(df, folds, level, pool, folds_to_run, *, device, epochs, lr,
               pos_weight=None, arch="simple3dcnn", tag="", modalities=("t1ce",)):
    """Corre un nivel del gate con un pooling, sobre los folds indicados."""
    col, _ = NIVELES[level]
    mtag = "" if tuple(modalities) == ("t1ce",) else "_" + "".join(m[0] for m in modalities)
    exp = exp_name(level, pool, modalities, arch, tag)
    te_probs, te_true, va = [], [], []
    for k in folds_to_run:
        f = folds[f"fold_{k}"]
        m = run_experiment(exp, df, col, f["train"], f["val"], f["test"], device=device,
                           modalities=tuple(modalities),
                           use_coords=False, pos_weight=pos_weight, epochs=epochs,
                           patience=12, lr=lr, batch_size=4, aug=True,
                           fold=f"fold_{k}", pool=pool, arch=arch)
        p = pd.read_csv(OUT / exp / f"fold_{k}" / f"predictions_{exp}_fold_{k}.csv")
        te_probs += p["y_prob"].tolist(); te_true += p["y_true"].tolist()
        va.append(m["val_auroc"])
    from sklearn.metrics import roc_auc_score
    auc_test = float(roc_auc_score(te_true, te_probs)) if len(set(te_true)) > 1 else float("nan")
    return dict(level=level, pool=pool, modalities="+".join(modalities), exp=exp,
                n_folds=len(folds_to_run), auroc_test=auc_test,
                auroc_val=float(np.nanmean(va)), n=len(te_true))


def _print_row(r, umbral=None):
    v = ""
    if r.get("leaky"):
        v = "NO PUNTÚA (fuga por la máscara)"
    elif umbral is not None:
        v = "PASA" if r["auroc_test"] > umbral else "NO pasa"
    print(f"    {r['pool']:11s} Val/AUROC={r['auroc_val']:.3f}  Test/AUROC={r['auroc_test']:.3f} "
          f"(n={r['n']}, folds={r['n_folds']})  {v}")


def cmd_positive(args):
    """FASE 2 — D1/D2: controles positivos. lat con los 4 pooling; vol/sex solo"""
    device = get_device(); df, _ = load_cohort(); folds = _folds(df)
    fr = list(range(args.folds))
    arch = args.arch; mods = tuple(args.modalities)
    pools = ["cls"] if arch == "vit3d" else list(args.pools)
    kw = dict(device=device, epochs=args.epochs, lr=args.lr, arch=arch, modalities=mods)
    out = []
    print(f"\n=== D1 LATERALIDAD x {pools} [{arch}, {'+'.join(mods)}, {GATE_SPACE}] "
          f"({len(fr)} fold(s), umbral 0.95) ===")
    print(f"    use_coords=False (crítico: la coord. x del centroide ES la etiqueta)")
    for p in (pools if "lat" in args.levels else []):
        r = _run_level(df, folds, "lat", p, fr, **kw)
        r["leaky"] = p == "masked_avg"   # ver FUGA_MASCARA
        r["arch"] = arch
        out.append(r); _print_row(r, 0.95)
    puntuables = [r for r in out if not r["leaky"]]
    pasan = [r["pool"] for r in puntuables if r["auroc_test"] > 0.95]
    if "lat" in args.levels:
        print(f"\n  pooling que PASAN D1 (>0.95, excluido masked_avg por fuga): {pasan or 'NINGUNO'}")
    else:
        pasan = [p for p in pools if p != "masked_avg"]
    if not pasan:
        # sin ninguno por encima del umbral, se sigue con el mejor por Val/AUROC
        pasan = [max(puntuables, key=lambda r: r["auroc_val"])["pool"]]
        print(f"  ninguno supera 0.95; sigo D2 con el mejor por Val/AUROC: {pasan}")
    for level, umbral in (("vol", 0.85), ("sex", 0.75)):
        if level not in args.levels: continue
        print(f"\n=== D2 {level.upper()} (umbral {umbral}) ===")
        extra = ["masked_avg"] if (level not in FUGA_MASCARA and "masked_avg" in pools) else []
        lista = list(dict.fromkeys(list(pasan) + extra))
        for p in lista:
            r = _run_level(df, folds, level, p, fr, **kw)
            r["leaky"] = (level in FUGA_MASCARA and p == "masked_avg")
            r["arch"] = arch
            out.append(r); _print_row(r, umbral)
    ensure_dir(RESULTS)
    sfx = "" if (arch == "simple3dcnn" and mods == ("t1ce",)) else f"_{arch}_{'+'.join(mods)}"
    dst = RESULTS / f"gate_positive{sfx}.csv"
    pd.DataFrame(out).to_csv(dst, index=False)
    print(f"\n  -> {dst}")
    return 0


def cmd_negative(args):
    """FASE 3 — D3: control NEGATIVO con las etiquetas GTR barajadas."""
    if args.plan:
        arch = getattr(args, "arch", "simple3dcnn")
        return _plan_rows(args, "neg", "cls" if arch == "vit3d" else args.pool, arch, [(None, "")])
    device = get_device(); df, _ = load_cohort(); folds = _folds(df)
    fr = list(range(args.folds))
    solo = getattr(args, "only_fold", None)
    if solo:
        fr = [k for k in solo if 0 <= k < args.folds]
    print(f"\n=== D3 CONTROL NEGATIVO (GTR barajado, semilla {SEED}; entrenamiento semilla {RUN_SEED}), pool={args.pool} ===")
    mods = tuple(getattr(args, "modalities", ["t1ce"]))
    arch = getattr(args, "arch", "simple3dcnn")
    pool = "cls" if arch == "vit3d" else args.pool
    r = _run_level(df, folds, "neg", pool, fr, device=device, epochs=args.epochs,
                   lr=args.lr, modalities=mods, arch=arch)
    if solo:
        print(f"    folds {fr}: AUROC test={r['auroc_test']:.3f} (parcial; sin veredicto)")
        return 0
    lo, hi = _boot_ci_from_preds(r["exp"], fr)
    print(f"    AUROC test={r['auroc_test']:.3f}  IC95=[{lo:.3f}, {hi:.3f}]")
    ok = lo <= 0.5 <= hi
    print(f"    VEREDICTO: {'OK (el IC contiene 0.5)' if ok else 'FUGA o evaluación rota'}")
    ensure_dir(RESULTS)
    sfx = "" if (arch == "simple3dcnn" and mods == ("t1ce",)) else f"_{arch}_{'+'.join(mods)}"
    pd.DataFrame([{**r, "arch": arch, "ci_lo": lo, "ci_hi": hi, "ok": ok}]).to_csv(
        RESULTS / f"gate_negative{sfx}.csv", index=False)
    return 0


def _boot_ci_from_preds(exp, folds_to_run, n=2000):
    from sklearn.metrics import roc_auc_score
    y, p = [], []
    for k in folds_to_run:
        d = pd.read_csv(OUT / exp / f"fold_{k}" / f"predictions_{exp}_fold_{k}.csv")
        y += d["y_true"].tolist(); p += d["y_prob"].tolist()
    y = np.array(y); p = np.array(p); rng = np.random.default_rng(SEED); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) > 1:
            out.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _plan_rows(args, level, pool, arch, pws):
    """--plan: lista (y con --build construye) lo que se entrenaria, SIN cargar la"""
    mods = tuple(args.modalities)
    fr = list(range(args.folds))
    if getattr(args, "only_fold", None):
        fr = [k for k in args.only_fold if 0 <= k < args.folds]
    for pw, tag in pws:
        exp = exp_name(level, pool, mods, arch, tag)
        fpw = fr if pw is None else fr[:1]
        for k in fpw:
            d = OUT / exp / f"fold_{k}"
            hecho = (d / "results.json").exists() and (d / f"predictions_{exp}_fold_{k}.csv").exists()
            print("\t".join(["PLAN", GATE_SPACE, exp, f"fold_{k}", arch, pool, "+".join(mods),
                             str(pw), str(RUN_SEED), "HECHO" if hecho else "PENDIENTE"]))
    if args.build and FUSION is not None:
        model, uses_coords = _build_fusion(arch, len(mods), pool, torch.device("cpu")), True
    elif args.build:
        model, uses_coords = build_model(arch, in_channels=len(mods), use_coords=False,
                                         model_cfg={} if arch == "vit3d" else {"pool_mode": pool},
                                         device=torch.device("cpu"), logger=None)
    if args.build:
        n = sum(p.numel() for p in model.parameters())
        print(f"BUILD\t{arch}\t{type(model).__module__}.{type(model).__name__}\t"
              f"in_channels={len(mods)}\tparams={n}\tuses_coords={uses_coords}")
    return 0


def _plan_gtr(args, arch, pws):
    if not args.pool:
        raise SystemExit("[gate] --plan exige --pool (o --arch vit3d): el cribado de "
                         "pooling elige por Val/AUROC y no se puede planificar")
    return _plan_rows(args, "gtr", args.pool, arch, pws)


def cmd_gtr(args):
    """FASE 4 — D4: GTR real. Cribado de los 4 pooling por Val/AUROC y, con el"""
    arch = args.arch
    if arch == "vit3d":
        args.pool = "cls"
    pws = ((None, "_pwnull"),) if args.solo_pwnull else ((None, "_pwnull"), (0.55, "_pw055"))
    if args.plan:
        return _plan_gtr(args, arch, pws)
    device = get_device(); df, _ = load_cohort(); folds = _folds(df)
    out = []
    if args.pool:
        pools, screen = [args.pool], list(range(args.folds))
        if args.only_fold:
            screen = [k for k in args.only_fold if 0 <= k < args.folds]
    else:
        print(f"\n=== D4a CRIBADO GTR x {len(POOLS)} pooling ({args.screen_folds} fold) "
              f"— selección por Val/AUROC, NUNCA por test ===")
        for p in POOLS:
            r = _run_level(df, folds, "gtr", p, list(range(args.screen_folds)),
                           device=device, epochs=args.epochs, lr=args.lr,
                           modalities=tuple(args.modalities), arch=arch)
            out.append(r); _print_row(r)
        best = max(out, key=lambda r: r["auroc_val"])
        print(f"\n  GANADOR por Val/AUROC: {best['pool']} (val={best['auroc_val']:.3f})")
        pools, screen = [best["pool"]], list(range(args.folds))
    print(f"\n=== D4b GTR real, pool={pools[0]}, arch={arch}, {len(screen)} folds, "
          f"pos_weight {'null' if args.solo_pwnull else 'null vs 0.55'} ===")
    for pw, tag in pws:
        fpw = screen if pw is None else screen[:1]
        r = _run_level(df, folds, "gtr", pools[0], fpw, device=device, epochs=args.epochs,
                       lr=args.lr, pos_weight=pw, tag=tag,
                       modalities=tuple(args.modalities), arch=arch)
        acc = json.load(open(OUT / r["exp"] / f"fold_{screen[0]}" / "results.json"))["metrics"]
        r["pos_weight"] = pw; r["accuracy_fold0"] = acc["accuracy"]
        r["baseline_fold0"] = acc["majority_baseline_acc"]
        out.append(r)
        print(f"    pos_weight={str(pw):5s} Test/AUROC={r['auroc_test']:.3f}  "
              f"acc(fold0)={acc['accuracy']:.3f} vs baseline {acc['majority_baseline_acc']:.3f}")
    if args.only_fold:
        print(f"    folds {screen}: AUROC test={out[-1]['auroc_test']:.3f} (parcial)")
        return 0
    mtag = "" if tuple(args.modalities) == ("t1ce",) else "_" + "".join(m[0] for m in args.modalities)
    atag = "" if arch == "simple3dcnn" else f"_{arch}"
    stag = "" if RUN_SEED == SEED else f"_s{RUN_SEED}"
    dst = RESULTS / f"gate_gtr{mtag}{atag}{stag}.csv"
    pd.DataFrame(out).to_csv(dst, index=False)
    print(f"\n  -> {dst}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    o = sub.add_parser("overfit"); o.add_argument("--epochs", type=int, default=200)
    o.add_argument("--pool", choices=POOLS, default="avg")
    sub.add_parser("diagnose")
    dc = sub.add_parser("diagcls"); dc.add_argument("--n", type=int, default=10)
    dc.add_argument("--modalities", nargs="+", default=["t1ce", "flair", "t1", "t2"])
    for name in ("positive", "negative", "gtr"):
        s = sub.add_parser(name)
        s.add_argument("--folds", type=int, default=1)
        s.add_argument("--epochs", type=int, default=30)
        s.add_argument("--lr", type=float, default=5e-5)
        s.add_argument("--arch", default="simple3dcnn", choices=["simple3dcnn", "vit3d"],
                       help="vit3d corre SIN coords (C.3a) y sin pooling (token CLS)")
        s.add_argument("--seed", type=int, default=SEED,
                       help="semilla del ENTRENAMIENTO (D-SEM). != 42 añade _s<seed> al "
                            "experimento. No cambia el barajado del control (SEED=42)")
        s.add_argument("--plan", action="store_true",
                       help="lista lo que se entrenaria (TSV) y sale; no entrena ni escribe")
        s.add_argument("--build", action="store_true",
                       help="con --plan: construye el modelo en CPU e imprime su clase")
        if name == "positive":
            s.add_argument("--pools", nargs="+", default=list(POOLS), choices=POOLS)
            s.add_argument("--levels", nargs="+", default=["lat", "vol", "sex"],
                           choices=["lat", "vol", "sex"])
            s.add_argument("--modalities", nargs="+", default=["t1ce"],
                           choices=["t1ce", "flair", "t1", "t2"])
        if name in ("negative", "gtr"):
            s.add_argument("--pool", choices=POOLS, default=None if name == "gtr" else "max")
            s.add_argument("--modalities", nargs="+", default=["t1ce"],
                           choices=["t1ce", "flair", "t1", "t2"],
                           help="secuencias de entrada (canales). El gate historico "
                                "corrio SOLO t1ce; el Bloque 8 anade 't1ce flair'.")
        if name in ("negative", "gtr"):
            s.add_argument("--only-fold", type=int, nargs="+", default=None,
                           help="entrena solo estos folds (de 0 a --folds-1)")
        if name == "gtr":
            s.add_argument("--screen-folds", type=int, default=1)
            s.add_argument("--fusion-emb", default=None,
                           help="Bloque E: .npz del embedding TabPFN por (paciente, fold) "
                                "(modelado7/tabpfn_embeddings.py). Activa la fusión FiLM")
            s.add_argument("--fusion-barajado", action="store_true",
                           help="Bloque E: control con el embedding BARAJADO entre pacientes "
                                "(dentro de fold y rol, semilla 42)")
            s.add_argument("--solo-pwnull", action="store_true",
                           help="Bloque D: NO corre la rama pos_weight=0.55; "
                                "sin el flag, cada config entrena un fold de mas")
    args = ap.parse_args()
    global RUN_SEED
    RUN_SEED = getattr(args, "seed", SEED)
    global FUSION
    if getattr(args, "fusion_emb", None):
        FUSION = _carga_fusion(args.fusion_emb, args.fusion_barajado)
    elif getattr(args, "fusion_barajado", False):
        raise SystemExit("[gate] --fusion-barajado exige --fusion-emb")
    if getattr(args, "plan", False) and args.cmd == "positive":
        raise SystemExit("[gate] --plan solo para negative y gtr (Bloque D)")
    return {"labels": cmd_labels, "overfit": cmd_overfit, "diagnose": cmd_diagnose,
            "diagcls": cmd_diagcls, "positive": cmd_positive, "negative": cmd_negative, "gtr": cmd_gtr}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
