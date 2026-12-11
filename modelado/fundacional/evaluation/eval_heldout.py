#!/usr/bin/env python3
# coding: utf-8
"""Evaluacion en el hold-out test de la cohorte GTR>90% (UPENN-GBM, t1ce mono-canal),"""

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from torchmetrics import AUROC, AveragePrecision, F1Score

# framework (en el contenedor, via PYTHONPATH=/opt/SSL3D_classification)
from omegaconf import OmegaConf
from hydra.utils import instantiate
from datasets.blosc2io import Blosc2IO

DEFAULT_ROOT = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
DEFAULT_RUN_ID = "gtr_t1ce_lp_20260623_130458"
FOLDS = [0, 1, 2, 3, 4]
POS_CLASS = 1   # GTR>90%


def log(msg=""):
    print(msg, flush=True)


def find_best_ckpt(fold_dir: Path) -> Path:
    """Localiza el best-*.ckpt del fold, tolerando que exista last.ckpt."""
    matches = sorted(fold_dir.glob("best-*.ckpt"))
    if len(matches) == 0:
        raise FileNotFoundError(
            f"[ERROR] No se encontro ningun 'best-*.ckpt' en {fold_dir}. "
            f"Contenido: {[p.name for p in fold_dir.iterdir()] if fold_dir.is_dir() else 'NO EXISTE'}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"[ERROR] Se encontro MAS DE UN 'best-*.ckpt' en {fold_dir}: "
            f"{[p.name for p in matches]}. Resuelve cual usar antes de evaluar."
        )
    return matches[0]


def build_model(config_yaml: Path, device: torch.device):
    """Reconstruye ResEncoder_Classifier con la config del run, pretrained=False."""
    try:
        from parsing_utils import make_omegaconf_resolvers
        make_omegaconf_resolvers()
    except Exception as e:
        log(f"[WARN] make_omegaconf_resolvers no disponible ({e!r}); continuo.")

    cfg = OmegaConf.load(str(config_yaml))
    OmegaConf.set_struct(cfg, False)
    cfg.model.pretrained = False
    model = instantiate(cfg.model)
    model = model.to(device).float()
    model.eval()
    return model


def load_weights(model, ckpt_path: Path):
    """Carga el state_dict del checkpoint Lightning (solo encoder.* + cls_head.*)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)

    bad_missing = [k for k in missing if k.startswith(("encoder.", "cls_head."))]
    if unexpected:
        raise RuntimeError(
            f"[ERROR] Claves inesperadas en el ckpt {ckpt_path.name} (no mapean al "
            f"modelo): {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}"
        )
    if bad_missing:
        raise RuntimeError(
            f"[ERROR] Faltan pesos reales del modelo al cargar {ckpt_path.name}: "
            f"{bad_missing[:10]}{' ...' if len(bad_missing) > 10 else ''}"
        )
    return ckpt.get("epoch")


def carga_mascara(mask_dir: Path, cid: str, shape_espacial) -> np.ndarray:
    """Misma lectura que datasets/_mask_mixin.py: npz empaquetado a bits."""
    f = mask_dir / f"{cid}.npz"
    if not f.exists():
        raise FileNotFoundError(
            f"[ERROR] falta la mascara {f}. Con pool_mode='masked_avg' no se puede "
            f"inferir sin ella: seguir degradaria masked_avg a un avg EN SILENCIO.")
    d = np.load(f)
    m = np.unpackbits(d["m"])[: int(np.prod(d["shape"]))].reshape(tuple(d["shape"]))
    if tuple(m.shape) != tuple(shape_espacial):
        raise ValueError(f"{cid}: mascara {m.shape} != imagen {tuple(shape_espacial)}")
    return m.astype(np.float32)[None]   # (1, D, H, W)


@torch.no_grad()
def infer_case(model, img_path: Path, device: torch.device,
               mask_dir: Path = None, cid: str = None, channels=None, emb_vec=None) -> float:
    """Carga el .b2nd tal cual (sin transforms, como en validacion), forma"""
    data, _ = Blosc2IO.load(str(img_path), mode="r")
    arr = np.asarray(data[...])   # (C, *espacial)
    if channels is not None:
        arr = arr[list(channels)]
    if mask_dir is not None:
        arr = np.concatenate([arr, carga_mascara(mask_dir, cid, arr.shape[1:])], axis=0)
    if emb_vec is not None:
        c = np.zeros((1, *arr.shape[1:]), dtype=np.float32)
        c.reshape(-1)[: len(emb_vec)] = emb_vec
        arr = np.concatenate([arr, c], axis=0)
    x = torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)
    logits = model(x)   # (1, 2) logits
    prob = F.softmax(logits, dim=-1)[0, POS_CLASS].item()
    return prob


def sklearn_metrics(labels, probs, preds):
    """Metricas binarias (clase 1 = positiva) con sklearn."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    preds = np.asarray(preds)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)),
        "n_pos": int((labels == 1).sum()),
        "n_neg": int((labels == 0).sum()),
        "auroc": float(roc_auc_score(labels, probs)),
        "ap": float(average_precision_score(labels, probs)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, pos_label=POS_CLASS, zero_division=0)),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def torchmetrics_crosscheck(labels, probs):
    """Cotejo con torchmetrics en modo multiclass (como base_model.py): AUROC/AP"""
    y = torch.tensor(labels, dtype=torch.long)
    p = torch.tensor(probs, dtype=torch.float32)
    probs2 = torch.stack([1.0 - p, p], dim=1)   # (N, 2)
    preds = (p >= 0.5).long()
    auroc = AUROC(task="multiclass", num_classes=2)
    ap = AveragePrecision(task="multiclass", num_classes=2)
    f1 = F1Score(task="multiclass", num_classes=2)
    return {
        "auroc_multiclass_macro": float(auroc(probs2, y)),
        "ap_multiclass_macro": float(ap(probs2, y)),
        "f1_multiclass_macro": float(f1(preds, y)),
    }


def fmt_metrics_line(tag, m):
    cm = m["confusion_matrix"]
    return (
        f"{tag:>10} | n={m['n']:>3} (pos={m['n_pos']}, neg={m['n_neg']}) | "
        f"AUROC={m['auroc']:.4f}  AP={m['ap']:.4f}  "
        f"BalAcc={m['balanced_accuracy']:.4f}  F1={m['f1']:.4f} | "
        f"TN={cm['TN']} FP={cm['FP']} FN={cm['FN']} TP={cm['TP']}"
    )


def main():
    ap = argparse.ArgumentParser(description="Evaluacion hold-out GTR t1ce (linear probing).")
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID, help="ID del run (carpeta de checkpoints).")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="Raiz del proyecto gtr_cohort.")
    ap.add_argument("--out", default=None, help="Directorio de salida (default: <root>/runs/<runs-subdir>/eval/<run-id>).")
    ap.add_argument("--runs-subdir", default="gtr_t1ce",
                    help="Subarbol de runs/ con checkpoints y eval "
                         "(gtr_t1ce para c1/c2; gtr_t1ce_flair para el multimodal c3).")
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS,
                    help="Folds a evaluar. Por defecto los 5. Solo el --smoke del "
                         "lanzador usa un subconjunto: una evaluacion parcial NO es "
                         "un OOF completo y no debe entrar en el Bloque 9.")
    args = ap.parse_args()
    folds = list(args.folds)
    parcial = folds != FOLDS
    if parcial:
        log(f"[AVISO] evaluacion PARCIAL: folds {folds} de {FOLDS}. "
            f"Las predicciones NO cubren la cohorte entera.")

    root = Path(args.root)
    run_dir = root / "runs" / args.runs_subdir / "checkpoints" / args.run_id
    config_yaml = run_dir / "config.yaml"
    out_dir = Path(args.out) if args.out else (root / "runs" / args.runs_subdir / "eval" / args.run_id)

    if not run_dir.is_dir():
        log(f"[ERROR] No existe el run dir: {run_dir}")
        sys.exit(1)
    if not config_yaml.is_file():
        log(f"[ERROR] No existe config.yaml en: {config_yaml}")
        sys.exit(1)

    cfg = OmegaConf.load(str(config_yaml))
    data_root = Path(cfg.data.module.data_root_dir)
    img_dir = data_root / "nnUNetResEncUNetLPlans_3d_fullres"
    heldout_json = data_root / "heldout_test.json"
    labels_json = data_root / "labelsTr.json"
    for p in (img_dir, heldout_json, labels_json):
        if not p.exists():
            log(f"[ERROR] No existe ruta esperada: {p}")
            sys.exit(1)

    heldout = json.load(open(heldout_json))
    labels_map = json.load(open(labels_json))   # {id: [id, label]}

    pool_mode = str(cfg.model.get("pool_mode", "avg"))
    mask_dir = data_root / "masks160" if pool_mode == "masked_avg" else None
    if mask_dir is not None and not mask_dir.is_dir():
        log(f"[ERROR] el run usa pool_mode='masked_avg' pero no existe {mask_dir}")
        sys.exit(1)
    log(f"  pooling   : {pool_mode}" + (f"  (mascara: {mask_dir})" if mask_dir else ""))
    channels = cfg.data.module.get("channels", None)
    channels = None if channels is None else [int(c) for c in channels]
    log(f"  canales   : {'todos' if channels is None else channels}")
    emb = None
    if str(cfg.data.module.get("_target_", "")).endswith("GTRFusionDataModule"):
        from datasets._emb_tabular import EmbTabular
        emb = EmbTabular(cfg.data.module.fusion_emb,
                         barajado=bool(cfg.data.module.get("fusion_barajado", False)))
        log(f"  fusión    : {cfg.data.module.fusion_emb} (barajado={emb.barajado}), rol test")
    fusion_fold = None if emb is None else cfg.data.module.get("fusion_fold", None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 78)
    log(f"Evaluacion hold-out | run_id={args.run_id}")
    log(f"  root      : {root}")
    log(f"  data_root : {data_root}")
    log(f"  out_dir   : {out_dir}")
    log(f"  device    : {device}  | precision: fp32")
    log("=" * 78)

    all_rows = []   # (fold, id, prob, pred, label)
    per_fold_metrics = {}

    for k in folds:
        fold_dir = run_dir / str(k)
        ckpt_path = find_best_ckpt(fold_dir)   # avisa claro si 0 o >1
        test_ids = heldout[k]["test"]

        log(f"\n--- FOLD {k} ---")
        log(f"  ckpt : {ckpt_path.name}")
        log(f"  test : {len(test_ids)} casos")

        model = build_model(config_yaml, device)
        epoch = load_weights(model, ckpt_path)

        labels, probs, preds = [], [], []
        for cid in test_ids:
            img_path = img_dir / f"{cid}.b2nd"
            if not img_path.is_file():
                raise FileNotFoundError(f"[ERROR] Falta el .b2nd del caso {cid}: {img_path}")
            label = int(labels_map[cid][1])
            prob = infer_case(model, img_path, device, mask_dir, cid, channels,
                              None if emb is None else emb.vector(
                                  cid, k if fusion_fold is None else int(fusion_fold), "test"))
            pred = int(prob >= 0.5)
            labels.append(label); probs.append(prob); preds.append(pred)
            all_rows.append((k, cid, prob, pred, label))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        m = sklearn_metrics(labels, probs, preds)
        m["torchmetrics"] = torchmetrics_crosscheck(labels, probs)
        m["epoch"] = epoch
        per_fold_metrics[str(k)] = m
        log("  " + fmt_metrics_line(f"fold{k}", m))
        tm = m["torchmetrics"]
        log(f"             cotejo torchmetrics(multiclass macro): "
            f"AUROC={tm['auroc_multiclass_macro']:.4f}  AP={tm['ap_multiclass_macro']:.4f}  "
            f"F1={tm['f1_multiclass_macro']:.4f}")

    # escritura predictions.csv (prob sin redondear)
    pred_csv = out_dir / "predictions.csv"
    with open(pred_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "id", "prob", "pred", "label"])
        for fold, cid, prob, pred, label in all_rows:
            w.writerow([fold, cid, repr(float(prob)), pred, label])   # repr -> full float

    # agregacion: media+/-std entre folds y pooled
    keys = ["auroc", "ap", "balanced_accuracy", "f1"]
    fold_vals = {kk: np.array([per_fold_metrics[str(k)][kk] for k in folds]) for kk in keys}
    mean_std = {kk: {"mean": float(fold_vals[kk].mean()),
                     "std": (float(fold_vals[kk].std(ddof=1)) if len(folds) > 1 else None)}
                for kk in keys}

    pooled_labels = [r[4] for r in all_rows]
    pooled_probs = [r[2] for r in all_rows]
    pooled_preds = [r[3] for r in all_rows]
    pooled = sklearn_metrics(pooled_labels, pooled_probs, pooled_preds)
    pooled["torchmetrics"] = torchmetrics_crosscheck(pooled_labels, pooled_probs)

    perfold_csv = out_dir / "metrics_per_fold.csv"
    with open(perfold_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "epoch", "n", "n_pos", "n_neg", "auroc", "ap",
                    "balanced_accuracy", "f1", "TN", "FP", "FN", "TP",
                    "auroc_tm_mc", "ap_tm_mc", "f1_tm_mc"])
        for k in folds:
            m = per_fold_metrics[str(k)]; cm = m["confusion_matrix"]; tm = m["torchmetrics"]
            w.writerow([k, m["epoch"], m["n"], m["n_pos"], m["n_neg"],
                        m["auroc"], m["ap"], m["balanced_accuracy"], m["f1"],
                        cm["TN"], cm["FP"], cm["FN"], cm["TP"],
                        tm["auroc_multiclass_macro"], tm["ap_multiclass_macro"],
                        tm["f1_multiclass_macro"]])

    agg = {
        "run_id": args.run_id,
        "n_total": len(all_rows),
        "per_fold": per_fold_metrics,
        "aggregate": {
            "mean_std_across_folds": mean_std,   # std muestral (ddof=1)
            "pooled": pooled,
        },
        "notes": (
            "Metricas principales = sklearn binario (clase 1 = GTR>90% positiva). "
            "torchmetrics = cotejo multiclass macro (como base_model.py). "
            "Los 5 test sets son disjuntos: pooled = 1 prediccion/caso sobre 503. "
            "mean_std mezcla varianza de modelo y de casos; pooled es el estimador "
            "mas interpretable."
        ),
    }
    with open(out_dir / "metrics_aggregate.json", "w") as f:
        json.dump(agg, f, indent=2)

    # resumen legible por stdout
    log("\n" + "=" * 78)
    log("RESUMEN POR FOLD (sklearn binario, clase positiva = GTR>90%)")
    log("-" * 78)
    for k in folds:
        log(fmt_metrics_line(f"fold{k}", per_fold_metrics[str(k)]))
    log("-" * 78)
    log("MEDIA +/- STD ENTRE FOLDS (std muestral, ddof=1):"
        if len(folds) > 1 else "VALOR DEL UNICO FOLD EVALUADO (no hay std con n=1):")
    for kk in keys:
        sd = mean_std[kk]["std"]
        log(f"    {kk:>18} : {mean_std[kk]['mean']:.4f}"
            + (f" +/- {sd:.4f}" if sd is not None else ""))

    cm = pooled["confusion_matrix"]
    log("\n" + "#" * 78)
    log("#  POOLED (todos los casos juntos, N={})".format(pooled["n"]))
    log("#" + "-" * 76)
    log(f"#    AUROC             : {pooled['auroc']:.4f}")
    log(f"#    Average Precision : {pooled['ap']:.4f}")
    log(f"#    Balanced Accuracy : {pooled['balanced_accuracy']:.4f}")
    log(f"#    F1 (clase pos)    : {pooled['f1']:.4f}")
    log("#")
    log("#    Matriz de confusion 2x2 (umbral 0.5):")
    log("#                    pred=0(neg)   pred=1(pos)")
    log(f"#      true=0(neg)      TN={cm['TN']:<6}     FP={cm['FP']:<6}")
    log(f"#      true=1(pos)      FN={cm['FN']:<6}     TP={cm['TP']:<6}")
    tm = pooled["torchmetrics"]
    log("#")
    log(f"#    cotejo torchmetrics(multiclass macro): AUROC={tm['auroc_multiclass_macro']:.4f}  "
        f"AP={tm['ap_multiclass_macro']:.4f}  F1={tm['f1_multiclass_macro']:.4f}")
    log("#" * 78)

    log(f"\n[OK] Escritos:")
    log(f"     {pred_csv}")
    log(f"     {perfold_csv}")
    log(f"     {out_dir / 'metrics_aggregate.json'}")


if __name__ == "__main__":
    main()
