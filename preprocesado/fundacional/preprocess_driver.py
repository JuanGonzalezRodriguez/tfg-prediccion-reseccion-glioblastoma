#!/usr/bin/env python3
"""Preprocesa la cohorte GTR al formato .b2nd que espera el"""

import argparse
import csv
import os
import sys
import traceback
from collections import Counter

import numpy as np
import SimpleITK as sitk

from datasets.preprocess_3D_data.utils_preprocessing import run_case_npy
from datasets.preprocess_3D_data.default_resampling import resample_data_or_seg_to_spacing
from datasets.blosc2io import Blosc2IO

PLAN_SUBDIR = "nnUNetResEncUNetLPlans_3d_fullres"
VALID_LABELS = {"Y", "N"}

CANONICAL_ORDER = ["t1ce", "flair", "adc", "t1", "t2"]
# Modalidad -> columna del manifest.
MODALITY_COL = {
    "t1ce": "t1ce_path",
    "flair": "flair_path",
    "adc": "adc_path",
    "t1": "t1_path",
    "t2": "t2_path",
}

GTR_DATA = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")


def canonicalize(modalities):
    """Valida las modalidades pedidas, elimina duplicados y las reordena según"""
    seen = []
    for m in modalities:
        m = m.strip().lower()
        if m not in MODALITY_COL:
            raise SystemExit(
                f"[ERROR] modalidad desconocida: '{m}'. "
                f"Soportadas: {sorted(MODALITY_COL)}"
            )
        if m not in seen:
            seen.append(m)
    ordered = [m for m in CANONICAL_ORDER if m in seen]
    tag = "_".join(ordered)
    return ordered, tag


def parse_args():
    p = argparse.ArgumentParser(description="Preprocesa 1..N modalidades -> .b2nd (formato nnU-Net / abide)")
    p.add_argument("--manifest", default=os.path.join(GTR_DATA, "dataset_manifest.csv"))
    p.add_argument(
        "--modalities", nargs="+", default=["t1ce"],
        help=("modalidades a apilar como canales (p.ej. t1ce; flair; t1ce flair). "
              "Se reordenan al orden canónico t1ce->flair->adc->t1->t2. "
              "Default: t1ce (retrocompatible)."),
    )
    p.add_argument(
        "--out-root", default=None,
        help=("raíz de salida. Si se omite, se auto-deriva a "
              "preprocessed/<tag>_shape<N>/ (para [t1ce] da t1ce_shape160)."),
    )
    p.add_argument("--id-col", default="ID")
    p.add_argument("--label-col", default="GTR_over90percent")
    p.add_argument("--target-shape", type=int, nargs=3, default=[160, 160, 160])
    p.add_argument(
        "--preproc-mode", choices=["shape", "onemmiso"], default="shape",
        help=("'shape' (default, RETROCOMPATIBLE): resize forzado a target-shape "
              "(deforma el spacing). 'onemmiso': resamplea a 1mm isotrópico + "
              "crop/pad a target-shape SIN deformar (imita abide_1mm_cropped_160)."),
    )
    p.add_argument(
        "--target-spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0],
        help="spacing objetivo (z y x) SOLO para --preproc-mode onemmiso. Default 1mm iso.",
    )
    p.add_argument(
        "--crop-center", choices=["brain", "grid"], default="brain",
        help=("SOLO onemmiso. 'brain' (default, retrocompatible): centro = centroide "
              "entero de los vóxeles != 0 del canal 0. 'grid': centro = shape//2 -> el "
              "crop es IDENTIDAD; exige que la entrada YA tenga --target-shape (p.ej. "
              "derivatives/cls_input, ya recortado y centrado por stages/cls_input.py). "
              "Con 'brain' sobre cls_input el crop se desplaza 1-2 vóxeles (medido 10-05)."),
    )
    p.add_argument(
        "--zscore", choices=["global", "masked"], default="global",
        help=("SOLO onemmiso. 'global' (default, retrocompatible): μ/σ sobre TODO el crop, "
              "fondo incluido (queda en -μ/σ). 'masked': μ/σ solo sobre los vóxeles != 0 "
              "del canal (el cerebro) y fondo = 0 exacto; la receta del preentrenamiento "
              "(abide_1mm_cropped_160) y la misma que la CNN. Decidido para cls_input "
              "el 2026-10-05."),
    )
    p.add_argument("--overwrite", action="store_true", help="reescribe .b2nd ya existentes")
    p.add_argument("--limit", type=int, default=0, help="procesa solo los N primeros casos válidos (0 = todos)")
    return p.parse_args()


def preprocess_one(paths, target_shape):
    """Procesa cada modalidad por separado (z-score + resample propios) y las"""
    channels = []
    for p in paths:
        img = sitk.ReadImage(p)
        data = sitk.GetArrayFromImage(img).astype(np.float32)   # (Z, Y, X)
        data = data.reshape((1, *data.shape))   # (1, Z, Y, X)
        original_spacing = img.GetSpacing()[::-1]   # (z, y, x)
        result = run_case_npy(data, list(original_spacing), list(target_shape), mode="shape")
        channels.append(result.astype(np.float32, copy=False))   # (1, *target_shape)
    stacked = np.concatenate(channels, axis=0)   # (N, *target_shape)
    return stacked.astype(np.float32, copy=False)


def _get_mask_center(mask_arr):
    """Centroide (z, y, x) de los voxels no-cero de una máscara 3D (idéntico al"""
    coords = np.argwhere(mask_arr > 0)
    if coords.size == 0:
        raise ValueError("máscara vacía (ningún voxel de cerebro)")
    return tuple(coords.mean(axis=0).astype(int))


def _crop_center_with_padding(arr, center, size):
    """Crop 3D con zero-padding alrededor de `center` (z,y,x). Copia literal de"""
    zc, yc, xc = center
    dz, dy, dx = size[0] // 2, size[1] // 2, size[2] // 2
    z_start, z_end = zc - dz, zc + dz
    y_start, y_end = yc - dy, yc + dy
    x_start, x_end = xc - dx, xc + dx

    cropped = np.zeros(size, dtype=arr.dtype)
    z_start_valid, y_start_valid, x_start_valid = max(z_start, 0), max(y_start, 0), max(x_start, 0)
    z_end_valid = min(z_end, arr.shape[0])
    y_end_valid = min(y_end, arr.shape[1])
    x_end_valid = min(x_end, arr.shape[2])
    z_off, y_off, x_off = z_start_valid - z_start, y_start_valid - y_start, x_start_valid - x_start

    cropped[
        z_off:z_off + (z_end_valid - z_start_valid),
        y_off:y_off + (y_end_valid - y_start_valid),
        x_off:x_off + (x_end_valid - x_start_valid),
    ] = arr[
        z_start_valid:z_end_valid,
        y_start_valid:y_end_valid,
        x_start_valid:x_end_valid,
    ]
    return cropped


def preprocess_one_1mmiso(paths, target_spacing, crop_size, crop_center="brain", zscore="global"):
    """Modo 'onemmiso'. Para cada modalidad (en orden canónico) por separado:"""
    crop_size = tuple(int(s) for s in crop_size)
    ts = list(target_spacing)

    img0 = sitk.ReadImage(paths[0])
    data0 = sitk.GetArrayFromImage(img0).astype(np.float32)[None]   # (1, Z, Y, X)
    sp0 = list(img0.GetSpacing()[::-1])   # (z, y, x)
    mask0 = (data0 != 0).astype(np.uint8)
    mask0_1mm = resample_data_or_seg_to_spacing(mask0, sp0, ts, is_seg=True)
    if crop_center == "grid":
        if tuple(mask0_1mm.shape[1:]) != crop_size:
            raise ValueError(f"--crop-center grid exige entrada de forma {crop_size} "
                             f"a {ts} mm; llega {tuple(mask0_1mm.shape[1:])}")
        center = tuple(s // 2 for s in crop_size)
    else:
        center = _get_mask_center(mask0_1mm[0])

    channels = []
    for p in paths:
        img = sitk.ReadImage(p)
        data = sitk.GetArrayFromImage(img).astype(np.float32)[None]   # (1, Z, Y, X)
        sp = list(img.GetSpacing()[::-1])
        # resample a spacing objetivo (imagen orden 3)
        data_1mm = resample_data_or_seg_to_spacing(data, sp, ts)
        # crop/pad centrado (compartido) -> (Z',Y',X') = crop_size
        img_crop = _crop_center_with_padding(data_1mm[0], center, crop_size)
        out = img_crop.astype(np.float32, copy=True)
        if zscore == "masked":
            m = out != 0
            if not m.any():
                raise ValueError("canal vacío: no hay vóxeles != 0 para el z-score enmascarado")
            mean, std = out[m].mean(), out[m].std()
            out = np.where(m, (out - mean) / max(std, 1e-8), 0.0).astype(np.float32)
        else:
            # z-score GLOBAL sobre todo el crop (sin máscara), como el modo 'shape'
            mean = out.mean()
            std = out.std()
            out = (out - mean) / max(std, 1e-8)
        channels.append(out[None])   # (1, *crop_size)
    stacked = np.concatenate(channels, axis=0)   # (N, *crop_size)
    return stacked.astype(np.float32, copy=False)


def main():
    args = parse_args()
    target_shape = tuple(args.target_shape)
    modalities, tag = canonicalize(args.modalities)
    n_ch = len(modalities)
    cols = [MODALITY_COL[m] for m in modalities]

    mode = args.preproc_mode
    target_spacing = tuple(args.target_spacing)
    suffix = f"shape{target_shape[0]}" if mode == "shape" else f"1mmiso{target_shape[0]}"

    # Auto-derivar out-root desde el tag si no se pasa explícito.
    if args.out_root:
        out_root = args.out_root
    else:
        out_root = os.path.join(GTR_DATA, "preprocessed", f"{tag}_{suffix}")

    img_dir = os.path.join(out_root, PLAN_SUBDIR)
    os.makedirs(img_dir, exist_ok=True)

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    print(f"[info] filas en manifest: {len(rows)}")
    print(f"[info] preproc-mode: {mode}" + (f"  target_spacing(z,y,x)={target_spacing}" if mode == "onemmiso" else "  (resize forzado, deforma spacing)"))
    print(f"[info] modalidades (orden canónico): {modalities}  -> {n_ch} canal(es)")
    print(f"[info] columnas del manifest: {cols}")
    print(f"[info] tag / channel_order: {tag}")
    print(f"[info] salida: {img_dir}")
    print(f"[info] forma objetivo: {(n_ch, *target_shape)}")
    if mode == "onemmiso":
        print(f"[info] crop-center: {args.crop_center}  zscore: {args.zscore}")

    counts = Counter()   # estados de proceso
    class_balance = Counter()   # balance de clases entre procesados
    failures = []
    valid_seen = 0   # casos que pasan el filtro (para --limit)

    for i, row in enumerate(rows):
        cid = row[args.id_col].strip()
        label = row[args.label_col].strip()
        paths = [row[c].strip() for c in cols]

        if label not in VALID_LABELS:
            counts["skip_label_invalida"] += 1
            print(f"[skip] {cid}: label inválida '{label}'")
            continue
        missing = [m for m, pth in zip(modalities, paths) if not os.path.isfile(pth)]
        if missing:
            counts["skip_modalidad_ausente"] += 1
            print(f"[skip] {cid}: falta(n) modalidad(es) {missing}")
            continue

        valid_seen += 1
        if args.limit and valid_seen > args.limit:
            print(f"[info] --limit {args.limit} alcanzado; parando.")
            break

        out_path = os.path.join(img_dir, cid + ".b2nd")
        if os.path.exists(out_path) and not args.overwrite:
            counts["skip_ya_existe"] += 1
            class_balance[label] += 1
            continue

        try:
            if mode == "shape":
                result = preprocess_one(paths, target_shape)
            else:
                result = preprocess_one_1mmiso(paths, target_spacing, target_shape,
                                               crop_center=args.crop_center,
                                               zscore=args.zscore)
            assert result.shape == (n_ch, *target_shape), f"forma inesperada {result.shape}"
            block_size, chunk_size = Blosc2IO.comp_blosc2_params(
                result.shape, target_shape, bytes_per_pixel=4
            )
            # firma: save(data, filepath, chunks, blocks, metadata=...)
            meta = {"id": cid, "modalities": modalities, "channel_order": tag,
                    "preproc_mode": mode}
            if mode == "onemmiso":
                meta["target_spacing_zyx"] = list(target_spacing)
                meta["crop_center"] = args.crop_center
                meta["zscore"] = args.zscore
            Blosc2IO.save(
                result, out_path,
                chunks=chunk_size, blocks=block_size,
                metadata=meta,
            )
            counts["ok"] += 1
            class_balance[label] += 1
            print(f"[ok {i+1}/{len(rows)}] {cid} -> {os.path.basename(out_path)} "
                  f"shape={result.shape} mean={result.mean():.3f} std={result.std():.3f}")
        except Exception as e:
            counts["error"] += 1
            failures.append((cid, repr(e)))
            print(f"[ERROR] {cid}: {e}")
            traceback.print_exc()

    print("\n================ RESUMEN ================")
    for k in ("ok", "skip_ya_existe", "skip_label_invalida", "skip_modalidad_ausente", "error"):
        print(f"  {k:24s}: {counts.get(k, 0)}")
    n_proc = counts.get("ok", 0) + counts.get("skip_ya_existe", 0)
    print(f"  total con .b2nd disponible : {n_proc}")
    print(f"  balance de clases (procesados): Y(1)={class_balance.get('Y',0)}  "
          f"N(0)={class_balance.get('N',0)}")
    if failures:
        print("\n  CASOS CON ERROR:")
        for cid, err in failures:
            print(f"    {cid}: {err}")
    print("========================================")
    # código de salida no-cero si hubo errores
    sys.exit(1 if counts.get("error", 0) else 0)


if __name__ == "__main__":
    main()
