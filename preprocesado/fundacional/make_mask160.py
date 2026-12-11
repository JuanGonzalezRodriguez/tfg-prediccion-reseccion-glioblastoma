#!/usr/bin/env python3
"""precomputa la máscara de tumor en el grid del .b2nd (160^3)."""
import argparse
import csv
import os
import sys
import time

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, "/opt/SSL3D_classification")
from datasets.preprocess_3D_data.default_resampling import resample_data_or_seg_to_spacing

CROP = (160, 160, 160)
SPACING = [1.0, 1.0, 1.0]


def _get_mask_center(mask_arr):
    coords = np.argwhere(mask_arr > 0)
    if coords.size == 0:
        raise ValueError("máscara de cerebro vacía")
    return tuple(coords.mean(axis=0).astype(int))


def _crop_center_with_padding(arr, center, size):
    zc, yc, xc = center
    dz, dy, dx = size[0] // 2, size[1] // 2, size[2] // 2
    z0, z1, y0, y1, x0, x1 = zc - dz, zc + dz, yc - dy, yc + dy, xc - dx, xc + dx
    out = np.zeros(size, dtype=arr.dtype)
    zs, ys, xs = max(z0, 0), max(y0, 0), max(x0, 0)
    ze, ye, xe = min(z1, arr.shape[0]), min(y1, arr.shape[1]), min(x1, arr.shape[2])
    out[zs - z0:zs - z0 + (ze - zs), ys - y0:ys - y0 + (ye - ys),
        xs - x0:xs - x0 + (xe - xs)] = arr[zs:ze, ys:ye, xs:xe]
    return out


def mask160(t1ce_path, mask_path, crop=CROP, crop_center="brain"):
    """Máscara WT en el grid 160^3 de la imagen. MISMA geometría que el .b2nd:"""
    img = sitk.ReadImage(t1ce_path)
    data = sitk.GetArrayFromImage(img).astype(np.float32)[None]
    brain = (data != 0).astype(np.uint8)
    brain_1mm = resample_data_or_seg_to_spacing(brain, list(img.GetSpacing()[::-1]),
                                                SPACING, is_seg=True)
    if crop_center == "grid":   # == preprocess_driver --crop-center grid
        if tuple(brain_1mm.shape[1:]) != tuple(crop):
            raise ValueError(f"--crop-center grid exige entrada {tuple(crop)}; llega {brain_1mm.shape[1:]}")
        center = tuple(s // 2 for s in crop)
    else:
        center = _get_mask_center(brain_1mm[0])

    m = sitk.ReadImage(mask_path)
    seg = (sitk.GetArrayFromImage(m) > 0).astype(np.uint8)[None]   # WT = unión de 1,2,4
    seg_1mm = resample_data_or_seg_to_spacing(seg, list(m.GetSpacing()[::-1]),
                                              SPACING, is_seg=True)
    return _crop_center_with_padding(seg_1mm[0], center, tuple(crop)).astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True, help="directorio destino (masks160/)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--crop", type=int, nargs=3, default=list(CROP),
                    help="(z,y,x); el MISMO --target-shape del driver. cls_input: 160 192 160")
    ap.add_argument("--crop-center", choices=["brain", "grid"], default="brain",
                    help="el MISMO --crop-center del driver. cls_input: grid")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.cohort)))
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(a.out, exist_ok=True)

    t0, hechos, saltados, vacias = time.time(), 0, 0, []
    for i, r in enumerate(rows):
        pid = r["ID"]
        dst = os.path.join(a.out, pid + ".npz")
        if os.path.exists(dst):
            saltados += 1
            continue
        m = mask160(r["t1ce_path"], r["mask_path"], crop=a.crop, crop_center=a.crop_center)
        if not m.any():
            vacias.append(pid)
        np.savez_compressed(dst, m=np.packbits(m), shape=np.array(m.shape))
        hechos += 1
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print(f"  {i+1}/{len(rows)}  {dt:.0f}s ({dt/max(hechos,1):.2f}s/caso)", flush=True)

    mb = sum(os.path.getsize(os.path.join(a.out, f))
             for f in os.listdir(a.out) if f.endswith(".npz")) / 1e6
    print(f"[mask160] escritos={hechos} saltados={saltados} vacías={len(vacias)} "
          f"total={mb:.1f} MB en {time.time()-t0:.0f}s -> {a.out}")
    if vacias:
        print(f"  máscara vacía en 160^3: {vacias[:10]}"
              f" — masked_avg caerá a avg y lo contabilizará")
    return 0


if __name__ == "__main__":
    sys.exit(main())
