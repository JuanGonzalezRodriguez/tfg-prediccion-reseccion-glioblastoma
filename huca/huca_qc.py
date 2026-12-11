"""HUCA — QC propio de la fase 1 de validación externa."""
import csv, glob, json, os, sys
import numpy as np, nibabel as nib

GTR_DATA = os.environ.get("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
HUCA = os.environ.get("COHORT_ROOT", f"{GTR_DATA}/huca")
QC = f"{HUCA}/results/qc"
CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
REF = os.environ.get("REF_CHANNEL", "0001")
UMBRAL_FRAC = 0.005


def ids():
    return [l.strip() for l in open(f"{HUCA}/cohort_ids.txt") if l.strip()]


def escribe(path, filas):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos); w.writeheader(); w.writerows(filas)
    print(f"-> {path} ({len(filas)} filas)")


def world_s(img, idx):
    """Coordenada S (mundo, RAS+) de una lista de índices de vóxel."""
    xyz = nib.affines.apply_affine(img.affine, idx)
    return xyz[:, 2]


def cobertura():
    filas = []
    for pid in ids():
        bm_img = nib.load(f"{HUCA}/derivatives/brainmask/{pid}/brainmask.nii.gz")
        bm = np.asarray(bm_img.dataobj) > 0
        ib = np.argwhere(bm)
        s_bm = world_s(bm_img, ib)
        top, bot = s_bm.max(), s_bm.min()
        f = {"ID": pid, "brain_ml": round(bm.sum() * np.prod(bm_img.header.get_zooms()[:3]) / 1000, 1),
             "brain_extension_S_mm": round(top - bot, 1)}
        borde = []
        for ax in range(3):
            n = bm.shape[ax]
            if np.take(bm, 0, axis=ax).any() or np.take(bm, n - 1, axis=ax).any():
                borde.append("ijk"[ax])
        f["ref_T1ce_mask_toca_borde"] = ",".join(borde) or "no"
        cortes = []
        for n, c in CH:
            if c == REF:
                continue
            x = np.asarray(nib.load(f"{HUCA}/derivatives/coreg/{pid}/{pid}_{c}.nii.gz").dataobj)
            sin = bm & (x == 0)
            frac = sin.sum() / bm.sum()
            cub = bm & (x != 0)
            s_cub = world_s(bm_img, np.argwhere(cub))
            f[f"{n}_frac_cerebro_sin_cubrir"] = round(float(frac), 5)
            f[f"{n}_mm_falta_vertex"] = round(float(max(0.0, top - s_cub.max())), 1)
            f[f"{n}_mm_falta_base"] = round(float(max(0.0, s_cub.min() - bot)), 1)
            if frac > UMBRAL_FRAC:
                donde = []
                if f[f"{n}_mm_falta_vertex"] > 0: donde.append(f"vértex {f[f'{n}_mm_falta_vertex']} mm")
                if f[f"{n}_mm_falta_base"] > 0: donde.append(f"base {f[f'{n}_mm_falta_base']} mm")
                cortes.append(f"{n}: {frac:.1%} ({', '.join(donde) or 'interno'})")
        # ¿el tumor (nnU-Net nativo) cae en zona sin cubrir por algún canal?
        tp = f"{HUCA}/seg/{pid}/mask.nii.gz"
        if os.path.exists(tp):
            t = np.asarray(nib.load(tp).dataobj) > 0
            peor = 0.0
            for n, c in CH:
                if c == REF: continue
                x = np.asarray(nib.load(f"{HUCA}/derivatives/coreg/{pid}/{pid}_{c}.nii.gz").dataobj)
                peor = max(peor, float((t & (x == 0)).sum() / max(1, t.sum())))
            f["tumor_frac_sin_cubrir_max"] = round(peor, 5)
            if peor > 0: cortes.append(f"TUMOR {peor:.1%} sin cubrir")
        f["cobertura"] = "CORTADO: " + " | ".join(cortes) if cortes else "completa"
        filas.append(f)
        print(f"  {pid}: {f['cobertura']}")
    escribe(f"{QC}/qc_cobertura.csv", filas)


def sri24():
    filas = []
    for pid in ids():
        p = f"{HUCA}/derivatives/sri24_input/{pid}/sri24_input.json"
        if not os.path.exists(p):
            tmp = glob.glob(f"{HUCA}/derivatives/sri24_input/.tmp_{pid}/sri24_input.json")
            if not tmp:
                filas.append({"ID": pid, "estado": "SIN_PRODUCTO"}); continue
            p = tmp[0]
        m = json.load(open(p))
        filas.append({"ID": pid, "estado": m.get("estado"), "dice_brain": m.get("dice_brain"),
                      "det": m.get("det"), "escalas": m.get("escalas"), "mi": m.get("mi"),
                      "brain_fov_frac": m.get("brain_fov_frac"), "tumor_fov_frac": m.get("tumor_fov_frac"),
                      "crop_brain_out_frac": m.get("crop_brain_out_frac"),
                      "crop_tumor_out_frac": m.get("crop_tumor_out_frac"),
                      "lat_native": m.get("lat_world_native"), "lat_sri24": m.get("lat_world_sri24"),
                      "tumor_vol_ratio_vs_det": m.get("tumor_vol_ratio_vs_det"),
                      "reg_seq": m.get("registro", {}).get("secuencia"),
                      "errores": " | ".join(m.get("errores", []))})
    escribe(f"{QC}/qc_sri24.csv", filas)
    return filas


def vols(m, z):
    v = float(np.prod(z)) / 1000
    return {"ET": round((m == 4).sum() * v, 2), "TC": round(np.isin(m, [1, 4]).sum() * v, 2),
            "WT": round((m > 0).sum() * v, 2)}


def seg():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out_png = f"{QC}/seg_png"; os.makedirs(out_png, exist_ok=True)
    filas = []
    for pid in ids():
        f = {"ID": pid}
        nat = nib.load(f"{HUCA}/seg/{pid}/mask.nii.gz")
        mn = np.rint(np.asarray(nat.dataobj)).astype(np.uint8)
        for k, v in vols(mn, nat.header.get_zooms()[:3]).items(): f[f"nativo_{k}_ml"] = v
        d = f"{HUCA}/derivatives/sri24_input/{pid}"
        s = nib.load(f"{HUCA}/seg_sri24/{pid}/mask.nii.gz")
        ms = np.rint(np.asarray(s.dataobj)).astype(np.uint8)
        for k, v in vols(ms, s.header.get_zooms()[:3]).items(): f[f"sri24_{k}_ml"] = v
        meta = json.load(open(f"{d}/sri24_input.json"))
        det = meta["det"]
        f["det"] = det
        f["ratio_WT_sri24xdet_vs_nativo"] = round(f["sri24_WT_ml"] * det / max(1e-6, f["nativo_WT_ml"]), 3)
        f["ratio_ET_sri24xdet_vs_nativo"] = round(f["sri24_ET_ml"] * det / max(1e-6, f["nativo_ET_ml"]), 3)
        tw = np.asarray(nib.load(f"{d}/tumor.nii.gz").dataobj)   # nativo llevado con el afín
        for k, sel in (("WT", lambda m: m > 0), ("ET", lambda m: m == 4)):
            a, b = sel(tw), sel(ms)
            f[f"dice_{k}_nativoWarp_vs_sri24"] = round(float(2 * (a & b).sum() / max(1, a.sum() + b.sum())), 4)
        f["et_presente_sri24"] = bool((ms == 4).any())
        # componentes del WT (fragmentación) y fuera de cerebro
        bm = np.asarray(nib.load(f"{d}/brainmask.nii.gz").dataobj) > 0
        f["sri24_WT_fuera_cerebro_frac"] = round(float(((ms > 0) & ~bm).sum() / max(1, (ms > 0).sum())), 4)
        from scipy.ndimage import label
        lab, n = label(ms > 0)
        if n:
            tam = np.bincount(lab.ravel())[1:]
            f["sri24_WT_ncomp"] = int(n); f["sri24_WT_frac_comp_mayor"] = round(float(tam.max() / tam.sum()), 3)
        filas.append(f)
        ras = lambda a: a[::-1, ::-1, :]
        t1ce = ras(np.asarray(nib.load(f"{d}/{pid}_0001.nii.gz").dataobj))
        fl = ras(np.asarray(nib.load(f"{d}/{pid}_0003.nii.gz").dataobj))
        sg = ras(ms)
        c = np.argwhere(sg > 0).mean(0).astype(int) if (sg > 0).any() else np.array(sg.shape) // 2
        cortes = [("axial", lambda a: a[:, :, c[2]]), ("coronal", lambda a: a[:, c[1], :]),
                  ("sagital", lambda a: a[c[0], :, :])]
        fig, ax = plt.subplots(3, 4, figsize=(14, 10.5))
        for i, (nom, sl) in enumerate(cortes):
            for j, (img, t) in enumerate([(t1ce, "T1ce"), (t1ce, "T1ce + seg"), (fl, "FLAIR"), (fl, "FLAIR + seg")]):
                a = sl(img); A_ = ax[i, j]
                A_.imshow(a.T, cmap="gray", origin="lower", vmin=0,
                          vmax=np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1)
                if j in (1, 3):
                    sgl = sl(sg).astype(float)
                    A_.imshow(np.ma.masked_equal(sgl, 0).T, origin="lower", cmap="jet", alpha=0.45, vmin=0, vmax=4)
                A_.set_title(f"{t} {nom}", fontsize=9); A_.set_xticks([]); A_.set_yticks([])
        ax[0, 0].text(2, 2, "R →", color="yellow", fontsize=9)
        fig.suptitle(f"{pid}  nnU-Net BAMF en SRI24 (NCR=1 azul, ED=2 verde, ET=4 rojo)  "
                     f"WT={f['sri24_WT_ml']} ml ET={f['sri24_ET_ml']} ml  "
                     f"Dice WT nativo→SRI24 vs SRI24={f['dice_WT_nativoWarp_vs_sri24']}", fontsize=10)
        fig.tight_layout(); fig.savefig(f"{out_png}/{pid}.png", dpi=80); plt.close(fig)
        print(f"  {pid}: WT nat {f['nativo_WT_ml']} / sri24 {f['sri24_WT_ml']} ml, "
              f"Dice WT {f['dice_WT_nativoWarp_vs_sri24']}, ET {f['dice_ET_nativoWarp_vs_sri24']}")
    escribe(f"{QC}/qc_seg.csv", filas)


if __name__ == "__main__":
    {"cobertura": cobertura, "sri24": sri24, "seg": seg}[sys.argv[1]]()
