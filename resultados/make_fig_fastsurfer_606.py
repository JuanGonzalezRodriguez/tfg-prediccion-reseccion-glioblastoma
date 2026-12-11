"""Figura TFG: parcelación FastSurfer en UPENN-GBM-00606_11, sin texto."""
import numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

R = "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort"
SID = "UPENN-GBM-00606_11"
SEG = "mri/aparc.DKTatlas+aseg.deep.withCC.mgz"
OUT = f"{R}/PROYECTO_GTR/resultados/figuras_TFG_final"


def lut_cmap():
    lut = {}
    for ln in open(f"{R}/fastsurfer/assets/FreeSurferColorLUT.txt"):
        p = ln.split()
        if len(p) >= 5 and p[0].isdigit():
            lut[int(p[0])] = tuple(int(x) / 255 for x in p[2:5])
    cols = np.zeros((max(lut) + 1, 4))
    for k, v in lut.items():
        cols[k] = (*v, 1)
    cols[0] = 0
    return ListedColormap(cols), len(cols)


def load(p):
    im = nib.load(p)
    return np.asarray(im.dataobj).astype(float), im.header.get_zooms()[:3]


def slices(t1, sg, c, zooms, margin=4):
    """Tres cortes (sag, cor, ax) recortados a la caja del anatómico."""
    out = []
    for a in range(3):
        sl = [slice(None)] * 3
        sl[a] = int(c[a])
        im, ov = np.rot90(t1[tuple(sl)]), np.rot90(sg[tuple(sl)])
        nz = np.argwhere(im > 0)
        (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
        r0, c0 = max(r0 - margin, 0), max(c0 - margin, 0)
        r1, c1 = min(r1 + margin, im.shape[0] - 1), min(c1 + margin, im.shape[1] - 1)
        im, ov = im[r0:r1 + 1, c0:c1 + 1], ov[r0:r1 + 1, c0:c1 + 1]
        dz = [z for i, z in enumerate(zooms) if i != a]   # (dx cols, dy filas) tras rot90
        out.append((im, ov, dz[0], dz[1]))
    return out


def compose(rows, vmaxs, cmap, mx, base, W=7.0, gap_mm=2.5):
    """Rejilla con escala física común (mm): todas las celdas de una columna"""
    size = lambda p: (p[0].shape[1] * p[2], p[0].shape[0] * p[3])   # (ancho, alto) mm
    cw = [max(size(r[j])[0] for r in rows) for j in range(3)]
    ch = max(size(p)[1] for r in rows for p in r)
    n = len(rows)
    tot_w, tot_h = sum(cw) + 2 * gap_mm, n * ch + (n - 1) * gap_mm
    H = W * tot_h / tot_w
    fig = plt.figure(figsize=(W, H), facecolor="white")
    for i, (row, vmax) in enumerate(zip(rows, vmaxs)):
        y0 = (n - 1 - i) * (ch + gap_mm)
        x0 = 0.0
        for j, (im, ov, dx, dy) in enumerate(row):
            ax = fig.add_axes([x0 / tot_w, y0 / tot_h, cw[j] / tot_w, ch / tot_h])
            ax.set_facecolor("black")
            w, h = size((im, ov, dx, dy))
            ext = (-w / 2, w / 2, -h / 2, h / 2)
            ax.imshow(im, cmap="gray", vmin=0, vmax=vmax, extent=ext,
                      interpolation="bilinear")
            ax.imshow(np.ma.masked_where(ov == 0, ov), cmap=cmap, vmin=0, vmax=mx,
                      alpha=0.55, extent=ext, interpolation="nearest")
            ax.set_xlim(-cw[j] / 2, cw[j] / 2); ax.set_ylim(-ch / 2, ch / 2)
            ax.set_aspect("auto"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            x0 += cw[j] + gap_mm
    fig.savefig(base + ".png", dpi=300, facecolor="white")
    fig.savefig(base + ".pdf", facecolor="white")
    plt.close(fig)
    print(base)


def main():
    cmap, mx = lut_cmap()
    # fila superior: antiguo (SRI24, skull-stripped)
    t_old, z_old = load(f"{R}/fastsurfer/output/{SID}/mri/orig.mgz")
    s_old, _ = load(f"{R}/fastsurfer/output/{SID}/{SEG}")
    c_old = np.argwhere(s_old > 0).mean(0).astype(int)
    top = slices(t_old, s_old, c_old, z_old)
    vmax_old = np.percentile(t_old[t_old > 0], 99)

    # fila inferior: T1_n4 nativo con cráneo
    t_n4, z_n4 = load(f"{R}/hucalike/derivatives/fastsurfer_input/{SID}/T1_n4.nii.gz")
    vmax_n4 = np.percentile(t_n4[t_n4 > 0], 99)
    s_std, _ = load(f"{R}/fastsurfer_native/output/{SID}/{SEG}")
    c_new = np.argwhere(s_std > 0).mean(0).astype(int)

    bots = {}
    for tag, seg_root in (("estandar", "fastsurfer_native"), ("lit", "fastsurfer_lit")):
        sg, _ = load(f"{R}/{seg_root}/output/{SID}/{SEG}")
        bots[tag] = slices(t_n4, sg, c_new, z_n4)
        compose([top, bots[tag]], [vmax_old, vmax_n4], cmap, mx,
                f"{OUT}/fig_fastsurfer_{tag}_{SID}")
    compose([top, bots["estandar"], bots["lit"]], [vmax_old, vmax_n4, vmax_n4],
            cmap, mx, f"{OUT}/fig_fastsurfer_estandar_y_lit_{SID}")


if __name__ == "__main__":
    main()
