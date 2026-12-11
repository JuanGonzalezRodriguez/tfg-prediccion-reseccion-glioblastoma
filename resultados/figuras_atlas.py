#!/usr/bin/env python3
import os
from pathlib import Path
os.environ.setdefault("GTR_DATA", str(Path(__file__).resolve().parents[2]))
import numpy as np
import nibabel as nib
import tfg_estilo as E
from tfg_estilo import plt, TINTA
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

R = E.G
OUT = Path(__file__).resolve().parents[1] / "resultados/figuras_TFG_final"
SID = "UPENN-GBM-00606_11"

# (nombre en la leyenda, color, fuente, etiquetas)
EST = [
    ("Ventrículos laterales", "#3b8bd9", "sub", [3, 14]),
    ("Cuerpo calloso", "#f2c14e", "cc", None),
    ("Caudado", "#e76f51", "sub", [5, 16]),
    ("Putamen", "#d1495b", "sub", [6, 17]),
    ("Globo pálido", "#8c2f39", "sub", [7, 18]),
    ("Tálamo", "#2a9d8f", "sub", [4, 15]),
    ("Tronco del encéfalo", "#7b6fd6", "sub", [8]),
    ("Giro precentral", "#1baf7a", "cort", [7]),
    ("Corteza frontal medial", "#a3d977", "cort", [25]),
    ("Giro postcentral", "#ff9f1c", "cort", [17]),
    ("Giro frontal inferior\n(opercular y triangular)", "#e056a0", "cort", [5, 6]),
    ("Ínsula", "#00b4d8", "cort", [2]),
    ("Giro temporal superior\nposterior", "#9d4edd", "cort", [10]),
    ("Giro supramarginal", "#b08968", "cort", [19, 20]),
]


def carga(p):
    im = nib.as_closest_canonical(nib.load(p))
    return np.asarray(im.dataobj), im


def mapa_etiquetas():
    sub, _ = carga(R / "atlas/labels_sri24/HarvardOxford-sub-maxprob-thr25-1mm_sri24.nii.gz")
    cor, _ = carga(R / "atlas/labels_sri24/HarvardOxford-cort-maxprob-thr25-1mm_sri24.nii.gz")
    cc, _ = carga(R / "atlas/structures/corpus_callosum.nii.gz")
    lab = np.zeros(sub.shape, np.uint8)
    # orden de pintado: corteza, luego subcortical, el cuerpo calloso encima
    orden = [i for i, e in enumerate(EST) if e[2] == "cort"] + \
            [i for i, e in enumerate(EST) if e[2] == "sub"] + [1]
    for i in orden:
        _, _, src, ls = EST[i]
        m = (cc > 0) if src == "cc" else np.isin(sub if src == "sub" else cor, ls)
        lab[m] = i + 1
    return lab


def cortes(lab):
    """Niveles elegidos por la propia anatomía del atlas (centroides en vóxeles RAS)."""
    cen = lambda k: np.argwhere(lab == k + 1).mean(0).astype(int)
    put, ven, tal = cen(3), cen(0), cen(5)
    zpre = int(np.percentile(np.argwhere(lab == 8)[:, 2], 80))   # giro precentral, nivel alto
    xm = lab.shape[0] // 2
    return [("ax", put[2]), ("ax", ven[2] + 6), ("ax", zpre),
            ("cor", tal[1]), ("sag", xm - 7)]


def plano(v, tipo, k):
    s = {"ax": v[:, :, k], "cor": v[:, k, :], "sag": v[k, :, :]}[tipo]
    return np.rot90(s)


def caja_cerebro(fondo):
    nz = np.argwhere(fondo > 0)
    return nz.min(0), nz.max(0)


def figura(fondo, lab, nombre, tumor=None):
    cmap = ListedColormap([(0, 0, 0, 0)] + [e[1] for e in EST])
    lo, hi = caja_cerebro(fondo)
    vmax = np.percentile(fondo[fondo > 0], 99.5)
    cs = cortes(lab)
    pad = 4
    f = plt.figure(figsize=(7.0, 4.3))
    gs = f.add_gridspec(2, 3, wspace=.03, hspace=.03, left=0, right=1, top=1, bottom=0)
    for n, (tipo, k) in enumerate(cs):
        ax = f.add_subplot(gs[n // 3, n % 3])
        ax.set_facecolor("black")
        a = plano(fondo, tipo, k); b = plano(lab, tipo, k)
        # recorte común: la caja del cerebro en los dos ejes del plano
        ejes = {"ax": (0, 1), "cor": (0, 2), "sag": (1, 2)}[tipo]
        c0, c1 = lo[ejes[0]] - pad, hi[ejes[0]] + pad   # columnas tras rot90
        r_n = a.shape[0]
        r0, r1 = r_n - 1 - (hi[ejes[1]] + pad), r_n - 1 - (lo[ejes[1]] - pad)
        sl = (slice(max(r0, 0), r1 + 1), slice(max(c0, 0), c1 + 1))
        a, b = a[sl], b[sl]
        L = 200
        ext = (-a.shape[1] / 2, a.shape[1] / 2, -a.shape[0] / 2, a.shape[0] / 2)
        ax.imshow(a, cmap="gray", vmin=0, vmax=vmax, extent=ext, interpolation="bilinear")
        ax.imshow(np.ma.masked_where(b == 0, b), cmap=cmap, vmin=0, vmax=len(EST), alpha=.62,
                  extent=ext, interpolation="nearest")
        if tumor is not None:
            t = plano(tumor, tipo, k)[sl]
            if t.any():
                yy = np.linspace(ext[3], ext[2], t.shape[0]); xx = np.linspace(ext[0], ext[1], t.shape[1])
                ax.contour(xx, yy, t.astype(float), levels=[.5], colors="black", linewidths=2.2)
                ax.contour(xx, yy, t.astype(float), levels=[.5], colors="white", linewidths=1.1)
        ax.set_xlim(-L / 2 * 1.0, L / 2 * 1.0); ax.set_ylim(-L / 2 * .9, L / 2 * .9)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    # leyenda en la sexta celda
    ax = f.add_subplot(gs[1, 2]); ax.axis("off")
    h = [Patch(fc=e[1], ec="none", label=e[0]) for e in EST]
    if tumor is not None:
        h.append(Line2D([], [], color="white", lw=1.4, label="Contorno del tumor",
                         path_effects=[pe.Stroke(linewidth=2.8, foreground="black"), pe.Normal()]))
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(.04, .5), fontsize=6.3, frameon=False,
              handlelength=1.1, handleheight=.9, labelspacing=.32, borderaxespad=0)
    for e in ("png", "pdf"):
        f.savefig(OUT / f"{nombre}.{e}", bbox_inches="tight", pad_inches=.03,
                  **({"dpi": 300} if e == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}))
    plt.close(f)
    print(OUT / nombre)


def main():
    lab = mapa_etiquetas()
    tpl, _ = carga(R / "atlas/sri24/sri24_spgr_brain_lps.nii.gz")
    figura(tpl.astype(float), lab, "fig_atlas_sri24_plantilla")
    t1gd, _ = carga(R.parent / f"NIfTI-files/images_structural/{SID}/{SID}_T1GD.nii.gz")
    tum, _ = carga(R / f"seg_sri24/output_nnunet/{SID}/mask.nii.gz")
    figura(t1gd.astype(float), lab, f"fig_atlas_sri24_{SID}", tumor=(tum > 0))


if __name__ == "__main__":
    main()
