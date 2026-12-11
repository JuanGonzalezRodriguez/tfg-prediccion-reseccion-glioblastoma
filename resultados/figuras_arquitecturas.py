#!/usr/bin/env python3
"""Diagramas de arquitectura (CNN, ViT, FM) para el TFG, con el sistema visual de tfg_estilo."""
import os
from pathlib import Path
os.environ.setdefault("GTR_DATA", str(Path(__file__).resolve().parents[2]))
import numpy as np
import nibabel as nib
import tfg_estilo as E
from tfg_estilo import plt, TINTA, T2
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, Circle
from matplotlib.colors import to_rgb

OUT = Path(__file__).resolve().parents[1] / "resultados/figuras_TFG_final"
SID = "UPENN-GBM-00606_11"
CLS = E.G / f"hucalike/derivatives/sri24_input/{SID}/cls"
AZUL = E.GR["imagen"][0]
GRIS = "#b9b8b3"
TUMOR = "#c2413b"
FS = 7.2   # cuerpo del texto de las figuras


def mezcla(c, f):
    """Aclara (f>0, hacia blanco) u oscurece (f<0, hacia negro) un color."""
    c = np.array(to_rgb(c))
    return tuple(c + (1 - c) * f) if f >= 0 else tuple(c * (1 + f))


def cubo(ax, x, y, w, h, d, col, hatch=None, ec=None, z=2):
    """Prisma con la cara frontal w×h centrada en y; profundidad d hacia arriba-derecha."""
    ox, oy = .55 * d, .42 * d
    ec = ec or mezcla(col, -.35)
    y0 = y - h / 2
    caras = [([(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)], mezcla(col, .35)),
             ([(x, y0 + h), (x + w, y0 + h), (x + w + ox, y0 + h + oy), (x + ox, y0 + h + oy)], mezcla(col, .6)),
             ([(x + w, y0), (x + w + ox, y0 + oy), (x + w + ox, y0 + h + oy), (x + w, y0 + h)], mezcla(col, .05))]
    for pts, fc in caras:
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=.6, hatch=hatch, zorder=z, joinstyle="round"))
    return x + w + ox, y0 + h + oy


def corte(nombre, mascara=False):
    """Corte axial por el centroide del tumor de la caja de entrada real del modelo."""
    t = np.asarray(nib.load(CLS / "tumor.nii.gz").dataobj)
    z = int(np.argwhere(t > 0).mean(0)[2])
    if mascara:
        return np.rot90(t[:, :, z] > 0)
    a = np.asarray(nib.load(CLS / f"{SID}_{nombre}.nii.gz").dataobj).astype(float)[:, :, z]
    lo, hi = np.percentile(a[a > 0], [.5, 99.5])
    return np.rot90(np.clip((a - lo) / (hi - lo), 0, 1) * (a > 0))


def pila(ax, x, y, h, imgs, d=.55, rejilla=None, cmap="gray"):
    """Volumen de entrada: cortes reales apilados con desplazamiento oblicuo."""
    w = h * imgs[0].shape[1] / imgs[0].shape[0]
    n = len(imgs)
    for k, im in reversed(list(enumerate(imgs))):
        dx, dy = .55 * d * k / max(n - 1, 1), .42 * d * k / max(n - 1, 1)
        ext = (x + dx, x + dx + w, y - h / 2 + dy, y + h / 2 + dy)
        ax.add_patch(Rectangle((ext[0], ext[2]), w, h, fc="black", ec=GRIS, lw=.6, zorder=3 + 2 * (n - k)))
        ax.imshow(im, cmap=cmap, extent=ext, zorder=3.5 + 2 * (n - k), interpolation="bilinear",
                  vmin=0, vmax=1)
    if rejilla:   # rejilla de parches sobre la cara frontal
        nx, ny = rejilla
        for i in range(1, nx):
            ax.plot([x + w * i / nx] * 2, [y - h / 2, y + h / 2], color="white", lw=.55, alpha=.85, zorder=20)
        for j in range(1, ny):
            ax.plot([x, x + w], [y - h / 2 + h * j / ny] * 2, color="white", lw=.55, alpha=.85, zorder=20)
    return x + w + .55 * d


def flecha(ax, x0, x1, y, txt=None, dy=.18, col=T2, **kw):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=.9,
                                                       shrinkA=0, shrinkB=0, mutation_scale=7), zorder=30)
    if txt:
        ax.text((x0 + x1) / 2, y + dy, txt, ha="center", va="bottom", fontsize=FS - .8, color=T2,
                linespacing=1.15, **kw)


def caja(ax, x, y, w, h, txt, fc, ec=None, col=TINTA, fs=FS, bold=False, r=.08):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or mezcla(fc, -.3), lw=.7, zorder=5))
    ax.text(x + w / 2, y, txt, ha="center", va="center", fontsize=fs, color=col, zorder=6,
            weight="bold" if bold else "normal", linespacing=1.2)


def puntos(ax, x, y, col=T2):
    for k in (-1, 0, 1):
        ax.add_patch(Circle((x, y + k * .07), .022, fc=col, ec="none", zorder=5))


def vector(ax, x, y, n_vis, lado, col, cls_top=None):
    """Vector de características como columna de celdas, con puntos suspensivos en medio."""
    h = n_vis * lado
    y0 = y + h / 2
    for i in range(n_vis):
        if i == n_vis // 2:
            puntos(ax, x + lado / 2, y0 - (i + .5) * lado)
            continue
        fc = cls_top if (cls_top and i == 0) else mezcla(col, .45)
        ax.add_patch(Rectangle((x, y0 - (i + 1) * lado), lado, lado, fc=fc, ec=mezcla(col, -.3), lw=.5, zorder=4))
    return x + lado


def salida(ax, x, y, fn="σ", txt="P(no-GTR)"):
    ax.add_patch(Circle((x + .24, y), .24, fc="white", ec=TINTA, lw=.9, zorder=6))
    ax.text(x + .24, y, fn, ha="center", va="center", fontsize=FS + 1, zorder=7)
    xr = x + .48
    flecha(ax, xr, xr + .5, y)
    ax.text(xr + .58, y, txt, ha="left", va="center", fontsize=FS + .5, weight="bold", color=TINTA)


def etiqueta(ax, x, y, l1, l2=None, l3=None):
    ax.text(x, y, l1, ha="center", va="top", fontsize=FS - .3, color=TINTA, weight="bold")
    for k, l in enumerate((l2, l3), 1):
        if l:
            ax.text(x, y - .3 * k, l, ha="center", va="top", fontsize=FS - 1, color=T2)


def llave(ax, x0, x1, y, txt, col=T2):
    """Corchete horizontal por encima de un grupo, con su texto."""
    ax.plot([x0, x0, x1, x1], [y - .1, y, y, y - .1], color=col, lw=.8, zorder=1, solid_capstyle="round")
    ax.text((x0 + x1) / 2, y + .1, txt, ha="center", va="bottom", fontsize=FS - .6, color=col, linespacing=1.25)


def lienzo(w_u, h_u, ancho_in=7.0, y0=0.0):
    f = plt.figure(figsize=(ancho_in, ancho_in * (h_u - y0) / w_u))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_u); ax.set_ylim(y0, h_u); ax.set_aspect("equal"); ax.axis("off")
    return f, ax


def guarda(f, n):
    for e in ("png", "pdf"):
        f.savefig(OUT / f"{n}.{e}", bbox_inches="tight", pad_inches=.04,
                  **({"dpi": 300} if e == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}))
    plt.close(f)
    print(OUT / n)


def tam(s, smax=192, hmax=2.7, g=.6):   # lado espacial -> altura en el dibujo
    return hmax * (s / smax) ** g


def anch(c):   # canales -> grosor en el dibujo
    return .055 * c ** .5


ENTRADA = ("C", "160×192×160", "entrada")
NOTA_C = "C = 1 (T1ce o FLAIR) o 2 (T1ce + FLAIR)"
NOTA_ET = "Bajo cada bloque: canales (negrita) y tamaño espacial"


def fig_cnn():
    f, ax = lienzo(20.2, 5.9, y0=.55)
    y = 3.0
    x = pila(ax, .1, y, 2.5, [corte("0001"), corte("0003")])
    YL = y - 1.6
    etiqueta(ax, 1.25, YL, *ENTRADA)
    xs = []
    S, C = [(80, 96), (40, 48), (20, 24), (10, 12)], [16, 32, 64, 128]
    x += .3
    for i, ((s1, s2), c) in enumerate(zip(S, C)):
        flecha(ax, x, x + .75, y)
        x += .95
        xr, _ = cubo(ax, x, y, anch(c), tam(s2), tam(s1) * .62, mezcla(AZUL, .1 * (3 - i)))
        xs.append((x, xr))
        etiqueta(ax, (x + xr) / 2, YL, f"{c}", f"{s1}×{s2}×{s1}")
        x = xr + .2
    llave(ax, xs[0][0] - .75, xs[-1][1], y + 1.95,
          "4 bloques convolucionales\nConv3d 3×3×3 · GroupNorm (8 grupos) · ReLU · MaxPool 2×2×2")
    flecha(ax, x, x + 1.9, y, "pooling")
    x += 2.05
    x = vector(ax, x, y, 9, .2, AZUL)
    etiqueta(ax, x - .1, YL, "128", "vector")
    flecha(ax, x + .15, x + 1.75, y, "lineal\n128 → 1")
    salida(ax, x + 1.85, y)
    guarda(f, "fig_arquitectura_cnn")


def fig_vit():
    f, ax = lienzo(21.0, 6.6, y0=.45)
    y = 3.15
    x = pila(ax, .1, y, 2.5, [corte("0001"), corte("0003")], rejilla=(5, 6))
    YL = y - 1.6
    etiqueta(ax, 1.25, YL, *ENTRADA)
    flecha(ax, x + .25, x + 2.75, y)
    ax.text(x + 1.5, y - .15, "parches\n32×32×32", ha="center", va="top",
            fontsize=FS - .8, color=T2, linespacing=1.15)
    x += 2.9
    lado, NAR = .24, E.GR["fusion"][0]
    vector(ax, x, y, 9, lado, AZUL, cls_top=mezcla(NAR, .15))
    ax.text(x - .08, y + 4 * lado, "CLS", ha="right", va="center", fontsize=FS - 1.2,
            color=mezcla(NAR, -.25), weight="bold")
    ax.text(x + lado / 2, y + 4.5 * lado + .1, "+ posición", ha="center", va="bottom", fontsize=FS - 1, color=T2)
    etiqueta(ax, x + lado / 2, YL, "151 × 128", "CLS + 150 parches", "(5×6×5)")
    x += lado
    flecha(ax, x + .35, x + 1.05, y)
    x0, w, h = x + 1.2, 6.3, 3.9
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.18",
                                fc=mezcla(AZUL, .9), ec=mezcla(AZUL, .2), lw=.9, zorder=2))
    pasos = [("Autoatención multicabeza (4 cabezas)", .55), ("⊕ residual", 1), ("LayerNorm", .92),
             ("Feed-forward 128 → 256 → 128, ReLU", .55), ("⊕ residual", 1), ("LayerNorm", .92)]
    hy, paso = .46, .6
    ys = [y - h / 2 + .38 + i * paso for i in range(6)]
    for yy, (t, fc) in zip(ys, pasos):
        if fc == 1:
            ax.text(x0 + w / 2, yy, t, ha="center", va="center", fontsize=FS - .9, color=T2, zorder=6)
        else:
            caja(ax, x0 + .3, yy, w - .6, hy, t, mezcla(AZUL, fc), fs=FS - .6)
    for a, b in zip(ys[:-1], ys[1:]):
        ga = hy / 2 if pasos[ys.index(a)][1] != 1 else .12
        gb = hy / 2 if pasos[ys.index(b)][1] != 1 else .12
        ax.annotate("", (x0 + w / 2, b - gb), (x0 + w / 2, a + ga),
                    arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=.7, mutation_scale=5,
                                    shrinkA=0, shrinkB=0), zorder=4)
    ax.text(x0 + w / 2, y + h / 2 + .12, "Codificador Transformer  × 4 capas", ha="center", va="bottom",
            fontsize=FS - .2, weight="bold", color=mezcla(AZUL, -.35))
    x = x0 + w
    flecha(ax, x + .15, x + 1.3, y, "token\nCLS")
    x += 1.45
    caja(ax, x, y, 1.6, .48, "LayerNorm", "white", ec=GRIS, fs=FS - .5)
    x += 1.6
    flecha(ax, x + .15, x + 2.15, y, "lineal\n128 → 1")
    salida(ax, x + 2.25, y)
    guarda(f, "fig_arquitectura_vit")


def fig_fm():
    f, ax = lienzo(24.0, 9.0, y0=2.85)
    y = 5.5
    x = pila(ax, .1, y, 2.5, [corte("0001"), corte("0003")])
    YL = y - 1.55
    etiqueta(ax, 1.25, YL, *ENTRADA)
    S = [(160, 192), (80, 96), (40, 48), (20, 24), (10, 12), (5, 6)]
    C, B = [32, 64, 128, 256, 320, 320], [1, 3, 4, 6, 6, 6]
    CONG = mezcla("#8f8e89", .25)
    xs = []
    x += .25
    for i, ((s1, s2), c, b) in enumerate(zip(S, C, B)):
        flecha(ax, x, x + .6, y)
        x += .75
        entrena = i >= 4
        cx = .1 if i == 0 else 0
        xr, _ = cubo(ax, x + cx, y, anch(c) * .85, tam(s2, hmax=2.5), tam(s1, hmax=2.5) * .5,
                     mezcla(AZUL, .05 * (5 - i)) if entrena else CONG, hatch=None if entrena else "////")
        xs.append((x, xr))
        etiqueta(ax, (x + xr) / 2, YL, f"{c}", f"{s1}×{s2}×{s1}", f"{b} bloque{'s' if b > 1 else ''}")
        x = xr + (.75 if i == 0 else .3)
    llave(ax, xs[0][0] - .3, xs[3][1] + .1, y + 1.75, "etapas 1–4: congeladas")
    llave(ax, xs[4][0] - .1, xs[5][1] + .1, y + 1.75, "etapas 5–6: ajustadas", col=mezcla(AZUL, -.2))
    ax.text((xs[0][0] + xs[5][1]) / 2, y + 2.3,
            "Codificador ResEnc-L preentrenado (MAE autosupervisado)  ·  90,1 M parámetros\n"
            "etapas de bloques residuales (Conv3d 3×3×3 · InstanceNorm · LeakyReLU), reducción ×2 por etapa",
            ha="center", va="bottom", fontsize=FS - .5, color=TINTA, linespacing=1.35)
    # pooling y cabeza
    flecha(ax, x - .2, x + 1.7, y, "pooling")
    x = vector(ax, x + 1.85, y, 9, .2, AZUL)
    etiqueta(ax, x - .1, YL, "320", "vector")
    flecha(ax, x + .15, x + 1.75, y, "lineal\n320 → 1")
    salida(ax, x + 1.85, y, fn="σ")
    guarda(f, "fig_arquitectura_fm")


if __name__ == "__main__":
    fig_cnn(); fig_vit(); fig_fm()
