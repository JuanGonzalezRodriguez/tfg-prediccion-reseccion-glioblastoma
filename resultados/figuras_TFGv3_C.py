#!/usr/bin/env python3
"""figuras_TFGv3, Parte C (Grad-CAM, fracción en el tumor, IG)."""
from tfg_estilo import *
import json, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
I = G / "interpretabilidad"; Z = np.load(I / "cortes.npz"); SEL = json.loads((I / "pacientes.json").read_text())
Q = pd.read_csv(OUT / "datos/fraccion_resumen.csv"); Fp = pd.read_csv(OUT / "datos/fraccion_por_paciente.csv"); Fp = Fp[Fp.clase == "no_gtr"].set_index(["modelo", "ID"])
M = ["fusion_fm_ambas", "fm_t1ce", "cnn_t1ce", "fusion_vit_t1ce"]; fr = lambda m: "fusion" if m.startswith("fusion") else "imagen"
CAL = LinearSegmentedColormap.from_list("cal", [(1, .42, .05, 0), (1, .42, .05, .45), (1, .85, .3, .85)]); DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#ffffff", "#d03b3b"])
gir = lambda a: np.rot90(a)
def fondo(a, p):
    g, cr = Z["img_" + p], Z["cer_" + p]; lo, hi = np.percentile(g[cr], [1, 99.7]); v = np.where(cr, np.clip((g - lo) / (hi - lo), 0, 1), 0)
    a.imshow(gir(v), cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
def rec(a, p):
    c = gir(Z["cer_" + p]); ys, xs = np.where(c); a.set_xlim(xs.min() - 4, xs.max() + 4); a.set_ylim(ys.max() + 4, ys.min() - 4)
tit = {"GTR": "UPENN, GTR", "no-GTR": "UPENN, no-GTR", "HUCA-024": "HUCA-024, no-GTR"}

def panel(nombre, ms, modo, titulo, sub, pie, leg):
    f, ax = plt.subplots(len(ms), 3, figsize=(6.4, 2.05 * len(ms) + .7), squeeze=False); f.subplots_adjust(hspace=.3, wspace=.04, top=.90 if len(ms) > 2 else .80, left=.13)
    for i, m in enumerate(ms):
        for j, (k, p) in enumerate(SEL.items()):
            a = ax[i, j]; fondo(a, p); cr = Z["cer_" + p]
            if modo == "cam":
                a.imshow(np.ma.masked_where(~gir(cr), gir(Z[f"cam_{m}_{p}"])), cmap=CAL, vmin=0, vmax=1, interpolation="bilinear")
                t2 = f"P(no-GTR) {c(float(Z[f'p_{m}_{p}']), 2)}\nen tumor {c(100 * Fp.f_cerebro[(m, p)], 0)} %"
            else:
                v = Z[f"ig_{m}_{p}"]; s = np.percentile(np.abs(v[cr]), 99.5); al = np.where(cr, np.clip(np.abs(v) / s, 0, 1) ** .7, 0)
                col = np.where((v > 0)[..., None], (.95, .35, .3), (.35, .65, 1.)); a.imshow(gir(np.dstack([col, al])), interpolation="nearest"); t2 = f"P(no-GTR) {c(float(Z[f'p_{m}_{p}']), 2)}\n|IG| en tumor {c(100 * float(Z[f'igf_{m}_{p}']), 0)} %"
            a.contour(gir(Z["tum_" + p]).astype(float), [.5], colors="#1baf7a", linewidths=1.2); rec(a, p)
            a.set_xlabel(t2, fontsize=7, labelpad=3)
            if i == 0: a.set_title(tit[k] + "\n" + p.replace("UPENN-GBM-", "").replace("HUCA-024", " "), fontsize=8.5, loc="center", pad=5)
            if j == 0: a.set_ylabel(nom(m).replace("T1ce+FLAIR", "T1ce\n+FLAIR").replace("Fusión ", "Fusión\n"), fontsize=8.5, color=TINTA, rotation=0, ha="right", va="center", labelpad=8, weight="bold")
    f.suptitle(titulo, x=-.02, ha="left", weight="bold", fontsize=10.5, y=1.0); f.text(-.02, .968 if len(ms) > 2 else .925, sub, fontsize=8, color=T2)
    f.legend(handles=leg, loc="upper center", bbox_to_anchor=(.5, .085 if len(ms) > 2 else .06), ncol=3); f.text(.5, .05 if len(ms) > 2 else -.005, pie, ha="center", va="top", fontsize=7, color=T2); guarda(f, nombre)
if __name__ == "__main__": panel("fig_gradcam_panel", M, "cam", "Grad-CAM hacia no-GTR: los mapas no se concentran en el tumor", "Último mapa del encoder (FM y CNN) o tokens de entrada al último bloque (ViT), sobre T1ce axial.",
    "Corte axial de mayor área tumoral. Cada mapa se normaliza a su máximo en todo el volumen: no son comparables en magnitud.\nEl % «en tumor» es del volumen entero, restringido al cerebro. FM: el pooling descarta lo que queda fuera de la máscara, así\nque su activación externa no llega a la predicción. Casos UPENN: volumen tumoral mediano de su clase. Izquierda del paciente a la izquierda.",
    [Patch(color="#ff9a3c", label="Grad-CAM (no-GTR)"), Line2D([], [], color="#1baf7a", lw=1.4, label="tumor (máscara)")])
if __name__ == "__main__": panel("fig_ig_panel", ["cnn_t1ce", "fusion_vit_t1ce"], "ig", "Integrated Gradients hacia no-GTR (CNN y ViT)", "Rojo: empuja a no-GTR; azul: a GTR. Referencia: la propia imagen desenfocada (σ 10 vóxeles).",
    "FM omitido: su IG no converge (no cumple la completitud ni con 256 pasos). Suavizado 5×5×5 para la vista;\nescala por panel. El % es la fracción de |IG| dentro del tumor en el volumen entero.", [Patch(color="#f2594d", label="hacia no-GTR"), Patch(color="#59a6ff", label="hacia GTR"), Line2D([], [], color="#1baf7a", lw=1.4, label="tumor (máscara)")])

def fraccion(a, texto=True):
    n = len(M); ref = Q.ref.iloc[0]; a.axvline(ref, color=T2, lw=1, ls=(0, (4, 3)), zorder=1)
    for i, m in enumerate(M):
        k = GR[fr(m)]
        for cl, dy, tl in (("no_gtr", .13, "no-GTR"), ("gtr", -.17, "GTR")):
            r = Q[(Q.modelo == m) & (Q.clase == cl)].iloc[0]; y = n - 1 - i + dy
            a.plot([r.lo, r.hi], [y, y], color=k[0], lw=1.5, zorder=2, solid_capstyle="round", alpha=1 if cl == "no_gtr" else .55)
            a.plot(r.f, y, marker=k[1], color=k[0] if cl == "no_gtr" else "white", ms=7.5, mec="white" if cl == "no_gtr" else k[0], mew=.8 if cl == "no_gtr" else 1.4, zorder=3)
            if texto: a.text(1.02, y, f"{tl}: {c(100 * r.f, 1)} % ({c(r.f / r.ref, 1)}×)", transform=a.get_yaxis_transform(), va="center", fontsize=7.6, color=TINTA if cl == "no_gtr" else T2)
    a.set_yticks(range(n), [nom(m, False) for m in M][::-1]); a.set_ylim(-.6, n - .25); a.set_xlim(0, .2); a.set_xticks([0, .05, .1, .15, .2]); a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{100 * v:.0f} %")); a.grid(axis="x", color=REJ, lw=.6); a.tick_params(length=0); a.spines["left"].set_visible(False)
    a.text(ref + .003, n - .42, f"mapa uniforme {c(100 * ref, 1)} %", fontsize=7.5, color=T2, va="center"); a.set_xlabel("Fracción del Grad-CAM dentro del tumor")
LF = [Line2D([], [], marker="o", ls="", color="#52514e", ms=7, label="relleno: hacia no-GTR"), Line2D([], [], marker="o", ls="", mfc="white", mec="#52514e", mew=1.4, ms=7, label="hueco: hacia GTR")]
if __name__ == "__main__":
    f, a = plt.subplots(figsize=(5, 3.1)); fraccion(a); a.set_title("Hacia no-GTR, cerca de un mapa uniforme", pad=12)
    f.legend(handles=ley(["imagen", "fusion"]) + LF, loc="upper center", bbox_to_anchor=(.55, -.04), ncol=2)
    f.text(.55, -.21, "Media e IC95 bootstrap sobre los 86 del test, dentro del cerebro. ×: respecto al mapa uniforme (volumen tumoral / cerebral).\nHacia GTR, Fusión FM (2,9×) y CNN (2,1×) sí se concentran en parte. Techo por la resolución del mapa: 33 % (FM, ViT) y 55 % (CNN).\nFM: el pooling ya descarta lo que cae fuera del tumor; esta fracción mide dónde responden sus canales, no qué celdas llegan a la salida.", ha="center", va="top", fontsize=7, color=T2); guarda(f, "fig_fraccion_tumor")
