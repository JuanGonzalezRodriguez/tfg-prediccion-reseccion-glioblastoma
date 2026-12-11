#!/usr/bin/env python3
"""figuras_TFGv3, Partes D (SHAP) y E (resumen). Solo lee interpretabilidad/ y datos/."""
from tfg_estilo import *
import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import figuras_TFGv3_C as FC
I = G / "interpretabilidad"
DER = {"vol_WT_ml": "Volumen", "log1p_vol_WT_ml": "Volumen", "cbrt_vol_WT_ml": "Volumen", "Age_at_scan_years": "Edad", "side_R": "Lado", "side_bilateral": "Lado", "sexo_M": "Sexo (varón)"}
REG = {"ifg_oper_tri": "IFG oper./triang.", "ventriculos_laterales": "ventr. laterales", "paracentral": "paracentral", "palido": "pálido", "stg_post_conv": "STG posterior", "supramarginal": "supramarginal", "postcentral": "postcentral", "talamo": "tálamo", "caudado": "caudado", "precentral": "precentral", "cuerpo_calloso": "cuerpo calloso", "putamen": "putamen", "hipocampo": "hipocampo", "insula": "ínsula", "angular": "angular", "tronco_encefalico": "tronco"}
def bon(s):
    if s in DER: return DER[s]
    if s.startswith("T1GD_"):
        p = s[5:].split("_"); return p[0] + " · " + " ".join(p[2:]) + (f" ({p[1]})" if p[1] != "original" else "")
    for k, v in sorted(REG.items(), key=lambda t: -len(t[0])):
        if s.startswith(k): s = v + s[len(k):]; break
    for a_, b_ in (("_ipsi", " ipsi"), ("_contra", " contra"), ("_d_minima_mm", ", dist. mínima"), ("_d_centroide_mm", ", dist. centroide"), ("_frac_invadida", ", fracción invadida"), ("_", " ")): s = s.replace(a_, b_)
    return s
def carga(n):
    z = np.load(I / f"shap_{n}.npz"); S, X, cols = z["S"], z["X"].astype(float), list(z["cols"]); D = {}
    for j, k in enumerate(cols):
        g = bon(k)
        if g in D and k not in DER: g = g + " *"
        D.setdefault(g, [np.zeros(len(S)), None]); D[g][0] = D[g][0] + S[:, j]
        if D[g][1] is None: D[g][1] = X[:, j].copy()
        if k == "side_bilateral": D[g][1] = np.where(X[:, j] > 0, .5, X[:, cols.index("side_R")])
    t = pd.DataFrame({"var": list(D), "imp": [np.abs(v[0]).mean() for v in D.values()]}).sort_values("imp", ascending=False, ignore_index=True)
    return D, t, str(z["escala"]), z["y"]
def enjambre(v, w, n=60):
    """Desplazamiento vertical tipo beeswarm por densidad en bins."""
    b = np.round((v - v.min()) / (np.ptp(v) + 1e-12) * n); off = np.zeros(len(v))
    for k in np.unique(b):
        i = np.where(b == k)[0]; i = i[np.argsort(v[i])]; off[i] = ((np.arange(len(i)) + 1) // 2) * np.where(np.arange(len(i)) % 2, 1, -1)
    return off * min(w, .4 / max(1, np.abs(off).max()))
def bee(a, n, top=15, fs=8, nombre_x=True):
    D, t, esc, y = carga(n); t = t.head(top); fr = pd.read_csv(OUT / "datos/delta_pareado_34.csv").set_index("modelo").frente[n]; base = GR[fr][0]
    cm = LinearSegmentedColormap.from_list("f", ["#e2e0da", base, {"clinico": "#1b1a18", "anatomico": "#0b5a3c", "radiomica": "#43164f"}[fr]] if fr != "clinico" else ["#d8d6cf", "#8f8d88", "#1b1a18"])
    a.axvline(0, color=T2, lw=.9, zorder=1)
    for i, r in t.iterrows():
        s, x = D[r["var"]]; k = len(t) - 1 - i; q = pd.Series(x).rank(pct=True).to_numpy(); q = (q - q.min()) / (np.ptp(q) or 1)
        a.scatter(s, k + enjambre(s, .07), c=cm(q), s=11, ec="none", zorder=3)
        a.text(1.02, k, c(r.imp, 2 if r.imp >= .1 else 3), transform=a.get_yaxis_transform(), va="center", fontsize=fs - .5, color=T2)
    a.text(1.02, len(t) - .25, "media |SHAP|", transform=a.get_yaxis_transform(), fontsize=fs - .8, weight="bold", va="center")
    a.set_yticks(range(len(t)), list(t["var"])[::-1], fontsize=fs, color=TINTA); a.set_ylim(-.6, len(t) - .05); a.tick_params(length=0); a.spines["left"].set_visible(False); a.grid(axis="x", color=REJ, lw=.6)
    a.xaxis.set_major_formatter(co(2)); a.xaxis.set_major_locator(mt.MaxNLocator(5))
    if nombre_x: a.set_xlabel(f"SHAP ({esc}):  ← hacia GTR    |    hacia no-GTR →")
    return cm, t, D, esc
METH = {"baseline": "SHAP lineal exacto (coef. × valor); columnas derivadas sumadas en sus 4 variables", "anat_atlas": "TreeSHAP exacto (XGB, 111 columnas)",
        "anat_tabpfn_atlas": "KernelSHAP (512 muestras, 30 variables por paciente, fondo 8 pacientes): aproximado", "radiomica_tabpfn_t1ce": "KernelSHAP (512 muestras, fondo 8 pacientes) sobre sus variables mRMR",
        "radiomica_xgb_t1ce": "TreeSHAP exacto sobre sus 107 columnas (las mRMR + clínicas)"}
def main():
    for n, meth in METH.items():
        if not (I / f"shap_{n}.npz").exists(): print("FALTA", n); continue
        D, t0, *_ = carga(n); k = min(15, len(t0)); f, a = plt.subplots(figsize=(5.2, .36 * k + 1.1)); cm, t, D, esc = bee(a, n)
        a.set_title(f"{nom(n)}: qué empuja a no-GTR", pad=16)
        h = f.get_figheight() * a.get_position().height
        ca = a.inset_axes([.3, -.62 / h, .4, .08 / h]); cb = f.colorbar(ScalarMappable(cmap=cm), cax=ca, orientation="horizontal"); cb.set_ticks([0, 1], labels=["valor bajo", "valor alto"]); cb.outline.set_visible(False); ca.tick_params(length=0)
        a.text(.5, -1.0 / h, f"{meth}.\nCada punto es un paciente del test (86)." + (" Lado: izq. claro, der. oscuro, bilateral medio." if n == "baseline" else ""), transform=a.transAxes, ha="center", va="top", fontsize=7, color=T2)
        guarda(f, f"fig_shap_{n}"); t0.to_csv(OUT / f"datos/shap_importancia_{n}.csv", index=False)
    if not (I / "shap_anat_tabpfn_atlas.npz").exists(): return
    f, ax = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw=dict(width_ratios=[1, 1], wspace=.95)); FC.fraccion(ax[0]); ax[0].set_title("Imagen: hacia no-GTR, cerca de un mapa uniforme", fontsize=9.5, pad=14)
    n1, n2 = "baseline", "anat_tabpfn_atlas"; ax[1].axis("off"); p = ax[1].get_position(); h = p.height
    a1 = f.add_axes([p.x0, p.y0 + h * .68, p.width, h * .32]); bee(a1, n1, 4, 8, False); a1.set_title("Baseline clínico (EN)", fontsize=9.5, pad=14)
    a2 = f.add_axes([p.x0, p.y0, p.width, h * .44]); bee(a2, n2, 5, 8, False); a2.set_title("Anat. atlas · TabPFN (top 5)", fontsize=9.5, pad=10); a2.set_xlabel("SHAP:  ← hacia GTR  |  hacia no-GTR →  (log-odds arriba, probabilidad abajo)", fontsize=7.5)
    f.suptitle("Dónde miran las redes de imagen y qué usan los modelos tabulares", x=-.0, ha="left", weight="bold", fontsize=11.5, y=1.05)
    f.legend(handles=ley(["imagen", "fusion"]) + FC.LF, loc="upper center", bbox_to_anchor=(.27, -.02), ncol=4, columnspacing=1, handletextpad=.2)
    f.text(.5, -.1, "Izquierda: test de 86; hacia GTR, Fusión FM y CNN sí se concentran en parte (2,9× y 2,1×). El FM descarta por construcción lo externo al tumor en el pooling. Derecha: tono oscuro = valor alto.\nGrad-CAM y SHAP describen el modelo, no prueban causalidad; que ningún modelo supere al baseline se ve en fig_01 (todos los IC95 pareados incluyen 0 o quedan por debajo).", ha="center", va="top", fontsize=7, color=T2); guarda(f, "fig_resumen_historia")
if __name__ == "__main__": main()
