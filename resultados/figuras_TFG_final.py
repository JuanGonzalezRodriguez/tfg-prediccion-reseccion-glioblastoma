#!/usr/bin/env python3
"""figuras_TFG_final: versiones para LaTeX del capítulo 7."""
import json
import tfg_estilo as E
from tfg_estilo import plt, mt, Line2D, TINTA, T2, REJ, BANDA, FR, co, c, MO, ley, G
import numpy as np, pandas as pd
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
OUT = E.OUT.parent / "figuras_TFG_final"; E.OUT = OUT; OUT.mkdir(exist_ok=True)
GR = E.GR; GR["clinico"] = (GR["clinico"][0], "s", "Modelo de referencia")
REF_TXT = "Modelo de referencia"
_nom0 = E.nom
def nom(n, m=True): return "Modelo de referencia (EN)" if n == "baseline" else _nom0(n, m)
E.nom = nom
guarda = E.guarda
A = pd.read_csv(OUT / "datos/tabla_A_upenn_completa.csv").set_index("modelo"); T = A[A.en_tfg].copy(); assert len(T) == 34
DV = pd.read_csv(OUT / "datos/desarrollo_hiperparametros.csv").set_index("modelo")
C = pd.read_csv(G / "huca/fase3/tablas/tabla_C_huca.csv", index_col=0); assert len(C) == 31 and set(C.index) <= set(T.index)
BASE, PREV, MDE = T.auroc["baseline"], 31 / 86, .21
ATL = {"anat_en_atlas": T.auroc["anat_en_atlas"], "anat_tabpfn_atlas": T.auroc["anat_tabpfn_atlas"]}

d = T.sort_values("d_auroc"); f, a = plt.subplots(figsize=(6.6, 8.0))
a.axvspan(-MDE, MDE, color=BANDA, lw=0, zorder=0); a.axvline(0, color=T2, lw=1)
for i, (n, r) in enumerate(d.iterrows()):
    k = GR[r.frente]; tr = a.get_yaxis_transform()
    if n == "baseline":
        a.plot(0, i, marker="s", color=k[0], ms=6.5); a.text(1.03, i, f"referencia ({c(BASE)})", transform=tr, va="center", fontsize=7.5, color=T2); continue
    a.plot([r.d_auroc_lo, r.d_auroc_hi], [i, i], color=k[0], lw=1.3, zorder=2, solid_capstyle="round")
    a.plot(r.d_auroc, i, marker=k[1], color=k[0], ms=6.5, mec="white", mew=.6, zorder=3)
    a.text(1.03, i, f"{c(r.d_auroc, 3, '+')} [{c(r.d_auroc_lo, 2, '+')}; {c(r.d_auroc_hi, 2, '+')}]", transform=tr, va="center", fontsize=7.5)
a.text(1.03, len(d) - .1, "Δ AUROC [IC95]", transform=a.get_yaxis_transform(), va="center", fontsize=8, weight="bold")
a.set_yticks(range(len(d)), [nom(n) for n in d.index]); a.set_ylim(-.8, len(d) + .2); a.set_xlim(-.35, .24)
a.tick_params(axis="both", length=0); a.spines["left"].set_visible(False); a.set_xticks([-.3, -.2, -.1, 0, .1, .2])
a.xaxis.set_major_formatter(co(1)); a.grid(axis="x", color=REJ, lw=.6); a.set_xlabel("Δ AUROC frente al Modelo de referencia (pareado, IC95 bootstrap)")
f.legend(handles=ley(FR[1:] + FR[:1]) + [Patch(color="#e9e8e3", label="± MDE (0,21)")], loc="upper center", bbox_to_anchor=(.5, .055), ncol=3, handletextpad=.3, columnspacing=1.1)
assert (d.index != "baseline").sum() == 33
guarda(f, "fig_01_forest_delta_referencia")

f, a = plt.subplots(figsize=(6.2, 5)); a.axhline(PREV, color=T2, lw=.9, ls=(0, (4, 3)))
a.axvline(BASE, color="#c9c8c3", lw=.9, zorder=1); a.axhline(T.auprc["baseline"], color="#c9c8c3", lw=.9, zorder=1)
for k in ("radiomica", "imagen", "fusion", "anatomico"):
    z = T[T.frente == k]; a.scatter(z.auroc, z.auprc, c=GR[k][0], marker=GR[k][1], s=52, ec="white", lw=.7, zorder=3)
a.scatter(BASE, T.auprc["baseline"], c=GR["clinico"][0], marker="s", s=110, ec="white", lw=1, zorder=5)
def et(n, dx, dy, ha="left", w="normal"):
    a.annotate(nom(n), (T.auroc[n], T.auprc[n]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, ha=ha, va="center", weight=w, arrowprops=dict(arrowstyle="-", color="#a9a8a3", lw=.5, shrinkB=5))
et("baseline", 20, -20, "left", "bold"); et("anat_tabpfn_atlas", 14, -30, "center"); et("fusion_fm_ambas", -8, 24, "center"); et("cnn_flair", 18, 16)
a.text(.748, PREV - .006, "suelo del AUPRC (prevalencia 0,360)", ha="right", va="top", fontsize=7.5, color=T2)
a.set_xlim(.47, .75); a.set_ylim(.34, .645); a.xaxis.set_major_formatter(co(2)); a.yaxis.set_major_formatter(co(2)); a.grid(color=REJ, lw=.6); a.tick_params(length=0)
a.set_xlabel("AUROC (no-GTR)"); a.set_ylabel("AUPRC (no-GTR)")
f.legend(handles=ley(), loc="upper center", bbox_to_anchor=(.52, .015), ncol=3, handletextpad=.2, columnspacing=1.1)
guarda(f, "fig_02_auroc_vs_auprc")

f, a = plt.subplots(figsize=(6.8, 4.4)); a.axvline(BASE, color=GR["clinico"][0], lw=1.1, zorder=1)
a.axvspan(min(ATL.values()), max(ATL.values()), color=GR["anatomico"][0], alpha=.18, lw=0, zorder=0)
for v in ATL.values(): a.axvline(v, color=GR["anatomico"][0], lw=1.1, ls=(0, (4, 2)), zorder=1)
filas = [(q, m) for q in ("fm", "cnn", "vit") for m in ("t1ce", "flair", "ambas")]; tr = a.get_yaxis_transform()
for i, (q, m) in enumerate(filas):
    y = 8 - i; x0, x1 = T.auroc[f"{q}_{m}"], T.auroc[f"fusion_{q}_{m}"]
    a.plot([x0, x1], [y, y], color=GR["fusion"][0], alpha=.38, lw=2, zorder=2)
    a.scatter(x0, y, c="white", ec=GR["imagen"][0], marker="o", s=52, lw=1.5, zorder=3); a.scatter(x1, y, c=GR["fusion"][0], marker="D", s=46, ec="white", lw=.8, zorder=4)
    a.text(1.09, y, c(x1 - x0, 3, "+"), transform=tr, va="center", ha="right", fontsize=8)
    if i % 3 == 1: a.text(-.27, y, {"fm": "FM", "cnn": "CNN", "vit": "ViT"}[q], transform=tr, va="center", ha="left", fontsize=9, weight="bold", color=T2)
    if i in (3, 6): a.plot([-.27, 1.09], [y + .5] * 2, transform=tr, color="#dddcd7", lw=.7, clip_on=False)
a.text(1.09, 8.55, "Δ", transform=tr, va="center", ha="right", fontsize=8.5, weight="bold")
a.text(BASE - .003, 9.25, f"Modelo de referencia {c(BASE)}", ha="right", va="center", fontsize=7.5, color=T2)
a.text(max(ATL.values()) + .003, 9.25, f"anatómico atlas\nEN {c(ATL['anat_en_atlas'])} · TabPFN {c(ATL['anat_tabpfn_atlas'])}", ha="left", va="center", fontsize=7.5, color=GR["anatomico"][0])
a.set_yticks([8 - i for i in range(9)], [MO[m] + (" †" if m != "t1ce" else "") + (" ‡" if q == "cnn" else "") for q, m in filas])
a.set_ylim(-.6, 9.8); a.set_xlim(.44, .80); a.tick_params(length=0); a.spines["left"].set_visible(False); a.xaxis.set_major_formatter(co(2)); a.grid(axis="x", color=REJ, lw=.6)
a.set_xlabel("AUROC (no-GTR), test de 86")
f.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=GR["imagen"][0], mew=1.5, ms=7, label="Imagen sola"), Line2D([], [], marker="D", ls="", color=GR["fusion"][0], ms=6.5, label="Fusión (imagen + tabular)"),
                  Line2D([], [], color=GR["clinico"][0], lw=1.1, label=REF_TXT), Line2D([], [], color=GR["anatomico"][0], lw=1.1, ls=(0, (4, 2)), label="Anatómico del atlas (tabular)")], loc="upper center", bbox_to_anchor=(.45, .0), ncol=2)
guarda(f, "fig_03_fusion_vs_sola")

orden = ["HUCA-" + x for x in ("011", "016", "018", "023", "036", "039", "024")]; rng = np.random.default_rng(42)
pan = [("Clínico y anatómico", ("clinico", "anatomico")), ("Radiómica", ("radiomica",)), ("Imagen", ("imagen",)), ("Fusión", ("fusion",))]
f, ax = plt.subplots(2, 2, figsize=(7.6, 5.6), sharex=True, sharey=True); f.subplots_adjust(hspace=.34, wspace=.1, top=.95)
for a, (t, fr) in zip(ax.flat, pan):
    ns = [n for n in C.index if T.frente[n] in fr]; a.axvspan(5.5, 6.5, color="#f1ede2", lw=0, zorder=0)
    off = dict(zip(ns, rng.permutation(np.linspace(-.22, .22, len(ns)))))
    for j, p in enumerate(orden):
        for n in ns:
            k = GR[T.frente[n]]; a.scatter(j + off[n], C.loc[n, p], marker=k[1], s=20, c=k[0], alpha=.8, ec="white", lw=.4, zorder=3)
        m = np.median(C.loc[ns, p]); a.plot([j - .34, j + .34], [m, m], color=TINTA, lw=1, zorder=4)
    r = C.loc[ns, "rango_024"]; a.set_title(f"{t} ({len(ns)} modelos)", fontsize=9, pad=15, weight="bold")
    a.text(0, 1.03, f"024 en primer lugar: {int((r == 1).sum())} de {len(ns)}", transform=a.transAxes, fontsize=7.8, color=T2)
    a.set_xlim(-.6, 6.55); a.set_ylim(-.04, .95); a.set_yticks([0, .25, .5, .75]); a.yaxis.set_major_formatter(co(2)); a.grid(axis="y", color=REJ, lw=.6); a.tick_params(length=0); a.set_xticks(range(7), [x[5:] for x in orden])
    a.text(6, .93, "no-GTR", ha="center", va="top", fontsize=7.5, weight="bold")
for a in ax[:, 0]: a.set_ylabel("P(no-GTR)")
for a in ax[1]: a.set_xlabel("Paciente (los seis primeros, GTR)")
f.legend(handles=ley() + [Line2D([], [], color=TINTA, lw=1, label="mediana")], loc="upper center", bbox_to_anchor=(.5, .02), ncol=6, handletextpad=.3, columnspacing=1)
guarda(f, "fig_04_validacion_externa")

f, a = plt.subplots(figsize=(6.2, 3.5)); bot = np.zeros(7)
for k in FR:
    v = np.array([sum(T.frente[n] == k and C.rango_024[n] == r for n in C.index) for r in range(1, 8)])
    a.bar(range(1, 8), v, bottom=bot, color=GR[k][0], width=.62, ec="white", lw=1.5, label=GR[k][2], zorder=2); bot += v
for r in range(7): a.text(r + 1, bot[r] + .15, int(bot[r]), ha="center", va="bottom", fontsize=8.5, weight="bold")
assert bot.sum() == 31; a.axhline(31 / 7, color=T2, lw=.8, ls=(0, (4, 3)), zorder=1); a.text(1.45, 31 / 7 + .12, "4,4 = esperado al azar por rango", fontsize=7.5, color=T2, ha="left")
a.set_xticks(range(1, 8), ["1\nmás P(no-GTR)"] + list("23456") + ["7\nmenos"]); a.set_ylim(0, 9.2); a.set_yticks([0, 2, 4, 6, 8]); a.tick_params(length=0); a.grid(axis="y", color=REJ, lw=.6); a.spines["left"].set_visible(False)
a.set_ylabel("Número de modelos"); a.set_xlabel("Rango de HUCA-024 (único no-GTR) entre los 7 pacientes")
a.text(1, .95, f"rango medio {c(C.rango_024.mean(), 2)} (azar: 4)", transform=a.transAxes, ha="right", fontsize=8, color=T2)
f.legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=5, handlelength=1, columnspacing=1.1)
guarda(f, "fig_05_rango_024")

REP = ["baseline", "anat_tabpfn_atlas", "radiomica_en_t1ce", "cnn_t1ce", "fusion_fm_ambas"]
def oof(n):
    o = pd.read_csv(G / ("vuelco/epimeteo" if "fm_" in n else "validacion_externa") / n / f"oof_{n}_sri24.csv").set_index("paciente_id"); return o.sort_index()
f, ax = plt.subplots(1, 2, figsize=(7.4, 3.7)); f.subplots_adjust(wspace=.28)
ax[0].plot([0, 1], [0, 1], color="#c9c8c3", lw=.9, ls=(0, (4, 3))); ax[1].axhline(PREV, color="#c9c8c3", lw=.9, ls=(0, (4, 3)))
ax[1].text(.98, PREV - .02, "prevalencia 0,360", ha="right", va="top", fontsize=7.5, color=T2); HL = []
for n in REP:
    o = oof(n); y, p = o.y_true.to_numpy(int), o.y_prob.to_numpy(float); assert len(o) == 86
    au, ap = roc_auc_score(y, p), average_precision_score(y, p); assert abs(au - T.auroc[n]) < 1e-12 and abs(ap - T.auprc[n]) < 1e-12
    k = GR[T.frente[n]]; ls = "-" if n != "baseline" else (0, (5, 1.5)); lw = 1.6 if n != "baseline" else 1.9
    fp, tp, _ = roc_curve(y, p); ax[0].plot(fp, tp, color=k[0], lw=lw, ls=ls, drawstyle="steps-post"); HL.append(Line2D([], [], color=k[0], lw=lw, ls=ls, label=f"{nom(n, False)}: AUROC {c(au)} · AUPRC {c(ap)}"))
    pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, color=k[0], lw=lw, ls=ls, drawstyle="steps-post")
for a, xl, yl in ((ax[0], "1 − especificidad", "Sensibilidad"), (ax[1], "Exhaustividad (sensibilidad)", "Precisión")):
    a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.02); a.set_aspect("equal"); a.grid(color=REJ, lw=.6); a.tick_params(length=0)
    a.xaxis.set_major_formatter(co(1)); a.yaxis.set_major_formatter(co(1)); a.set_xlabel(xl); a.set_ylabel(yl)
f.legend(handles=HL, loc="upper center", bbox_to_anchor=(.5, .04), ncol=2, fontsize=7.6, handlelength=2.2, columnspacing=1.5)
for a, l in zip(ax, "ab"): a.text(-.16, 1.04, l, transform=a.transAxes, fontsize=10, weight="bold")
guarda(f, "fig_roc_pr")

Dv = DV[DV.en_tfg]; f, a = plt.subplots(figsize=(5.0, 5.6)); lo_, hi_ = .47, .74
a.plot([lo_, hi_], [lo_, hi_], color=T2, lw=.9, ls=(0, (4, 3)), zorder=1); a.text(.712, .718, "y = x", fontsize=7.5, color=T2, ha="center", va="bottom", rotation=45, rotation_mode="anchor")
a.axhline(BASE, color="#c9c8c3", lw=.8, zorder=0)
for k in ("anatomico", "radiomica", "imagen", "fusion", "clinico"):
    z = Dv[Dv.frente == k]; a.scatter(z.score_cv_interna, z.auroc_test, c=GR[k][0], marker=GR[k][1], s=110 if k == "clinico" else 52, ec="white", lw=.7, zorder=3 if k != "clinico" else 5)
for n, dx, dy, ha in (("fm_flair", -8, -12, "right"), ("cnn_flair", 10, -4, "left"), ("fm_ambas", 10, 0, "left"), ("fm_t1ce", 10, 0, "left"), ("fusion_fm_ambas", -10, 8, "right"), ("anat_tabpfn_atlas", -10, 6, "right"), ("anat_lit", -8, -8, "right")):
    r = Dv.loc[n]; a.annotate(f"{nom(n, False)} ({c(r.brecha, 2, '+')})", (r.score_cv_interna, r.auroc_test), xytext=(dx, dy), textcoords="offset points", fontsize=7.3, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#a9a8a3", lw=.5, shrinkB=4))
a.set_xlim(.53, .74); a.set_ylim(lo_, hi_); a.set_aspect("equal"); a.xaxis.set_major_formatter(co(2)); a.yaxis.set_major_formatter(co(2)); a.grid(color=REJ, lw=.6); a.tick_params(length=0)
a.set_xlabel("AUROC en la CV interna (mejor configuración)"); a.set_ylabel("AUROC en el test de 86")
a.text(.735, BASE - .003, f"{REF_TXT}\nen test ({c(BASE)})", fontsize=7.2, color=T2, va="top", ha="right"); a.xaxis.set_major_locator(mt.MultipleLocator(.05)); a.yaxis.set_major_locator(mt.MultipleLocator(.05))
a.text(.735, .60, "bajo la diagonal:\nla CV interna\nsobrestimó el test", ha="right", va="top", fontsize=7.2, color=T2)
f.legend(handles=ley(), loc="upper center", bbox_to_anchor=(.53, .03), ncol=3, handletextpad=.2, columnspacing=1.1)
guarda(f, "fig_cv_vs_test")

import figuras_TFGv3_DE as DE
n = "anat_tabpfn_atlas"; D, t0, *_ = DE.carga(n); k = 15; f, a = plt.subplots(figsize=(5.2, .36 * k + 1.0)); cm, t, D, esc = DE.bee(a, n, k)
h = f.get_figheight() * a.get_position().height
ca = a.inset_axes([.3, -.62 / h, .4, .08 / h]); cb = f.colorbar(ScalarMappable(cmap=cm), cax=ca, orientation="horizontal"); cb.set_ticks([0, 1], labels=["valor bajo", "valor alto"]); cb.outline.set_visible(False); ca.tick_params(length=0)
guarda(f, "fig_shap_anat_tabpfn_atlas"); t0.to_csv(OUT / f"datos/shap_importancia_{n}.csv", index=False)

Z = np.load(G / "interpretabilidad/casos_cnn_t1ce.npz"); CAS = json.loads(str(Z["casos"]))
CAL = LinearSegmentedColormap.from_list("cal", [(1, .42, .05, 0), (1, .42, .05, .45), (1, .85, .3, .85)])
gir = lambda x: np.rot90(x)
f, ax = plt.subplots(2, 4, figsize=(7.4, 4.3)); f.subplots_adjust(hspace=.2, wspace=.06)
for j, (et_, p) in enumerate(CAS.items()):
    g, cr, tu = Z["img_" + p], Z["cer_" + p], Z["tum_" + p]; lo, hi = np.percentile(g[cr], [1, 99.7]); bg = np.where(cr, np.clip((g - lo) / (hi - lo), 0, 1), 0)
    ys, xs = np.where(gir(cr))
    for i in range(2):
        a = ax[i, j]; a.imshow(gir(bg), cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0:
            a.imshow(np.ma.masked_where(~gir(cr), gir(Z["cam_" + p])), cmap=CAL, vmin=0, vmax=1, interpolation="bilinear"); t2 = f"en tumor {c(100 * float(Z['camf_' + p]), 1)} % (unif. {c(100 * float(Z['ref_' + p]), 1)} %)"
        else:
            v = Z["ig_" + p]; s_ = np.percentile(np.abs(v[cr]), 99.5); al = np.where(cr, np.clip(np.abs(v) / s_, 0, 1) ** .7, 0)
            col = np.where((v > 0)[..., None], (.95, .35, .3), (.35, .65, 1.)); a.imshow(gir(np.dstack([col, al])), interpolation="nearest"); t2 = f"|IG| en tumor {c(100 * float(Z['igf_' + p]), 1)} %"
        a.contour(gir(tu).astype(float), [.5], colors="#1baf7a", linewidths=1.1); a.set_xlim(xs.min() - 4, xs.max() + 4); a.set_ylim(ys.max() + 4, ys.min() - 4)
        a.set_xlabel(t2, fontsize=6.8, labelpad=2)
        if i == 0: a.set_title(f"{et_.replace(', ', ' · ')}\n{p[10:15]}, P(no-GTR) = {c(float(Z['p_' + p]), 2)}", fontsize=7.6, loc="center", pad=4, weight="normal")
    if j == 0: ax[0, 0].set_ylabel("Grad-CAM\n(hacia no-GTR)", fontsize=8, color=TINTA, weight="bold"); ax[1, 0].set_ylabel("Integrated\nGradients", fontsize=8, color=TINTA, weight="bold")
f.legend(handles=[Patch(color="#ff9a3c", label="Grad-CAM hacia no-GTR"), Patch(color="#f2594d", label="IG: hacia no-GTR"), Patch(color="#59a6ff", label="IG: hacia GTR"), Line2D([], [], color="#1baf7a", lw=1.3, label="tumor (máscara nnU-Net)")], loc="upper center", bbox_to_anchor=(.5, .06), ncol=4, columnspacing=1, handlelength=1.3)
guarda(f, "fig_gradcam_ig_cnn_t1ce")

import figuras_TFGv3_C as FC
FC.nom = nom; FC.GR = GR
f, a = plt.subplots(figsize=(5, 3.1)); FC.fraccion(a)
f.legend(handles=ley(["imagen", "fusion"]) + FC.LF, loc="upper center", bbox_to_anchor=(.55, -.04), ncol=2); guarda(f, "fig_fraccion_tumor")
