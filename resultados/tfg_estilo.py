"""Sistema visual de figuras_TFGv3: un color y una forma por frente en TODAS las figuras."""
import os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
G = Path(os.environ["GTR_DATA"]).resolve(); OUT = Path(__file__).resolve().parents[1] / "resultados/figuras_TFGv3"
TINTA, T2, REJ, BANDA = "#1f1f1e", "#5c5b57", "#eeede9", "#f4f3ef"
GR = {"clinico": ("#52514e", "s", "Clínico (baseline)"), "anatomico": ("#1baf7a", "^", "Anatómico"),
      "radiomica": ("#8a3fa0", "P", "Radiómica"), "imagen": ("#2a78d6", "o", "Imagen"), "fusion": ("#eb6834", "D", "Fusión")}
FR = ["clinico", "anatomico", "radiomica", "imagen", "fusion"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 10.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": T2,
    "xtick.color": T2, "ytick.color": T2, "text.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .8, "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
    "axes.axisbelow": True, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlelocation": "left"})
co = lambda k: mt.FuncFormatter(lambda v, _: f"{v:.{k}f}".replace(".", ",").replace("-", "−"))
c = lambda x, k=3, s="": f"{x:{s}.{k}f}".replace(".", ",").replace("-", "−")
COM = {"en": "EN", "xgb": "XGB", "tabpfn": "TabPFN"}; MO = {"t1ce": "T1ce", "flair": "FLAIR", "ambas": "T1ce+FLAIR"}
AN = {"atlas": "atlas", "lit": "FastSurfer-LIT"}
def nom(n, m=True):
    p = n.split("_")
    if n == "baseline": s = "Baseline (EN)"
    elif p[0] == "anat": s = f"Anat. {AN[p[-1]]} · {COM[p[1]] if len(p) == 3 else 'XGB'}"
    elif p[0] == "radiomica": s = f"Radiómica {MO[p[2]]} · {COM[p[1]]}"
    else: s = ("Fusión " if p[0] == "fusion" else "") + f"{p[-2].upper().replace('VIT', 'ViT')} {MO[p[-1]]}"
    if m and n.endswith(("_flair", "_ambas")): s += " †"
    if m and n.startswith("fusion_cnn"): s += " ‡"
    return s
def guarda(f, n):
    for e in ("png", "pdf"):
        f.savefig(OUT / f"{n}.{e}", bbox_inches="tight", pad_inches=.12, **({"dpi": 300} if e == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}))
    plt.close(f); print(n)
def ley(fr=FR): return [Line2D([], [], color=GR[k][0], marker=GR[k][1], ls="", ms=6.5, label=GR[k][2]) for k in fr]
