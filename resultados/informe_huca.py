#!/usr/bin/env python3
"""RESULTADOS_HUCA.md. Solo lee OOF y huca/fase3."""
import json, os, shutil
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AU
from informe_vuelco import boot

G = Path(os.environ["GTR_DATA"]).resolve(); R = Path(__file__).resolve().parents[1]
F3 = G / "huca/fase3"; MODS = ("t1ce", "flair", "ambas")
TAB = ["baseline", "anat_en_atlas", "anat_atlas", "anat_tabpfn_atlas"] + [f"radiomica_{m}_{s}" for m in ("en", "xgb", "tabpfn") for s in MODS]
LIT = ["anat_en_lit", "anat_lit", "anat_tabpfn_lit"]; FS = ["anat_en_fastsurfer", "anat_fastsurfer", "anat_tabpfn_fastsurfer"]
IMG = [f"{f}_{m}" for f in ("fm", "cnn", "vit") for m in MODS]; FUS = ["fusion_" + x for x in IMG]
HU = TAB + IMG + FUS
NOMBRE = {"anat_atlas": "anat_atlas (XGB)", "anat_lit": "anat_lit (XGB)", "anat_fastsurfer": "anat_fastsurfer (XGB)", "baseline": "baseline (EN)"}
def marca(n):
    s = ""
    if n.endswith(("_flair", "_ambas")): s += " †"
    if n == "fusion_cnn_t1ce": s += " ‡COLAPSO"
    elif n.startswith("fusion_cnn"): s += " ‡FiLM"
    return s
nom = lambda n: NOMBRE.get(n, n)
def oof(n):
    d = G / ("vuelco/epimeteo" if "fm_" in n else "validacion_externa") / n
    o = pd.read_csv(d / f"oof_{n}_sri24.csv")
    assert set(o.evento) == {"no_gtr"} and len(o) == 86 and o.y_true.sum() == 31 and o.paciente_id.is_unique
    return o
refs = oof("baseline").set_index("paciente_id").y_true
c = lambda x, k=3: f"{x:.{k}f}".replace(".", ",")
A = []
for n in TAB + LIT + IMG + FUS + FS:
    o = oof(n); assert (o.set_index("paciente_id").y_true.loc[refs.index] == refs).all()
    y, p = o.y_true.to_numpy(int), o.y_prob.to_numpy(float); (a, b), (d, e) = boot(y, p)
    A.append(dict(modelo=n, auroc=AU(y, p), lo=a, hi=b, auprc=AP(y, p), ap_lo=d, ap_hi=e, sd=p.std()))
A = pd.DataFrame(A).set_index("modelo")
assert len(TAB + LIT + IMG + FUS) == 34 and len(HU) == 31
coh = pd.read_csv(G / "huca/tables/cohort_final.csv").set_index("ID"); y = (1 - coh.gtr_binary).to_numpy(); ids = list(coh.index)
assert y.sum() == 1 and coh.index[y == 1][0] == "HUCA-024"
P = pd.DataFrame({n: pd.read_csv(F3 / f"pred/{n}.csv").set_index("ID").p_no_gtr.loc[ids] for n in HU}).T
B = pd.DataFrame([dict(modelo=n, auroc=AU(y, P.loc[n]), auprc=AP(y, P.loc[n]), rango=int((P.loc[n] > P.loc[n, "HUCA-024"]).sum() + 1),
                       empates=int((P.loc[n] == P.loc[n, "HUCA-024"]).sum() - 1), sd=P.loc[n].std(), n05=int((P.loc[n] >= .5).sum())) for n in HU]).set_index("modelo")
V = {}
for s in ("tabular", "img", "fm"): V.update(json.loads((F3 / f"verif_{s}.json").read_text()))
assert set(V) == set(HU) and all(v["ok"] for v in V.values())
S = pd.read_csv(F3 / "sensibilidad_sexo_024.csv").set_index("modelo")
out = F3 / "tablas"; out.mkdir(exist_ok=True)
A.to_csv(out / "tabla_A_upenn.csv"); B.to_csv(out / "tabla_B_huca.csv"); P.assign(rango_024=B.rango).to_csv(out / "tabla_C_huca.csv")
L = ["# RESULTADOS HUCA — validación externa (fase 3)", "",
"Clase positiva **no-GTR**; todas las probabilidades son P(no-GTR). Generado por `modelado9/informe_huca.py`.", "",
"## Lectura en una página", "@@RESUMEN@@", "",
"## Convención de las probabilidades (CNN y ViT)", "",
"- Los `.pth` de CNN/ViT dan P(GTR). **El OOF guardado ya estaba volteado** a P(no-GTR) (`make_oof`: evento `no_gtr`), así que sus AUROC publicadas ya eran no-GTR y **no cambian**. Voltear el OOF otra vez habría sido un error.",
f"- Comprobado en los 12: 1 − P(GTR) reproduce el OOF (máx abs(Δ) {max(V[n]['dmax_oof'] for n in V if 'cnn' in n or 'vit' in n):.1e}); sin voltear la diferencia máxima por modelo es de 0,15 a 0,94.",
"- En HUCA se voltea igual (1 − P(GTR)) para CNN, ViT y FM. Los tabulares dan P(no-GTR) directamente.", "",
"## TABLA A — UPENN interno (test de 86; 31 no-GTR / 55 GTR)", "",
f"IC95 bootstrap de pacientes (semilla 42, 4000). Suelo del AUPRC = prevalencia = {c(refs.mean())}. † usa FLAIR; ‡ fusión CNN marcada (en UPENN el FLAIR es el de entrenamiento).", "",
"| # | Modelo | AUROC [IC95] | AUPRC [IC95] |", "|---|---|---|---|"]
for i, n in enumerate(TAB + LIT + IMG + FUS, 1):
    r = A.loc[n]; L.append(f"| {i} | {nom(n)}{marca(n)} | {c(r.auroc)} [{c(r.lo)}-{c(r.hi)}] | {c(r.auprc)} [{c(r.ap_lo)}-{c(r.ap_hi)}] |")
L += ["", "Los 34 = 13 tabulares (atlas, baseline, radiómica) + 3 FastSurfer-LIT + 9 imagen + 9 fusión. Aparte, los 3 de FastSurfer estándar (no entran en los 34): " +
 "; ".join(f"{nom(n)} {c(A.loc[n].auroc)} [{c(A.loc[n].lo)}-{c(A.loc[n].hi)}], AUPRC {c(A.loc[n].auprc)}" for n in FS) + ".", "",
"Son las mismas 86 personas en todos los modelos y 34 comparaciones sin corregir; los IC se solapan ampliamente.", "",
"## TABLA B — HUCA externo (31 modelos)", "",
"> **n = 7 y un único no-GTR (HUCA-024): la AUROC y la AUPRC externas son casi no informativas.** La AUROC solo puede valer k/6 (fracción de los 6 GTR que quedan por debajo de 024) y la AUPRC es 1/rango. Un modelo al azar da AUROC 1 con probabilidad 1/7. No se da IC: con un solo positivo el remuestreo no mide la incertidumbre entre pacientes no-GTR. Ningún modelo se puede declarar mejor o peor, ni validado o refutado, con esta tabla. Suelo AUPRC = 1/7 = 0,143.", "",
"† FLAIR de HUCA fuera de distribución (3D SPACE, fase 2). ‡ fusión CNN marcada, aplicada por decisión del usuario.", "",
"| Modelo | AUROC | AUPRC |", "|---|---|---|"]
for n in HU: L.append(f"| {nom(n)}{marca(n)} | {c(B.loc[n].auroc)} | {c(B.loc[n].auprc)} |")
L += ["", "## TABLA C — P(no-GTR) de cada paciente y rango del único no-GTR", "",
"Rango 1 = el modelo da a 024 la mayor P(no-GTR) de los 7. Al azar el rango medio sería 4. «≥ 0,5»: pacientes a los que el modelo llamaría no-GTR con ese umbral (no ajustado; los modelos están balanceados y no son probabilidades calibradas).", "",
"| Modelo | " + " | ".join(i[5:] + (" (no-GTR)" if i == "HUCA-024" else "") for i in ids) + " | Rango de 024 | ≥ 0,5 |", "|---|" + "---|" * 9]
for n in HU:
    L.append(f"| {nom(n)}{marca(n)} | " + " | ".join((f"**{c(P.loc[n, i])}**" if i == "HUCA-024" else c(P.loc[n, i])) for i in ids) + f" | {int(B.loc[n].rango)}/7{' (empate)' if B.loc[n].empates else ''} | {int(B.loc[n].n05)}/7 |")
gr = {"Tabulares (13)": TAB, "— baseline + atlas (4)": TAB[:4], "— radiómica (9)": TAB[4:], "Imagen sin fusión (9)": IMG, "Imagen con fusión (9)": FUS,
      "FM (sin y con fusión, 6)": [n for n in HU if "fm_" in n], "CNN (6)": [n for n in HU if "cnn_" in n], "ViT (6)": [n for n in HU if "vit_" in n],
      "Sin FLAIR (T1ce + baseline + atlas)": [n for n in HU if not n.endswith(("_flair", "_ambas"))], "Con FLAIR (†)": [n for n in HU if n.endswith(("_flair", "_ambas"))], "Todos (31)": HU}
L += ["", "Resumen por grupo (los modelos comparten pacientes y entradas: **no** son observaciones independientes):", "", "| Grupo | n | rango 1 | rango 1-2 | rango 6-7 | rango medio |", "|---|---|---|---|---|---|"]
for k, v in gr.items():
    r = B.loc[v].rango; L.append(f"| {k} | {len(v)} | {(r == 1).sum()} | {(r <= 2).sum()} | {(r >= 6).sum()} | {c(r.mean(), 2)} |")
L += ["", "Rango medio de cada paciente en los 31 modelos (1 = más P(no-GTR)): " + "; ".join(f"{i[5:]}{' (no-GTR)' if i == 'HUCA-024' else ''} {c(x, 1)}" for i, x in P.rank(axis=1, ascending=False).mean().sort_values().items()) + ".", "",
"### Sensibilidad añadida: el sexo de 024", "",
"HUCA-024 es a la vez el **único no-GTR y el único hombre**, y el sexo es una entrada de los 13 tabulares y de las 9 fusiones. Los tabulares, cambiando solo su sexo a F (comprobación a posteriori, no sustituye a la tabla C):", "",
"| Modelo | P(024) M → F | Rango M → F |", "|---|---|---|"]
for n in TAB: L.append(f"| {nom(n)}{marca(n)} | {c(P.loc[n, 'HUCA-024'])} → {c(S.loc[n].p024_F)} | {int(B.loc[n].rango)} → {int(S.loc[n].rango024_F)} |")
L += ["", "## Trazabilidad", "",
"- **Cada modelo reprodujo su OOF de 86 por el mismo camino justo antes de aplicarse a HUCA** (31/31).",
f"- Tabulares: `huca_fase3.py tabular` (.venv_tabpfn), máx abs(Δ) {max(V[n]['dmax_oof'] for n in TAB):.1e}. CNN/ViT: `huca_fase3.py img`, `BraTSDataset` con `huca/tables/sri24_manifest.csv`, máx {max(V[n]['dmax_oof'] for n in V if 'cnn' in n or 'vit' in n):.1e} (redondeo float32). FM: `huca_fase3_fm.sh` (`eval_heldout.py` en el contenedor 8f231c95 de epimeteo, bs 1), máx {max(V[n]['dmax_oof'] for n in V if 'fm_' in n):.1e}.",
"- Scaler de fusión (mediana, media, sd de 111 columnas; clave 3, 350 pacientes): `validacion_externa/scaler_fusion_atlas/`, reproduce el npz de UPENN bit a bit (436/436 filas). sha256 `" + json.loads((G / "validacion_externa/scaler_fusion_atlas/scaler_fusion_atlas_clave3.json").read_text())["sha256"] + "`. npz de HUCA: sha256 `" + json.loads((F3 / "tabular_crudas_atlas_huca.json").read_text())["sha256"] + "`, 0 NaN imputados.",
"- `.b2nd` + `masks160` de HUCA en `huca/derivatives/sri24_b2nd/` (directorio propio): idénticos al NIfTI con z-score (diferencia 0 en los 4 canales, 7/7) y máscara exacta. El árbol de UPENN no cambió (nombres, tamaños y fechas antes = después).",
"- Epimeteo: datos en `~/GBM/gtr_data/huca_fase3/`. VRAM libre 27 667 MiB, pico propio ≈ 4,8 GB; el proceso `ollama` del otro usuario siguió ocupando lo mismo. Ningún proceso ajeno tocado.", "",
"| Modelo | sha256 | máx abs(Δ) vs OOF 86 |", "|---|---|---|"]
for n in HU: L.append(f"| {n} | `{V[n]['sha256_modelo']}` | {V[n]['dmax_oof']:.1e} |")
r = B.rango; res = f"""
- **Los 31 modelos se aplicaron a los 7 pacientes**, cada uno tras reproducir su OOF de 86.
- **024 (único no-GTR) sale primero en {(r == 1).sum()} de 31 modelos**, entre los dos primeros en {(r <= 2).sum()} y en los dos últimos en {(r >= 6).sum()}. Rango medio {c(r.mean(), 2)} (azar: 4; {c(31 / 7, 1)} modelos en rango 1 esperados si fueran independientes, que no lo son).
- Rango 1: {', '.join(nom(n) for n in HU if r[n] == 1) or 'ninguno'}.
- Rango 7: {', '.join(nom(n) for n in HU if r[n] == 7) or 'ninguno'}.
- 7 de los 8 rangos 1 son de radiómica y 7 de los 8 llevan FLAIR fuera de distribución; `radiomica_en_flair`/`_ambas` tienen casi todas las probabilidades pegadas a 0 (024: {c(P.loc['radiomica_en_flair', 'HUCA-024'])} y {c(P.loc['radiomica_en_ambas', 'HUCA-024'])}), así que el orden sale de una región saturada y con 0,5 no llaman no-GTR a nadie.
- Ninguna de las 9 fusiones pone a 024 arriba (8 de 9 en rango 6-7), pero comparten el mismo vector tabular: son en buena parte **una sola** observación repetida. 024 tiene además columnas extremas en ese vector (`postcentral_ipsi_frac_invadida`, z = 5,7).
- Con un solo no-GTR esto es la descripción de **un paciente**; no valida ni descarta ningún modelo."""
(G / "RESULTADOS_HUCA.md").write_text("\n".join(L).replace("@@RESUMEN@@", res) + "\n")
shutil.copy(G / "RESULTADOS_HUCA.md", R / "resultados/RESULTADOS_HUCA.md")
