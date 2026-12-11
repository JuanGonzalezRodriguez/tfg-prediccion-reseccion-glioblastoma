"""BLOQUE 6 — librería común de las features anatómicas."""
import os
import numpy as np, nibabel as nib
from scipy.ndimage import distance_transform_edt

def _raiz():
    testigos = ("cv_splits_5fold_444.json", "hucalike/tables/cohort_final.csv")
    cand = []
    if os.environ.get("GTR_DATA"):
        cand.append(os.environ["GTR_DATA"])
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        d = os.path.dirname(d)
        cand.append(d)
    for c in cand:
        if all(os.path.exists(os.path.join(c, t)) for t in testigos):
            return c
    raise SystemExit(
        "[raiz] ABORTADO: ninguna raiz candidata contiene los datos.\n"
        f"  probadas: {cand}\n"
        f"  se exigen: {list(testigos)}\n"
        "  Exporta GTR_DATA=/ruta/a/gtr_cohort, o ejecuta la copia que vive\n"
        "  junto a los datos (gtr_cohort/features6), no la del repo."
    )


ROOT = _raiz()
FS_FILE = "mri/aparc.DKTatlas+aseg.deep.withCC.mgz"   # el .withCC: sin él no hay 251-255

def excluidos_fastsurfer(src="fastsurfer"):
    """IDs fuera del brazo FastSurfer de esa anatomía (features6/excluidos_<src>.txt,"""
    f = os.path.join(ROOT, "features6", f"excluidos_{src}.txt")
    if not os.path.exists(f):
        if src != "fastsurfer":
            raise SystemExit(f"falta {f}: el brazo {src} necesita sus excluidos declarados")
        return set()
    return {l.strip() for l in open(f) if l.strip() and not l.lstrip().startswith("#")}

QC_CC_COLS = ("qc_cc_lit", "qc_cc_ap_error", "qc_cc_flag_fs")

def anota_qc_cc(filas, anatomy_source):
    """Brazo LIT: añade a cada fila el QC del CC de"""
    if anatomy_source != "fastsurfer_lit":
        return filas
    f = os.path.join(ROOT, "fastsurfer_lit", "qc", "qc_cc_lit.csv")
    if not os.path.exists(f):
        raise SystemExit(f"falta {f} (tools/lit_qc_cc.py): el brazo LIT lleva su QC del CC")
    import csv as _csv
    qc = {r["ID"]: r for r in _csv.DictReader(open(f))}
    faltan = [r["ID"] for r in filas if r["ID"] not in qc]
    if faltan:
        raise SystemExit(f"{len(faltan)} pacientes sin QC del CC en {f}: {faltan[:5]}")
    for r in filas:
        for c in QC_CC_COLS:
            r[c] = int(qc[r["ID"]][c])
    return filas

def filtra_fastsurfer(ids, anatomy_source, quien):
    if anatomy_source not in FS_DIR:
        return ids
    ex = excluidos_fastsurfer(anatomy_source) & set(ids)
    if ex:
        print(f"{quien}: {len(ex)} excluidos del brazo {anatomy_source} "
              f"(features6/excluidos_{anatomy_source}.txt): {sorted(ex)}")
    return [p for p in ids if p not in ex]

MASK_SRC = {
    "experta":      (f"{ROOT}/../NIfTI-files/images_segm/%s_segm.nii.gz",              "sri24"),
    "automatica":   (f"{ROOT}/../NIfTI-files/automated_segm/%s_automated_approx_segm.nii.gz", "sri24"),
    "nnunet_sri24": (f"{ROOT}/seg_sri24/output_nnunet/%s/mask.nii.gz",                 "sri24"),
    "swin_sri24_historico": (f"{ROOT}/seg_sri24/output/%s/mask.nii.gz",                "sri24"),
    "nnunet":       (f"{ROOT}/hucalike/seg/%s/mask.nii.gz",                            "nativo"),
}
MASK_FALLBACK = {}

ANAT_SPACE = {"atlas": "sri24", "fastsurfer": "nativo", "fastsurfer_lit": "nativo"}
FS_DIR = {"fastsurfer": "fastsurfer_native/output", "fastsurfer_lit": "fastsurfer_lit/output"}

def ruta_mascara(pid, src):
    p = MASK_SRC[src][0] % pid
    if not os.path.exists(p) and src in MASK_FALLBACK:
        alt = MASK_FALLBACK[src] % pid
        if os.path.exists(alt):
            return alt
    return p

def compatibles(mask_src, anat_src):
    return MASK_SRC[mask_src][1] == ANAT_SPACE[anat_src]

# geometría base
def carga(p, entero=True):
    im = nib.load(p)
    v = np.asarray(im.dataobj)
    return (np.rint(v).astype(np.int16) if entero else v.astype(np.float32)), im

def assert_misma_rejilla(a, b, que=""):
    assert a.shape == b.shape, f"SHAPE {que}: {a.shape} vs {b.shape}"
    assert np.allclose(a.affine, b.affine, atol=1e-3), f"AFIN {que}"
    assert nib.aff2axcodes(a.affine) == nib.aff2axcodes(b.affine), f"AXCODES {que}"

def linea_media_world_x(img):
    """World-x del centro anatómico del grid, vía afín. NUNCA el índice central a"""
    c = nib.affines.apply_affine(img.affine, np.array(img.shape[:3], float) / 2.0)
    return float(c[0])

def world_x(mask, img):
    return nib.affines.apply_affine(img.affine, np.argwhere(mask))[:, 0]

def lado_del_tumor(et, img, umbral=0.10):
    """(lado, minor_fraction). 'lado' es el hemisferio con más ET; bilateral si el"""
    if not et.any():
        return "NA", float("nan")
    xs = world_x(et, img)
    mid = linea_media_world_x(img)
    der, izq = int((xs > mid).sum()), int((xs < mid).sum())
    tot = der + izq
    if tot == 0:
        return "NA", float("nan")
    mf = min(der, izq) / tot
    if mf >= umbral:
        return "bilateral", mf
    return ("R" if der > izq else "L"), mf

def hemisferio(img, lado):
    """Máscara booleana del hemisferio 'L'/'R' en la rejilla de img."""
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in img.shape[:3]], indexing="ij")
    xs = nib.affines.apply_affine(
        img.affine, np.stack([ii.ravel(), jj.ravel(), kk.ravel()], 1)).reshape(img.shape[:3] + (3,))[..., 0]
    mid = linea_media_world_x(img)
    der = xs > mid
    return der if lado == "R" else ~der

def vol_ml(m, zooms):
    return float(m.sum() * np.prod(zooms[:3]) / 1000.0)

def d_centroide_mm(a, b, img):
    """Distancia centroide-centroide en mm (mundo). LIMPIA de tamaño: localización"""
    if not a.any() or not b.any():
        return float("nan")
    ca = nib.affines.apply_affine(img.affine, np.argwhere(a).mean(0))
    cb = nib.affines.apply_affine(img.affine, np.argwhere(b).mean(0))
    return float(np.linalg.norm(ca - cb))

def d_minima_mm(a, b, zooms):
    """Distancia mínima borde-borde en mm. 0 si se tocan. FUGA MEDIA: un tumor grande"""
    if not a.any() or not b.any():
        return float("nan")
    if np.logical_and(a, b).any():
        return 0.0
    d = distance_transform_edt(~b, sampling=zooms[:3])
    return float(d[a].min())

def fraccion_invadida(tumor, estructura):
    """|T ∩ S| / |S|. FUGA ALTA (monótona con el volumen del tumor) pero es la ÚNICA"""
    n = int(estructura.sum())
    return float(np.logical_and(tumor, estructura).sum() / n) if n else float("nan")

DKT = {
    "ventriculos_laterales": ([4, 5], [43, 44]),   # + astas temporales 5/44
    "caudado":               ([11], [50]),
    "putamen":               ([12], [51]),
    "palido":                ([13], [52]),
    "talamo":                ([10], [49]),
    "precentral":            ([1024], [2024]),
    "paracentral":           ([1017], [2017]),
    "postcentral":           ([1022], [2022]),
    "ifg_oper_tri":          ([1018, 1020], [2018, 2020]),
    "insula":                ([1035], [2035]),
    "supramarginal":         ([1031], [2031]),
    "stg_entero":            ([1030], [2030]),   # sensibilidad (c)
}
DKT_MEDIAL = {"cuerpo_calloso": [251, 252, 253, 254, 255], "tronco": [16]}

# Harvard-Oxford + JHU en SRI24 (numeración verificada por solapamiento)
HO_SUB = {"ventriculos_laterales": (3, 14), "talamo": (4, 15), "caudado": (5, 16),
          "putamen": (6, 17), "palido": (7, 18)}
HO_SUB_MEDIAL = {"tronco": 8}
HO_CORT = {"insula": [2], "ifg_oper_tri": [5, 6], "precentral": [7],
           "stg_posterior": [10], "postcentral": [17], "supramarginal": [19, 20],
           "paracentral": [25], "stg_entero": [9, 10]}

PRIMARIAS = ["ventriculos_laterales", "cuerpo_calloso", "caudado", "putamen", "palido",
             "talamo", "tronco", "precentral", "paracentral", "postcentral",
             "ifg_oper_tri", "insula", "stg_posterior", "supramarginal"]
MEDIALES = {"cuerpo_calloso", "tronco"}

# STG posterior: convención
def stg_posterior_por_corte(stg, img, frac=0.5):
    if not stg.any():
        return stg
    idx = np.argwhere(stg)
    ys = nib.affines.apply_affine(img.affine, idx)[:, 1]
    post_es_menor_y = True
    corte = np.quantile(ys, frac if post_es_menor_y else 1 - frac)
    sel = ys <= corte if post_es_menor_y else ys >= corte
    out = np.zeros_like(stg)
    out[tuple(idx[sel].T)] = True
    return out

# carga de la anatomía
def anatomia(pid, src, ref_img):
    """dict {nombre_lateralizado -> máscara booleana} en la rejilla de ref_img."""
    out = {}
    if src in FS_DIR:
        p = f"{ROOT}/{FS_DIR[src]}/{pid}/{FS_FILE}"
        assert os.path.exists(p), f"FALTA la parcelación {p}"
        v, im = carga(p)
        presentes = set(np.unique(v).tolist())
        assert presentes & {251, 252, 253, 254, 255}, (
            f"{p} NO trae los labels 251-255 del cuerpo calloso: "
            "¿estás usando aparc.DKTatlas+aseg.deep.mgz en vez del .withCC?")
        assert_misma_rejilla(im, ref_img, "parcelación vs máscara")
        for k, (li, ld) in DKT.items():
            out[f"{k}_L"] = np.isin(v, li); out[f"{k}_R"] = np.isin(v, ld)
        for k, l in DKT_MEDIAL.items():
            out[k] = np.isin(v, l)
        for lado in ("L", "R"):
            out[f"stg_post_conv_{lado}"] = stg_posterior_por_corte(out[f"stg_entero_{lado}"], im)
    elif src == "atlas":
        sub, ims = carga(f"{ROOT}/atlas/labels_sri24/HarvardOxford-sub-maxprob-thr25-1mm_sri24.nii.gz")
        cor, imc = carga(f"{ROOT}/atlas/labels_sri24/HarvardOxford-cort-maxprob-thr25-1mm_sri24.nii.gz")
        cc, imcc = carga(f"{ROOT}/atlas/structures/corpus_callosum.nii.gz")
        for im, q in ((ims, "HO-sub"), (imc, "HO-cort"), (imcc, "JHU-CC")):
            assert_misma_rejilla(im, ref_img, f"{q} vs máscara")
        for k, (li, ld) in HO_SUB.items():
            out[f"{k}_L"] = sub == li; out[f"{k}_R"] = sub == ld
        for k, l in HO_SUB_MEDIAL.items():
            out[k] = sub == l
        der = hemisferio(imc, "R")
        for k, ls in HO_CORT.items():
            m = np.isin(cor, ls)
            out[f"{k}_L"] = m & ~der; out[f"{k}_R"] = m & der
        out["cuerpo_calloso"] = cc > 0
        out["cuerpo_calloso_lamina"] = lamina_medial(out["cuerpo_calloso"], imcc, 2.5)
        for lado in ("L", "R"):
            out[f"stg_post_conv_{lado}"] = out[f"stg_posterior_{lado}"]
    else:
        raise ValueError(src)
    return out

def lamina_medial(m, img, half_mm=2.5):
    """Restringe una máscara a la banda medial |world-x - línea media| <= half_mm."""
    idx = np.argwhere(m)
    if not len(idx):
        return m
    xs = nib.affines.apply_affine(img.affine, idx)[:, 0]
    sel = np.abs(xs - linea_media_world_x(img)) <= half_mm
    out = np.zeros_like(m)
    out[tuple(idx[sel].T)] = True
    return out

# MAPA DE FUGA
FUGA = {"frac_invadida": "ALTA", "d_minima_mm": "MEDIA", "d_centroide_mm": "LIMPIA",
        "vol_estructura_ml": "LIMPIA", "tumor_side": "COVARIABLE", "minor_fraction": "COVARIABLE",
        "vol_ET_ml": "COVARIABLE"}

# catálogo COMPLETO (CSV extended)
DKT_CORT = {2: "caudalanteriorcingulate", 3: "caudalmiddlefrontal", 5: "cuneus",
    6: "entorhinal", 7: "fusiform", 8: "inferiorparietal", 9: "inferiortemporal",
    10: "isthmuscingulate", 11: "lateraloccipital", 12: "lateralorbitofrontal",
    13: "lingual", 14: "medialorbitofrontal", 15: "middletemporal", 16: "parahippocampal",
    17: "paracentral", 18: "parsopercularis", 19: "parsorbitalis", 20: "parstriangularis",
    21: "pericalcarine", 22: "postcentral", 23: "posteriorcingulate", 24: "precentral",
    25: "precuneus", 26: "rostralanteriorcingulate", 27: "rostralmiddlefrontal",
    28: "superiorfrontal", 29: "superiorparietal", 30: "superiortemporal",
    31: "supramarginal", 34: "transversetemporal", 35: "insula"}
ASEG = {2: "wm_L", 4: "ventriculo_lateral_L", 5: "asta_temporal_L", 7: "cerebelo_wm_L",
    8: "cerebelo_ctx_L", 10: "talamo_L", 11: "caudado_L", 12: "putamen_L", 13: "palido_L",
    14: "tercer_ventriculo", 15: "cuarto_ventriculo", 16: "tronco", 17: "hipocampo_L",
    18: "amigdala_L", 24: "lcr", 26: "accumbens_L", 28: "ventral_dc_L", 31: "plexo_coroideo_L",
    41: "wm_R", 43: "ventriculo_lateral_R", 44: "asta_temporal_R", 46: "cerebelo_wm_R",
    47: "cerebelo_ctx_R", 49: "talamo_R", 50: "caudado_R", 51: "putamen_R", 52: "palido_R",
    53: "hipocampo_R", 54: "amigdala_R", 58: "accumbens_R", 60: "ventral_dc_R",
    63: "plexo_coroideo_R", 77: "hipointensidades_wm",
    251: "cc_posterior", 252: "cc_mid_posterior", 253: "cc_central",
    254: "cc_mid_anterior", 255: "cc_anterior"}
HO_SUB_NOMBRES = {1: "wm_L", 2: "ctx_L", 3: "ventriculo_lateral_L", 4: "talamo_L",
    5: "caudado_L", 6: "putamen_L", 7: "palido_L", 8: "tronco", 9: "hipocampo_L",
    10: "amigdala_L", 11: "accumbens_L", 12: "wm_R", 13: "ctx_R", 14: "ventriculo_lateral_R",
    15: "talamo_R", 16: "caudado_R", 17: "putamen_R", 18: "palido_R", 19: "hipocampo_R",
    20: "amigdala_R", 21: "accumbens_R"}

def nombre_dkt(l):
    if 1000 <= l < 2000: return f"ctx_L_{DKT_CORT.get(l - 1000, l - 1000)}"
    if 2000 <= l < 3000: return f"ctx_R_{DKT_CORT.get(l - 2000, l - 2000)}"
    return ASEG.get(l, f"label_{l}")

def todas_las_estructuras(pid, src, ref_img):
    out = {}
    if src in FS_DIR:
        v, im = carga(f"{ROOT}/{FS_DIR[src]}/{pid}/{FS_FILE}")
        assert_misma_rejilla(im, ref_img, "parcelación completa")
        for l in np.unique(v):
            if l == 0: continue
            out[f"{nombre_dkt(int(l))}#{int(l)}"] = v == l
    else:
        sub, ims = carga(f"{ROOT}/atlas/labels_sri24/HarvardOxford-sub-maxprob-thr25-1mm_sri24.nii.gz")
        cor, imc = carga(f"{ROOT}/atlas/labels_sri24/HarvardOxford-cort-maxprob-thr25-1mm_sri24.nii.gz")
        assert_misma_rejilla(ims, ref_img, "HO-sub completo")
        der = hemisferio(imc, "R")
        for l in np.unique(sub):
            if l: out[f"ho_sub_{HO_SUB_NOMBRES.get(int(l), l)}#{int(l)}"] = sub == l
        for l in np.unique(cor):
            if not l: continue
            m = cor == l
            out[f"ho_cort_{int(l)}_L#{int(l)}"] = m & ~der
            out[f"ho_cort_{int(l)}_R#{int(l)}"] = m & der
    return out
