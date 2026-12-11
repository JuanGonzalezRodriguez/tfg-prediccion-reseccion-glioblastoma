"""BLOQUE 6 — las 5 features de Marcus (2017), PARAMETRIZADAS por fuente."""
import argparse, csv, json, os, sys, time
import numpy as np, nibabel as nib
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anat_lib as A

ROOT = A.ROOT
NCR, ED, ET = 1, 2, 4
UMBRAL_VOX_ATLAS = 50
SCHEMA = 1

FRAC_EQ = {"cuerpo_calloso": 50 / 29800.0, "eloquente": 50 / 166300.0}

def eje_axial(affine):
    return int(np.argmax(np.abs(affine[:3, :3][2])))

def feret_max_mm(et, ax, zooms):
    """Diámetro máximo 2D (Feret) por corte axial, convención radiológica."""
    best = 0.0
    sp = [z for i, z in enumerate(zooms[:3]) if i != ax]
    for k in range(et.shape[ax]):
        sl = np.take(et, k, axis=ax)
        if sl.sum() < 2: continue
        pts = np.argwhere(sl).astype(float) * np.array(sp)
        if len(pts) > 3:
            try: pts = pts[ConvexHull(pts).vertices]
            except QhullError: pass
        if len(pts) > 1:
            best = max(best, float(pdist(pts).max()))
    return best

def estructuras_marcus(pid, anat_src, ref_img):
    """Devuelve (ventriculos, cuerpo_calloso, elocuente, criterio) para las features"""
    if anat_src == "atlas":
        v, iv = A.carga(f"{ROOT}/atlas/structures/ventricles.nii.gz")
        c, ic = A.carga(f"{ROOT}/atlas/structures/corpus_callosum.nii.gz")
        e, ie = A.carga(f"{ROOT}/atlas/structures/eloquent.nii.gz")
        for im in (iv, ic, ie): A.assert_misma_rejilla(im, ref_img, "atlas vs máscara")
        return (v > 0), (c > 0), (e > 0), "vox>=50"
    an = A.anatomia(pid, anat_src, ref_img)
    vent = an["ventriculos_laterales_L"] | an["ventriculos_laterales_R"]
    cc = an["cuerpo_calloso"]
    elo = np.zeros_like(cc)
    for k in ["precentral", "paracentral", "postcentral", "ifg_oper_tri", "insula",
              "stg_post_conv", "caudado", "putamen", "palido"]:
        elo |= an[f"{k}_L"] | an[f"{k}_R"]
    return vent, cc, elo, "frac_equivalente"

def una(pid, mask_src, anat_src):
    m, im = A.carga(A.ruta_mascara(pid, mask_src))
    z = im.header.get_zooms()[:3]
    et, ed = m == ET, m == ED
    f = {"ID": pid, "mask_source": mask_src, "anatomy_source": anat_src,
         "et_present": bool(et.any()), "vol_ET_ml": round(A.vol_ml(et, z), 3)}
    if not et.any():   # NaN, no 0
        for k in ["feret_max_mm", "edema_dist_mm", "min_dist_ventriculo_mm",
                  "ov_cc", "ov_eloquente", "minor_fraction"]:
            f[k] = float("nan")
        for k in ["feature_size", "feature_edema", "feature_periventricular",
                  "feature_cc", "feature_bilateral", "feature_cc_bilateral",
                  "feature_eloquent", "grade"]:
            f[k] = float("nan")
        f["tumor_side"] = "NA"
        return f
    vent, cc, elo, criterio = estructuras_marcus(pid, anat_src, im)
    f["criterio_solape"] = criterio
    # 1 tamaño
    f["feret_max_mm"] = round(feret_max_mm(et, eje_axial(im.affine), z), 2)
    f["feature_size"] = int(f["feret_max_mm"] >= 40)
    # 2 edema
    if ed.any():
        d = distance_transform_edt(~et, sampling=z)
        f["edema_dist_mm"] = round(float(d[ed].max()), 1)   # 1 decimal, no 2 falsos
    else:
        f["edema_dist_mm"] = 0.0
    f["feature_edema"] = int(f["edema_dist_mm"] >= 10)
    f["edema_z_res_mm"] = 3.0
    # 3 periventricular
    f["min_dist_ventriculo_mm"] = round(A.d_minima_mm(et, vent, z), 2)
    f["feature_periventricular"] = int(f["min_dist_ventriculo_mm"] < 10)
    # 4 cuerpo calloso / bilateral
    ov_cc = int(np.logical_and(et, cc).sum())
    f["ov_cc"] = ov_cc
    f["frac_cc"] = round(A.fraccion_invadida(et, cc), 5)
    f["feature_cc"] = int(ov_cc >= UMBRAL_VOX_ATLAS) if criterio == "vox>=50" \
        else int(f["frac_cc"] >= FRAC_EQ["cuerpo_calloso"])
    lado, mf = A.lado_del_tumor(et, im)
    f["tumor_side"], f["minor_fraction"] = lado, round(mf, 4)
    f["feature_bilateral"] = int(mf >= 0.10)
    f["feature_cc_bilateral"] = int(f["feature_cc"] or f["feature_bilateral"])
    # 5 elocuente
    ov_e = int(np.logical_and(et, elo).sum())
    f["ov_eloquente"] = ov_e
    f["frac_eloquente"] = round(A.fraccion_invadida(et, elo), 5)
    f["feature_eloquent"] = int(ov_e >= UMBRAL_VOX_ATLAS) if criterio == "vox>=50" \
        else int(f["frac_eloquente"] >= FRAC_EQ["eloquente"])
    f["grade"] = (f["feature_size"] + f["feature_edema"] + f["feature_periventricular"]
                  + f["feature_cc_bilateral"] + f["feature_eloquent"])
    return f

def cohorte(nombre):
    c = [r["ID"] for r in csv.DictReader(open(f"{ROOT}/hucalike/tables/cohort_final.csv"))]
    if nombre == "444": return sorted(c)
    if nombre == "127":
        return sorted(p for p in c if os.path.exists(A.MASK_SRC["experta"][0] % p))
    return sorted(l.strip() for l in open(nombre) if l.strip())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-source", required=True, choices=list(A.MASK_SRC))
    ap.add_argument("--anatomy-source", required=True, choices=list(A.ANAT_SPACE))
    ap.add_argument("--cohort", default="444")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    assert A.compatibles(a.mask_source, a.anatomy_source), (
        f"INCOMPATIBLES: máscara '{a.mask_source}' vive en "
        f"{A.MASK_SRC[a.mask_source][1]} y anatomía '{a.anatomy_source}' en "
        f"{A.ANAT_SPACE[a.anatomy_source]} — haría falta un registro")
    ids = cohorte(a.cohort)
    ids = [p for p in ids if os.path.exists(A.ruta_mascara(p, a.mask_source))]
    ids = A.filtra_fastsurfer(ids, a.anatomy_source, "marcus5")
    if a.limit: ids = ids[:a.limit]
    sufijo = a.cohort if a.cohort in ("127", "444") else os.path.basename(a.cohort).split(".")[0]
    out = a.out or f"{ROOT}/features6/marcus5_{a.mask_source}_{a.anatomy_source}_n{sufijo}.csv"
    print(f"marcus5: {len(ids)} pacientes | máscara={a.mask_source} anatomía={a.anatomy_source}")
    t0, filas = time.time(), []
    for i, pid in enumerate(ids, 1):
        filas.append(una(pid, a.mask_source, a.anatomy_source))
        if i % 25 == 0 or i == len(ids): print(f"  [{i}/{len(ids)}] {time.time()-t0:.0f}s")
    A.anota_qc_cc(filas, a.anatomy_source)   # solo LIT: flag de QC del CC (no excluye)
    cols = sorted({k for f in filas for k in f})
    tmp = out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(filas)
    os.replace(tmp, out)
    json.dump({"schema": SCHEMA, "ts": time.strftime("%F %T"), "n": len(filas),
               "mask_source": a.mask_source, "anatomy_source": a.anatomy_source},
              open(out + ".DONE", "w"), indent=1)
    print(f"-> {out}")
