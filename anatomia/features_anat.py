"""BLOQUE 6 — features anatómicas por estructura, parametrizadas."""
import argparse, csv, json, os, sys, time
import numpy as np, nibabel as nib
from scipy.ndimage import distance_transform_edt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anat_lib as A

ROOT, ET, SCHEMA = A.ROOT, 4, 1
METRICAS = ["vol_estructura_ml", "frac_invadida", "d_minima_mm", "d_centroide_mm"]

def nombre_primario(k):
    """En el brazo DKT la 'STG posterior' es una CONVENCIÓN PROPIA:"""
    return "stg_post_conv" if k == "stg_posterior" else k

def metricas_de(et, est, im, z, d_desde_et):
    if not est.any():
        return {m: float("nan") for m in METRICAS}
    return {"vol_estructura_ml": round(A.vol_ml(est, z), 3),
            "frac_invadida": round(A.fraccion_invadida(et, est), 5),
            "d_minima_mm": round(float(d_desde_et[est].min()), 2),
            "d_centroide_mm": round(A.d_centroide_mm(et, est, im), 2)}

def una(pid, mask_src, anat_src, extended):
    m, im = A.carga(A.ruta_mascara(pid, mask_src))
    z = im.header.get_zooms()[:3]
    et = m == ET
    fila = {"ID": pid, "mask_source": mask_src, "anatomy_source": anat_src,
            "et_present": bool(et.any()), "vol_ET_ml": round(A.vol_ml(et, z), 3),
            "vol_WT_ml": round(A.vol_ml(m > 0, z), 3)}
    lado, mf = A.lado_del_tumor(et, im)
    fila["tumor_side"], fila["minor_fraction"] = lado, round(mf, 4) if mf == mf else float("nan")
    largo = []
    if not et.any():   # política NaN de las Fases 1-3: NaN, no 0
        for k in A.PRIMARIAS:
            n = nombre_primario(k)
            for suf in (["med"] if k in A.MEDIALES else ["ipsi", "contra"]):
                for me in METRICAS: fila[f"{n}_{suf}_{me}"] = float("nan")
        return fila, largo
    an = A.anatomia(pid, anat_src, im)
    d_et = distance_transform_edt(~et, sampling=z)   # UNA sola EDT por paciente
    if lado in ("L", "R"):
        ipsi = lado
    else:
        xs = A.world_x(et, im); mid = A.linea_media_world_x(im)
        der = xs > mid   # mundo RAS+ (anat_lib.lado_del_tumor)
        ipsi = "R" if der.sum() >= (~der).sum() else "L"
    contra = "L" if ipsi == "R" else "R"
    fila["hemisferio_ipsi"] = ipsi
    for k in A.PRIMARIAS:
        n = nombre_primario(k)
        if k in A.MEDIALES:
            est = an.get(k)
            if est is None: continue
            for me, v in metricas_de(et, est, im, z, d_et).items():
                fila[f"{n}_med_{me}"] = v
        else:
            clave = "stg_post_conv" if k == "stg_posterior" else k
            for suf, h in (("ipsi", ipsi), ("contra", contra)):
                est = an.get(f"{clave}_{h}")
                if est is None: continue
                for me, v in metricas_de(et, est, im, z, d_et).items():
                    fila[f"{n}_{suf}_{me}"] = v
    if extended:
        an = {**an, **A.todas_las_estructuras(pid, anat_src, im)}   # las ~95 completas
        for nombre, est in sorted(an.items()):
            if not est.any(): continue
            base = nombre.split("#")[0]
            h = ("L" if ("_L" in base and not base.endswith("_LR")) else
                 "R" if "_R" in base else "medial")
            largo.append({"ID": pid, "estructura": nombre, "hemisferio": h,
                          "rel_tumor": "medial" if h == "medial" else
                                       ("ipsi" if h == ipsi else "contra"),
                          **metricas_de(et, est, im, z, d_et)})
    return fila, largo

def cohorte(nombre, mask_src):
    c = [r["ID"] for r in csv.DictReader(open(f"{ROOT}/hucalike/tables/cohort_final.csv"))]
    if nombre == "127":
        c = [p for p in c if os.path.exists(A.MASK_SRC["experta"][0] % p)]
    elif nombre != "444":
        c = [l.strip() for l in open(nombre) if l.strip()]
    return sorted(p for p in c if os.path.exists(A.ruta_mascara(p, mask_src)))

def mapa_fuga(cols):
    """Riesgo de fuga POR COLUMNA, para el Bloque 7."""
    m = {}
    for c in cols:
        for me, nivel in (("frac_invadida", "ALTA"), ("d_minima_mm", "MEDIA"),
                          ("d_centroide_mm", "LIMPIA"), ("vol_estructura_ml", "LIMPIA")):
            if c.endswith(me): m[c] = nivel
        if c in ("tumor_side", "minor_fraction", "vol_ET_ml", "vol_WT_ml", "hemisferio_ipsi"):
            m[c] = "COVARIABLE"
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-source", required=True, choices=list(A.MASK_SRC))
    ap.add_argument("--anatomy-source", required=True, choices=list(A.ANAT_SPACE))
    ap.add_argument("--cohort", default="444")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--out-dir", default=f"{ROOT}/features6/out")
    a = ap.parse_args()
    assert A.compatibles(a.mask_source, a.anatomy_source), (
        f"INCOMPATIBLES: máscara '{a.mask_source}' vive en {A.MASK_SRC[a.mask_source][1]} "
        f"y anatomía '{a.anatomy_source}' en {A.ANAT_SPACE[a.anatomy_source]} — "
        "haría falta un registro; docs/12 §4.2 lo descarta a propósito")
    ids = cohorte(a.cohort, a.mask_source)
    ids = A.filtra_fastsurfer(ids, a.anatomy_source, "features_anat")
    if a.limit: ids = ids[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"{a.mask_source}_{a.anatomy_source}"
    if a.limit:
        tag = f"{tag}_limit{a.limit}"
        print(f"features_anat: corrida PARCIAL -> anat_{tag}.csv (no se toca el canonico)")
    base, ext = f"{a.out_dir}/anat_{tag}.csv", f"{a.out_dir}/anat_{tag}_extended.csv"
    print(f"features_anat: {len(ids)} pacientes | máscara={a.mask_source} "
          f"anatomía={a.anatomy_source} | extended={a.extended}")
    t0, filas, largo = time.time(), [], []
    for i, pid in enumerate(ids, 1):
        f, l = una(pid, a.mask_source, a.anatomy_source, a.extended)
        filas.append(f); largo += l
        if i % 10 == 0 or i == len(ids):
            print(f"  [{i}/{len(ids)}] {time.time()-t0:.0f}s", flush=True)
    A.anota_qc_cc(filas, a.anatomy_source)   # solo LIT: flag de QC del CC (no excluye)
    cols = sorted({k for f in filas for k in f})
    orden =[c for c in ["ID", "mask_source", "anatomy_source", "et_present", "vol_ET_ml",
                         "vol_WT_ml", "tumor_side", "minor_fraction", "hemisferio_ipsi"]
             if c in cols] + [c for c in cols if c not in
                              {"ID", "mask_source", "anatomy_source", "et_present", "vol_ET_ml",
                               "vol_WT_ml", "tumor_side", "minor_fraction", "hemisferio_ipsi"}]
    def escribe(path, rows, campos):
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=campos); w.writeheader(); w.writerows(rows)
        os.replace(tmp, path)   # escritura atómica
    escribe(base, filas, orden)
    if a.extended and largo:
        escribe(ext, largo, list(largo[0].keys()))
        print(f"-> {ext}  ({len(largo)} filas largas)")
    json.dump(mapa_fuga(orden), open(f"{a.out_dir}/mapa_fuga_{tag}.json", "w"), indent=1)
    json.dump({"schema": SCHEMA, "ts": time.strftime("%F %T"), "n": len(filas),
               "mask_source": a.mask_source, "anatomy_source": a.anatomy_source,
               "cohorte": a.cohort, "extended": a.extended,
               "n_columnas": len(orden), "segundos": round(time.time() - t0, 1)},
              open(base + ".DONE", "w"), indent=1)
    print(f"-> {base}  ({len(orden)} columnas)  |  mapa_fuga_{tag}.json")
