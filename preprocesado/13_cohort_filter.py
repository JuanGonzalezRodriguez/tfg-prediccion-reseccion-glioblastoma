#!/usr/bin/env python3
import os, sys, glob, csv, json, argparse, collections, math
from datetime import datetime

# configuración (pipeline.env)
def env(k, d=""): return os.environ.get(k, d)
def envf(k, d): return float(os.environ.get(k, d))
GTR_DATA   = env("GTR_DATA")
DICOM_IMG  = env("DICOM_IMAGES", GTR_DATA + "/../UPENN-GBM-DICOMs/Images")
MANIFEST   = env("MANIFEST")
RAWDATA    = env("DIR_RAWDATA")
TABLES     = env("DIR_TABLES")
RESULTS    = env("RESULTS_ING")
DICOM_META = env("DICOM_META", TABLES + "/dicom_series_metadata.csv")
ID_SUFFIX  = env("ID_SUFFIX", "_11")
FIELD_MIN  = envf("FIELD_MIN", 2.85)
SESSION_GAP = int(envf("SESSION_GAP_DAYS", 14))
TE_T1_MAX  = envf("TE_T1_MAX_MS", 30)
TE_LONG    = envf("TE_LONG_MS", 80)
TR_T2_MIN  = envf("TR_T2_MIN_MS", 2000)
TR_FL_MIN  = envf("TR_FLAIR_MIN_MS", 6000)
TI_FL_MIN  = envf("TI_FLAIR_MIN_MS", 1800)
TI_FL_MAX  = envf("TI_FLAIR_MAX_MS", 2800)
ANISO_MM   = 1.5   # umbral para flair_anisotropic
STAGE = "13_cohort_filter"

import re
RE_POST = re.compile(r'(post|stealth|\+\s*c|\bc\s*\+|\bgd\b|gad|contrast|\bce\b|con[\s_]*contraste)', re.I)
RE_PRE  = re.compile(r'(\bpre\b|pre[\s_-]*contrast|pre[\s_-]*gad|non[\s_-]*con)', re.I)
RE_DISCARD = re.compile(r'(ep2d|diff|\bdti\b|\bdwi\b|\badc\b|trace|perf|bolus|\bdsc\b|\bpwi\b|'
                        r'scout|localiz|survey|\bmip\b|subtract|bold|asl|angio|tof|swi|spectro|tensor)', re.I)


# 1) Barrido de cabeceras DICOM -> DICOM_META (idempotente)
def iop_to_axcodes(iop):
    """ImageOrientationPatient (6) -> 3 axcodes tipo nibabel (patrón LPS)."""
    try:
        import numpy as np
        r = np.array(iop[:3], float); c = np.array(iop[3:6], float); n = np.cross(r, c)
        codes = []
        POS = ['L', 'P', 'S']; NEG = ['R', 'A', 'I']   # DICOM LPS +/-
        for v in (r, c, n):
            a = int(np.argmax(np.abs(v)))
            codes.append(POS[a] if v[a] >= 0 else NEG[a])
        return "".join(codes)
    except Exception:
        return ""


def build_dicom_meta(force=False):
    if os.path.exists(DICOM_META) and not force:
        return
    import pydicom
    man_ids = [r["ID"] for r in csv.DictReader(open(MANIFEST))]
    norm2canon = {i.rsplit("_", 1)[0]: i for i in man_ids}
    cols = ["ID", "ID_norm", "study", "StudyUID", "StudyDate", "SeriesNumber",
            "SeriesDescription", "ImageType", "MagneticFieldStrength", "Manufacturer",
            "Model", "SliceThickness", "PixelSpacing0", "PixelSpacing1", "Rows", "Cols",
            "NSlices", "Axcodes", "EchoTime", "RepetitionTime", "InversionTime", "AcqTime"]
    os.makedirs(os.path.dirname(DICOM_META), exist_ok=True)
    tmp = DICOM_META + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for idn, canon in norm2canon.items():
            base = os.path.join(DICOM_IMG, idn)
            for st in sorted(glob.glob(base + "/*")):
                for sd in sorted(glob.glob(st + "/*")):
                    fs = glob.glob(sd + "/*.dcm")
                    if not fs:
                        continue
                    try:
                        ds = pydicom.dcmread(sorted(fs)[0], stop_before_pixels=True)
                    except Exception:
                        continue
                    ps = ds.get("PixelSpacing", ["", ""]); ps = [str(ps[0]), str(ps[1])] if len(ps) == 2 else ["", ""]
                    iop = ds.get("ImageOrientationPatient", None)
                    w.writerow(dict(
                        ID=canon, ID_norm=idn, study=os.path.basename(st),
                        StudyUID=str(ds.get("StudyInstanceUID", "")), StudyDate=str(ds.get("StudyDate", "")),
                        SeriesNumber=str(ds.get("SeriesNumber", "")), SeriesDescription=str(ds.get("SeriesDescription", "")),
                        ImageType="\\".join(ds.get("ImageType", [])),
                        MagneticFieldStrength=str(ds.get("MagneticFieldStrength", "")),
                        Manufacturer=str(ds.get("Manufacturer", "")), Model=str(ds.get("ManufacturerModelName", "")),
                        SliceThickness=str(ds.get("SliceThickness", "")),
                        PixelSpacing0=ps[0], PixelSpacing1=ps[1],
                        Rows=str(ds.get("Rows", "")), Cols=str(ds.get("Columns", "")),
                        NSlices=str(len(fs)), Axcodes=iop_to_axcodes(list(iop)) if iop else "",
                        EchoTime=str(ds.get("EchoTime", "")), RepetitionTime=str(ds.get("RepetitionTime", "")),
                        InversionTime=str(ds.get("InversionTime", "")), AcqTime=str(ds.get("AcquisitionTime", ""))[:6],
                    ))
    os.replace(tmp, DICOM_META)


# 2) Clasificación de familia (cabecera; TE/TI/TR en ms nativos DICOM)
def fnum(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def classify(s):
    d = (s["SeriesDescription"] or "")
    te, ti, tr = fnum(s["EchoTime"]), fnum(s["InversionTime"]), fnum(s["RepetitionTime"])
    it = (s["ImageType"] or "").upper()
    if RE_DISCARD.search(d) or "MOSAIC" in it:
        return "DISCARD"
    if re.search(r'flair', d, re.I):
        return "FLAIR"
    if ti is not None and TI_FL_MIN <= ti <= TI_FL_MAX and (te or 0) > TE_LONG and (tr or 0) > TR_FL_MIN:
        return "FLAIR"
    if re.search(r'stealth|mprage|mpr_|spgr|\bt1\b|t1[\s_]', d, re.I) or (te is not None and te < TE_T1_MAX):
        return "T1fam"
    if re.search(r'\bt2\b|t2[\s_]|space|tse', d, re.I) or ((tr or 0) > TR_T2_MIN and (te or 0) > TE_LONG):
        return "T2"
    return "OTHER"


def parse_date(s):
    try: return datetime.strptime(s, "%Y%m%d")
    except (ValueError, TypeError): return None

def order_key(s):
    t = s["AcqTime"] or ""
    tnum = int(t) if t.isdigit() else -1
    snum = fnum(s["SeriesNumber"]); snum = snum if snum is not None else -1
    return (tnum, snum)


def session_clusters(series):
    """Agrupa las FECHAS DE ESTUDIO del paciente en sesiones: fechas separadas"""
    dates = sorted(set(d for d in (parse_date(s["StudyDate"]) for s in series) if d))
    if not dates: return [], 0, 0
    clusters = [[dates[0]]]
    for dprev, d in zip(dates, dates[1:]):
        if (d - dprev).days <= SESSION_GAP: clusters[-1].append(d)
        else: clusters.append([d])
    gaps = [(b[0] - a[-1]).days for a, b in zip(clusters, clusters[1:])]
    return clusters, len(clusters), (max(gaps) if gaps else 0)


def assemble(pid, series):
    for s in series:
        s["fam"] = classify(s)
    # clustering de sesión por fecha
    clusters, n_sessions, gap_max = session_clusters(series)
    same_session = True
    used = series
    if len(clusters) > 1:
        same_session = False
        preop = set(clusters[0])   # cluster más temprano
        used = [s for s in series if parse_date(s["StudyDate"]) in preop
                or not parse_date(s["StudyDate"])]   # series sin fecha: se conservan
    fam = collections.defaultdict(list)
    for s in used:
        if s["fam"] in ("T1fam", "T2", "FLAIR"):
            fam[s["fam"]].append(s)
    # T1 vs T1ce
    t1fam = fam["T1fam"]
    t1 = t1ce = None; conf = "AMBIGUA"; rule = ""
    if len(t1fam) >= 2:
        for s in t1fam:
            s["_post"] = bool(RE_POST.search(s["SeriesDescription"] or "")) and not RE_PRE.search(s["SeriesDescription"] or "")
        ordered = sorted(t1fam, key=order_key)
        posts = [s for s in t1fam if s["_post"]]
        if len(posts) == 1 and posts[0] is ordered[-1]:
            t1ce = posts[0]; t1 = sorted([x for x in t1fam if x is not t1ce], key=order_key)[0]
            conf = "ALTA"; rule = "léxico(post)∧orden temporal"
        elif len(posts) == 1:
            t1ce = posts[0]; t1 = sorted([x for x in t1fam if x is not t1ce], key=order_key)[0]
            conf = "MEDIA"; rule = "léxico(post) sin confirmar orden"
        elif len(posts) == 0 and order_key(ordered[-1]) != order_key(ordered[0]):
            t1 = ordered[0]; t1ce = ordered[-1]; conf = "MEDIA"; rule = "sólo orden temporal (sin léxico)"
        else:
            conf = "AMBIGUA"; rule = "T1/T1ce no resoluble"
    else:
        conf = "AMBIGUA"; rule = "T1-family incompleta"
    # T2 / FLAIR
    def pick(cands, name):
        if not cands: return None, f"falta {name}"
        if len(cands) == 1: return cands[0], f"único {name}"
        return sorted(cands, key=order_key)[-1], f"múltiples {name}: más tardío"
    t2, r2 = pick(fam["T2"], "T2")
    fl, rfl = pick(fam["FLAIR"], "FLAIR")

    missing = [n for n, v in (("T1", t1), ("T1ce", t1ce), ("T2", t2), ("FLAIR", fl)) if v is None]
    if missing:
        reason = "sesion_ambigua" if not same_session else "falta_secuencia"
        return dict(status="excluir", motivo=f"{reason}: falta(n) {','.join(missing)}",
                    same_session=same_session, n_sessions=n_sessions,
                    session_gap_days_max=gap_max)
    chosen = {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": fl}
    return dict(status="ok", chosen=chosen, conf=conf, rule=rule, same_session=same_session,
                n_sessions=n_sessions, session_gap_days_max=gap_max)


def field_of(s):
    return fnum(s["MagneticFieldStrength"])


def annotate_sessions(dry_run=False):
    """Añade SOLO n_sessions y session_gap_days_max a un cohort_final.csv ya"""
    outp = os.path.join(TABLES, "cohort_final.csv")
    rows = list(csv.DictReader(open(outp)))
    bypat = collections.defaultdict(list)
    for r in csv.DictReader(open(DICOM_META)): bypat[r["ID"]].append(r)
    cols = list(rows[0].keys())
    for nc in ("n_sessions", "session_gap_days_max"):
        if nc not in cols:
            cols.insert(cols.index("study_same_session") + 1 if "study_same_session" in cols
                        else len(cols), nc)
    n_multi = 0
    for r in rows:
        _, n_sess, gap = session_clusters(bypat.get(r["ID"], []))
        r["n_sessions"] = n_sess
        r["session_gap_days_max"] = gap
        if n_sess > 1: n_multi += 1
    dist = collections.Counter(r["n_sessions"] for r in rows)
    print(f"[{STAGE}] n_sessions recalculada desde {DICOM_META} (SESSION_GAP_DAYS={SESSION_GAP}):")
    for k in sorted(dist): print(f"    n_sessions={k}: {dist[k]} pacientes")
    gaps = [r["session_gap_days_max"] for r in rows if r["n_sessions"] > 1]
    print(f"    multi-sesión: {n_multi}/{len(rows)}"
          + (f"  |  gap entre sesiones: min={min(gaps)} mediana={sorted(gaps)[len(gaps)//2]} max={max(gaps)} días"
             if gaps else ""))
    if dry_run:
        print(f"[{STAGE}] (dry-run) NO se escribe {outp}")
        return 0
    tmp = outp + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in cols})
    os.replace(tmp, outp)
    print(f"[{STAGE}] -> {outp} ({len(rows)} filas, +2 columnas)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--annotate-sessions", action="store_true",
                    help="NO reconstruye la cohorte: solo recalcula y añade "
                         "n_sessions/session_gap_days_max al cohort_final.csv existente")
    args = ap.parse_args()

    if args.annotate_sessions:
        return annotate_sessions(dry_run=args.dry_run)

    if args.dry_run:
        print(f"[{STAGE}] (dry-run) construiría cohort_final.csv desde cabeceras DICOM "
              f"({DICOM_META}); cascada + CONSORT + reconciliación 3T + Tabla 1")
        return 0

    outp_ref = os.path.join(TABLES, "cohort_final.csv")
    if args.limit > 0 and os.path.exists(outp_ref):
        n_ya = sum(1 for _ in csv.DictReader(open(outp_ref)))
        if n_ya > args.limit:
            print(f"[{STAGE}] corrida PARCIAL (--limit {args.limit}) y ya existe una "
                  f"cohorte de {n_ya} en {outp_ref}.")
            print(f"[{STAGE}] NO se reconstruye: esta etapa no hace merge, reescribiría "
                  f"la tabla de REFERENCIA del proyecto con {args.limit} pacientes.")
            print(f"[{STAGE}] Para rehacerla de verdad: sin --limit (o con --force y "
                  f"sin --limit). La cola sigue con la cohorte de {n_ya}.")
            return 0

    build_dicom_meta(force=args.force)
    rows = list(csv.DictReader(open(DICOM_META)))
    bypat = collections.defaultdict(list)
    for r in rows:
        bypat[r["ID"]].append(r)

    man = {r["ID"]: r for r in csv.DictReader(open(MANIFEST))}
    dicom_ids = sorted(set(os.path.basename(p) for p in glob.glob(DICOM_IMG + "/UPENN-GBM-*")
                           if os.path.isdir(p)))
    if args.limit > 0:
        keep = set(list(man)[:args.limit])
        dicom_ids = [d for d in dicom_ids if d + ID_SUFFIX in keep or d in keep]

    # features (et_present) y split 3T
    et_present = {}
    fpath = os.path.join(GTR_DATA, "features", "master_features.csv")
    if os.path.exists(fpath):
        et_present = {r["ID"]: r.get("et_present", "") for r in csv.DictReader(open(fpath))}
    split_ids = set()
    sp = os.path.join(GTR_DATA, "splits_archive", "cv_splits_5fold_strict_3T.json")
    if os.path.exists(sp):
        for k, fold in json.load(open(sp)).items():
            for part in ("train", "val", "test"):
                split_ids |= set(fold.get(part, []))

    # CASCADA DE EXCLUSIÓN (orden exacto)
    flow = []
    def step(name, keep_ids, lost):
        flow.append((name, len(lost), len(keep_ids), lost))

    # 0. presentes en DICOM
    s0 = [d + ID_SUFFIX for d in dicom_ids]   # canónicos
    step("0. presentes en DICOM_DIR", s0, [])
    # 1. sin correspondencia en manifest
    lost1 = [i for i in s0 if i not in man]
    s1 = [i for i in s0 if i in man]
    step("1. − sin correspondencia en manifest", s1, [(i, "no en dataset_manifest.csv") for i in lost1])
    # 2. sin GTR válida
    def gtr_ok(i):
        g = (man[i].get("GTR_over90percent") or "").strip()
        return g in ("Y", "N")
    lost2 = [(i, f"GTR='{man[i].get('GTR_over90percent','')}'") for i in s1 if not gtr_ok(i)]
    s2 = [i for i in s1 if gtr_ok(i)]
    step("2. − sin etiqueta GTR válida", s2, lost2)

    # ensamblado (necesario para pasos 3-5)
    asm = {}
    for i in s2:
        asm[i] = assemble(i, bypat.get(i, []))

    # 3. sin las 4 secuencias ensambladas
    lost3 = [(i, asm[i]["motivo"]) for i in s2 if asm[i]["status"] == "excluir" and "falta" in asm[i]["motivo"] and "sesion_ambigua" not in asm[i]["motivo"]]
    # separamos sesion_ambigua para el paso 4 (cuarentena)
    lost3 = [(i, asm[i]["motivo"]) for i in s2 if asm[i]["status"] == "excluir" and asm[i]["motivo"].startswith("falta_secuencia")]
    s3 = [i for i in s2 if not (asm[i]["status"] == "excluir" and asm[i]["motivo"].startswith("falta_secuencia"))]
    step("3. − sin las 4 secuencias", s3, lost3)
    # 4. cuarentena (AMBIGUA de confianza  o  sesion_ambigua)
    def quar(i):
        a = asm[i]
        if a["status"] == "excluir" and a["motivo"].startswith("sesion_ambigua"):
            return True, a["motivo"]
        if a["status"] == "ok" and a["conf"] == "AMBIGUA":
            return True, "confianza AMBIGUA: " + a["rule"]
        return False, ""
    lost4 = [(i, quar(i)[1]) for i in s3 if quar(i)[0]]
    s4 = [i for i in s3 if not quar(i)[0]]
    step("4. − cuarentena (AMBIGUA / sesion_ambigua)", s4, lost4)
    # 5. campo magnético
    def field_status(i):
        ch = asm[i]["chosen"]
        fields = [field_of(s) for s in ch.values()]
        if any(f is None for f in fields):
            return "campo_desconocido", None
        lo, hi = min(fields), max(fields)
        # inconsistente si cruzan la banda 2.85
        if (lo < FIELD_MIN) != (hi < FIELD_MIN):
            return "campo_inconsistente", (lo, hi)
        if hi < FIELD_MIN:
            return f"campo_bajo (<{FIELD_MIN}T)", (lo, hi)
        return "ok", (lo, hi)
    lost5 = []
    s5 = []
    for i in s4:
        st, _ = field_status(i)
        if st == "ok": s5.append(i)
        else: lost5.append((i, st))
    step(f"5. − campo < {FIELD_MIN}T / inconsistente / desconocido", s5, lost5)
    final = s5

    # cohort_final.csv (esquema Fase D)
    CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
    def NA(v):
        v = (str(v).strip() if v is not None else "")
        return "" if v in ("", "Not Available", "NA", "nan", "None") else v
    cols = (["ID", "GTR_over90percent", "gtr_binary"]
            + [f"path_{c}" for _, c in CH]
            + ["t1_path", "t1ce_path", "t2_path", "flair_path", "adc_path", "mask_path"]
            + ["field_strength", "manufacturer", "model"]
            + [f"slice_thickness_{c}" for _, c in CH]
            + [f"pixel_spacing_{c}" for _, c in CH]
            + [f"shape_{c}" for _, c in CH]
            + [f"orientation_{c}" for _, c in CH]
            + ["max_slice_thickness_mm", "flair_anisotropic", "n_anisotropic_channels",
               "seq_confidence", "seq_validated", "study_same_session",
               "n_sessions", "session_gap_days_max",
               "Age_at_scan_years", "Gender", "IDH1", "MGMT", "Survival_from_surgery_days_UPDATED",
               "et_present", "mgmt_available", "in_split_3T"])
    os.makedirs(TABLES, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
    out_rows = []
    for i in final:
        a = asm[i]; ch = a["chosen"]; m = man[i]
        thk = {}; row = {"ID": i, "GTR_over90percent": m["GTR_over90percent"],
                         "gtr_binary": 1 if m["GTR_over90percent"] == "Y" else 0}
        for canal, c in CH:
            s = ch[canal]
            row[f"path_{c}"] = os.path.join(RAWDATA, i, f"{i}_{c}.nii.gz")
            t = fnum(s["SliceThickness"]); thk[canal] = t
            row[f"slice_thickness_{c}"] = t if t is not None else ""
            row[f"pixel_spacing_{c}"] = f"{s['PixelSpacing0']}x{s['PixelSpacing1']}"
            row[f"shape_{c}"] = f"{s['Cols']}x{s['Rows']}x{s['NSlices']}"
            row[f"orientation_{c}"] = s["Axcodes"]
        for col in ("t1_path", "t1ce_path", "t2_path", "flair_path", "adc_path", "mask_path"):
            row[col] = m.get(col, "")
        fields = [field_of(s) for s in ch.values()]
        row["field_strength"] = max(fields)
        row["manufacturer"] = ch["T1"]["Manufacturer"]; row["model"] = ch["T1"]["Model"]
        tvals = [t for t in thk.values() if t is not None]
        row["max_slice_thickness_mm"] = max(tvals) if tvals else ""
        row["flair_anisotropic"] = bool(thk.get("FLAIR") and thk["FLAIR"] > ANISO_MM)
        row["n_anisotropic_channels"] = sum(1 for t in tvals if t > ANISO_MM)
        row["seq_confidence"] = a["conf"]; row["seq_validated"] = "NA"
        row["study_same_session"] = a["same_session"]
        row["n_sessions"] = a["n_sessions"]
        row["session_gap_days_max"] = a["session_gap_days_max"]
        row["Age_at_scan_years"] = NA(m.get("Age_at_scan_years"))
        row["Gender"] = NA(m.get("Gender")); row["IDH1"] = NA(m.get("IDH1"))
        row["MGMT"] = NA(m.get("MGMT")); row["Survival_from_surgery_days_UPDATED"] = NA(m.get("Survival_from_surgery_days_UPDATED"))
        etv = NA(et_present.get(i, ""))
        row["et_present"] = etv
        row["mgmt_available"] = bool(NA(m.get("MGMT")))
        row["in_split_3T"] = i in split_ids
        out_rows.append(row)

    # asserts de integridad
    ids_final = [r["ID"] for r in out_rows]
    assert len(ids_final) == len(set(ids_final)), "IDs duplicados en cohort_final"
    n_old_ok = n_new_pending = 0
    for r in out_rows:
        for col in ("t1_path", "t1ce_path", "t2_path", "flair_path"):
            assert os.path.exists(r[col]), f"ruta ANTIGUA no existe: {r[col]}"
        n_old_ok += 1
        for _, c in CH:
            p = r[f"path_{c}"]
            assert os.path.abspath(p).startswith(os.path.abspath(RAWDATA)), f"path_{c} fuera del árbol: {p}"
            if not os.path.exists(p): n_new_pending += 1

    outp = os.path.join(TABLES, "cohort_final.csv"); tmp = outp + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in out_rows: w.writerow({k: r.get(k, "") for k in cols})
    os.replace(tmp, outp)

    # impresión: cascada
    print(f"\n[{STAGE}] ===== CASCADA DE EXCLUSIÓN =====")
    for name, lost, keep, lst in flow:
        print(f"  {name:48s} pierde={lost:4d}  quedan={keep:4d}")
    print(f"  {'6. = COHORTE FINAL':48s} {'':11s} {len(final):4d}")
    print(f"\n  IDs perdidos por paso (motivo):")
    for name, lost, keep, lst in flow:
        if lst:
            print(f"   [{name}] ({lost})")
            for i, mot in lst[:60]:
                print(f"      {i}: {mot}")
    print(f"\n  materialización de píxeles: path_0000..3 pendientes de convertir "
          f"(stage 10+11) en {n_new_pending}/{len(final)*4} rutas; rutas antiguas OK en {n_old_ok}.")

    # CONSORT figure
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        os.makedirs(os.path.join(RESULTS, "figuras"), exist_ok=True)
        fig, ax = plt.subplots(figsize=(7.5, 9)); ax.axis("off")
        y = 1.0
        for name, lost, keep, lst in flow:
            ax.add_patch(plt.Rectangle((0.1, y - 0.06), 0.55, 0.05, fill=True, color="#e8eef7", ec="#33507a"))
            ax.text(0.375, y - 0.035, f"{name}\n→ n = {keep}", ha="center", va="center", fontsize=8)
            if lost:
                ax.add_patch(plt.Rectangle((0.72, y - 0.05), 0.24, 0.03, fill=True, color="#f7e8e8", ec="#a33"))
                ax.text(0.84, y - 0.035, f"excluidos −{lost}", ha="center", va="center", fontsize=7)
                ax.annotate("", xy=(0.72, y - 0.035), xytext=(0.65, y - 0.035), arrowprops=dict(arrowstyle="->"))
            if y < 1.0:
                ax.annotate("", xy=(0.375, y - 0.01), xytext=(0.375, y + 0.04), arrowprops=dict(arrowstyle="->"))
            y -= 0.12
        ax.add_patch(plt.Rectangle((0.1, y - 0.06), 0.55, 0.05, fill=True, color="#e6f2e6", ec="#2a6"))
        ax.text(0.375, y - 0.035, f"COHORTE FINAL\n→ n = {len(final)}", ha="center", va="center", fontsize=9, weight="bold")
        ax.set_xlim(0, 1); ax.set_ylim(y - 0.1, 1.05)
        ax.set_title("Diagrama de flujo de exclusiones (CONSORT) — cohorte hucalike", fontsize=10)
        figp = os.path.join(RESULTS, "figuras", "cohorte_flujo.png")
        fig.savefig(figp, dpi=130, bbox_inches="tight"); plt.close(fig)
        print(f"  CONSORT -> {figp}")
    except Exception as e:
        print(f"  (no se pudo generar CONSORT: {e})")

    # FASE C: reconciliación con split 3T
    reconcile(set(final), split_ids, asm, bypat)

    # FASE E: Tabla 1
    tabla1(out_rows)
    return 0


def reconcile(final_ids, split_ids, asm, bypat):
    print(f"\n[{STAGE}] ===== FASE C: RECONCILIACIÓN CON split 3T ({len(split_ids)}) =====")
    only_split = sorted(split_ids - final_ids)   # en split, no en mi cohorte
    only_mine = sorted(final_ids - split_ids)   # en mi cohorte, no en split
    print(f"  |mi cohorte|={len(final_ids)}  |split 3T|={len(split_ids)}")
    print(f"  en split y NO en mi cohorte: {len(only_split)}")
    print(f"  en mi cohorte y NO en split: {len(only_mine)}")
    def fields_of(i):
        a = asm.get(i)
        if a and a.get("status") == "ok":
            return sorted(set(field_of(s) for s in a["chosen"].values()))
        # sin ensamblado ok: campos de todas sus estructurales
        fs = set()
        for s in bypat.get(i, []):
            if classify(s) in ("T1fam", "T2", "FLAIR"):
                f = field_of(s)
                if f is not None: fs.add(f)
        return sorted(fs)
    os.makedirs(RESULTS, exist_ok=True)
    outp = os.path.join(RESULTS, "reconciliacion_3T.csv"); tmp = outp + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["ID", "en_mi_cohorte", "en_split_3T", "campos_estructurales", "motivo_exclusion_mia"])
        for i in sorted(final_ids | split_ids):
            mine = i in final_ids; insp = i in split_ids
            if mine and insp: continue
            mot = ""
            if not mine:
                a = asm.get(i)
                mot = a["motivo"] if a and a.get("status") == "excluir" else ("no evaluado" if a is None else "excluido en cascada")
            w.writerow([i, mine, insp, "|".join(str(x) for x in fields_of(i)), mot])
    os.replace(tmp, outp)
    print(f"  -> {outp}")
    print("  detalle 'en split y NO en mi cohorte' (campo real):")
    for i in only_split[:40]:
        print(f"    {i}: campos={fields_of(i)}  motivo={('excluido' if asm.get(i,{}).get('status')=='excluir' else '')} "
              f"{asm.get(i,{}).get('motivo','') if asm.get(i) else ''}")
    if only_mine:
        print("  detalle 'en mi cohorte y NO en split':")
        for i in only_mine[:40]:
            print(f"    {i}: campos={fields_of(i)}")
    print("\n  RECOMENDACIÓN (no regenero el split):")
    print("   - Si los 'solo split' tienen campo 1.5T -> el split 3T es MÁS LAXO que")
    print("     nuestro criterio; nuestra cascada (campo+completitud+confianza) es más")
    print("     estricta y mejor documentada. Revisar caso a caso arriba antes de decidir.")


def tabla1(rows):
    import numpy as np
    from scipy import stats
    print(f"\n[{STAGE}] ===== FASE E: TABLA 1 =====")
    n = len(rows)
    Y = [r for r in rows if r["gtr_binary"] == 1]; N = [r for r in rows if r["gtr_binary"] == 0]
    print(f"  n total = {n}  |  GTR-Y = {len(Y)} ({100*len(Y)/max(n,1):.1f}%)  GTR-N = {len(N)} ({100*len(N)/max(n,1):.1f}%)")

    def nums(rs, col):
        out = []
        for r in rs:
            try: out.append(float(r[col]))
            except (ValueError, TypeError): pass
        return np.array(out)
    ay, an = nums(Y, "Age_at_scan_years"), nums(N, "Age_at_scan_years")
    if len(ay) and len(an):
        p = stats.mannwhitneyu(ay, an).pvalue
        print(f"  Age: Y {ay.mean():.1f}±{ay.std():.1f} (med {np.median(ay):.0f} [{ay.min():.0f}-{ay.max():.0f}]) | "
              f"N {an.mean():.1f}±{an.std():.1f}  Mann-Whitney p={p:.3f}")
    # categóricas con chi2
    def chi2_by(col, values):
        tab = []
        for v in values:
            tab.append([sum(1 for r in Y if r[col] == v), sum(1 for r in N if r[col] == v)])
        tab = np.array(tab)
        try: p = stats.chi2_contingency(tab)[1]
        except Exception: p = float("nan")
        return tab, p
    for col, vals in [("Gender", ["M", "F"]),
                      ("IDH1", ["Wildtype", "NOS/NEC", "Mutated"]),
                      ("MGMT", ["Methylated", "Unmethylated", "Indeterminate"])]:
        tab, p = chi2_by(col, vals)
        cells = "  ".join(f"{v}:Y{tab[k,0]}/N{tab[k,1]}" for k, v in enumerate(vals))
        extra = ""
        if col == "MGMT":
            navail = sum(1 for r in rows if not r["mgmt_available"])
            extra = f"  (MGMT no disponible en {navail}; se reporta n por análisis, NO se imputa)"
        print(f"  {col}: {cells}  chi2 p={p:.3f}{extra}")
    # fabricante / modelo
    manu = collections.Counter(r["manufacturer"] for r in rows)
    model = collections.Counter(r["model"] for r in rows)
    print(f"  Fabricante: {dict(manu)}")
    print(f"  Modelo (top): {dict(sorted(model.items(), key=lambda x:-x[1])[:6])}")
    # resolución por secuencia
    print("  Resolución (slice_thickness mm) por canal:")
    for canal, c in [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]:
        v = nums(rows, f"slice_thickness_{c}")
        if len(v):
            dist = dict(sorted(collections.Counter(round(float(x), 1) for x in v).items()))
            print(f"    {canal:5s}: {dist}")
    naniso = sum(1 for r in rows if str(r["flair_anisotropic"]) == "True")
    print(f"  FLAIR anisotrópico (>{ANISO_MM}mm): {naniso}/{n} ({100*naniso/max(n,1):.0f}%)")
    net = sum(1 for r in rows if str(r["et_present"]) in ("0", "0.0", "False"))
    print(f"  sin ET (et_present=0): {net}")

    print("\n  COMPROBACIONES DE CONFUSOR:")
    # 1. fabricante x GTR
    manus = sorted(set(r["manufacturer"] for r in rows))
    tab = np.array([[sum(1 for r in Y if r["manufacturer"] == mm), sum(1 for r in N if r["manufacturer"] == mm)] for mm in manus])
    try: p1 = stats.chi2_contingency(tab)[1]
    except Exception: p1 = float("nan")
    print(f"   1. chi2 FABRICANTE×GTR p={p1:.3f}  -> {'CONFUSOR de centro/escáner' if p1<0.05 else 'sin señal de confusor'}")
    # 2. max_slice_thickness x GTR
    mt = nums(rows, "max_slice_thickness_mm"); gb = np.array([r["gtr_binary"] for r in rows if r["max_slice_thickness_mm"] not in ("", None)])
    if len(mt) == len(gb) and len(mt) > 3 and len(set(gb)) == 2:
        try:
            p2 = stats.pointbiserialr(gb, mt)
            print(f"   2. corr max_slice_thickness×GTR r={p2.correlation:.3f} p={p2.pvalue:.3f} "
                  f"-> {'resolución podría ser proxy de centro' if p2.pvalue<0.05 else 'sin correlación'}")
        except Exception as e:
            print(f"   2. (no calculable: {e})")

    os.makedirs(RESULTS, exist_ok=True)
    outp = os.path.join(RESULTS, "tabla1_cohorte.csv"); tmp = outp + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "GTR_Y", "GTR_N", "total", "p_value", "test"])
        w.writerow(["n", len(Y), len(N), n, "", ""])
        if len(ay) and len(an):
            w.writerow(["Age_mean", f"{ay.mean():.1f}", f"{an.mean():.1f}", f"{nums(rows,'Age_at_scan_years').mean():.1f}",
                        f"{stats.mannwhitneyu(ay,an).pvalue:.3f}", "Mann-Whitney"])
        for col, vals in [("Gender", ["M", "F"]), ("IDH1", ["Wildtype", "NOS/NEC", "Mutated"]),
                          ("MGMT", ["Methylated", "Unmethylated", "Indeterminate"])]:
            tab, p = chi2_by(col, vals)
            for k, v in enumerate(vals):
                w.writerow([f"{col}={v}", tab[k, 0], tab[k, 1], tab[k, 0] + tab[k, 1], f"{p:.3f}" if k == 0 else "", "chi2" if k == 0 else ""])
        w.writerow(["confusor_fabricante_x_GTR_p", "", "", "", f"{p1:.3f}", "chi2"])
    os.replace(tmp, outp)
    print(f"\n  -> {outp}")


if __name__ == "__main__":
    sys.exit(main())
