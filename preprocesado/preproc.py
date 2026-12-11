#!/usr/bin/env python3
import os, sys, csv, json, glob, time, shutil, subprocess, argparse, collections, tempfile, importlib, functools
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

# configuración (pipeline.env exportado)
def env(k, d=""): return os.environ.get(k, d)
GTR_DATA   = env("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
DICOM_IMG  = env("DICOM_IMAGES", GTR_DATA + "/../UPENN-GBM-DICOMs/Images")
MANIFEST   = env("MANIFEST", GTR_DATA + "/dataset_manifest.csv")
DICOM_META = env("DICOM_META", GTR_DATA + "/hucalike/tables/dicom_series_metadata.csv")
TABLES     = env("DIR_TABLES", GTR_DATA + "/hucalike/tables")
RESULTS    = env("RESULTS_ING", GTR_DATA + "/hucalike/results")
RAWDATA    = env("DIR_RAWDATA", GTR_DATA + "/hucalike/derivatives/rawdata")
DIR_N4     = env("DIR_N4",      GTR_DATA + "/hucalike/derivatives/n4")
DIR_COREG  = env("DIR_COREG",   GTR_DATA + "/hucalike/derivatives/coreg")
DIR_BMASK  = env("DIR_BRAINMASK", GTR_DATA + "/hucalike/derivatives/brainmask")
DIR_SEGIN  = env("DIR_SEG_INPUT", GTR_DATA + "/hucalike/derivatives/seg_input")
DIR_FSIN   = env("DIR_FASTSURFER_INPUT", GTR_DATA + "/hucalike/derivatives/fastsurfer_input")
STATE_DIR  = env("STATE_DIR",  GTR_DATA + "/PROYECTO_GTR/00_pipeline/state")
DCM2NIIX   = env("DCM2NIIX_BIN", "/usr/bin/dcm2niix")
HDBET      = env("HDBET_BIN",  GTR_DATA + "/.venv_preproc/bin/hd-bet")
HDBET_BATCH= int(env("HDBET_BATCH", "25"))
COHORT_CSV = os.path.join(TABLES, "cohort_final.csv")
QC_DIR     = os.path.join(RESULTS, "qc")
TIMINGS    = os.path.join(STATE_DIR, "timings.jsonl")
COHORT_FS_QC = env("FASTSURFER_QC", GTR_DATA + "/fastsurfer/qc_cohort_503.csv")

CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
REF = os.environ.get("REF_CHANNEL", "0000")
REF_NAME = {c: n for n, c in CH}[REF]
HDBET_DEVICE = os.environ.get("HDBET_DEVICE", "cuda")
WRITE_FS_INPUT = os.environ.get("FASTSURFER_INPUT", "1") == "1"   # HUCA: 0 (sin FastSurfer)

DRY_RUN = False
def dry(msg): print(f"      (dry-run) {msg}")

# import de la lógica de cascada (assemble/classify)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cf = importlib.import_module("13_cohort_filter")


def sentinel(stage, key): return os.path.join(STATE_DIR, stage, f"{key}.DONE")
def is_done(stage, key):  return os.path.exists(sentinel(stage, key))
def mark_done(stage, key):
    if DRY_RUN: return
    os.makedirs(os.path.dirname(sentinel(stage, key)), exist_ok=True)
    open(sentinel(stage, key), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S\n"))

def record_timing(stage, key, sec, status):
    if DRY_RUN: return
    os.makedirs(os.path.dirname(TIMINGS), exist_ok=True)
    with open(TIMINGS, "a") as fh:
        fh.write(json.dumps(dict(stage=stage, id=key, sec=round(sec, 2), status=status,
                                 ts=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")

def _worker_init():
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

def _run_one(stage, fn, key):
    t = time.time()
    try:
        fn(key); dt = time.time() - t
        record_timing(stage, key, dt, "ok"); mark_done(stage, key)
        return (key, "ok", dt)
    except Exception as e:
        dt = time.time() - t; record_timing(stage, key, dt, "fail")
        return (key, f"fail:{e}", dt)

def run_items(stage, items, fn, limit, force, nproc=1):
    """Motor por-ítem: idempotencia, aislamiento de fallos, timing, paralelo opcional."""
    if limit > 0: items = items[:limit]
    todo = [k for k in items if force or not is_done(stage, k)]
    skip = len(items) - len(todo)
    if DRY_RUN:
        print(f"  (dry-run) [{stage}] {len(todo)} pacientes pendientes de "
              f"{fn.__name__}() (skip={skip} por sentinela por-paciente); NO se ejecuta nada")
        for k in todo[:20]: dry(f"[{stage}] {fn.__name__}({k})")
        if len(todo) > 20: dry(f"[{stage}] … y {len(todo)-20} pacientes más")
        print(f"[{stage}] (dry-run) pendientes={len(todo)} skip={skip} nproc={nproc} (limit={limit or '-'})")
        return 0
    ok = fail = 0
    def _report(key, status, dt):
        nonlocal ok, fail
        if status == "ok": ok += 1; print(f"  [{stage}] DONE {key} ({dt:.1f}s)")
        else: fail += 1; print(f"  [{stage}] FAIL {key} ({dt:.1f}s): {status[5:]}")
    if nproc > 1 and len(todo) > 1:
        from multiprocessing import Pool
        with Pool(nproc, initializer=_worker_init) as pool:
            for key, status, dt in pool.imap_unordered(functools.partial(_run_one, stage, fn), todo):
                _report(key, status, dt)
    else:
        for key in todo:
            _report(*_run_one(stage, fn, key))
    print(f"[{stage}] ok={ok} skip={skip} fail={fail} nproc={nproc} (limit={limit or '-'})")
    return fail

def upsert_qc(name, row):
    """Actualiza (por ID) una fila en QC_DIR/<name>.csv, escritura atómica."""
    if DRY_RUN:
        dry(f"actualizaría {name}.csv -> {row}"); return
    os.makedirs(QC_DIR, exist_ok=True)
    path = os.path.join(QC_DIR, name + ".csv")
    rows = {}; cols = []
    if os.path.exists(path):
        r = list(csv.DictReader(open(path)))
        cols = list(r[0].keys()) if r else []
        rows = {x["ID"]: x for x in r}
    for k in row:
        if k not in cols: cols.append(k)
    rows[row["ID"]] = {**rows.get(row["ID"], {}), **{k: row.get(k, "") for k in row}}
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for _id in sorted(rows): w.writerow({c: rows[_id].get(c, "") for c in cols})
    os.replace(tmp, path)


_META_CACHE = None
def load_meta():
    global _META_CACHE
    if _META_CACHE is None:
        rows = list(csv.DictReader(open(DICOM_META)))
        bypat = collections.defaultdict(list)
        for r in rows: bypat[r["ID"]].append(r)
        man = {r["ID"]: r for r in csv.DictReader(open(MANIFEST))}
        _META_CACHE = (bypat, man)
    return _META_CACHE

_ONLY_IDS = None

def analysis_ids():
    ids = [r["ID"] for r in csv.DictReader(open(COHORT_CSV))]
    if _ONLY_IDS is not None:
        falta = [i for i in _ONLY_IDS if i not in set(ids)]
        assert not falta, f"--ids: no están en la cohorte: {falta}"
        ids = [i for i in ids if i in _ONLY_IDS]
    return ids

def pick_t1(series):
    """Elige la mejor T1 nativa (T1fam más temprana) o None. Para oportunistas."""
    for s in series: s["fam"] = cf.classify(s)
    t1s = [s for s in series if s["fam"] == "T1fam"]
    if not t1s: return None
    return sorted(t1s, key=cf.order_key)[0]

def opportunistic_ids(analysis_set):
    bypat, man = load_meta()
    out = []
    for i in man:
        if i in analysis_set or i not in bypat: continue
        if (man[i].get("GTR_over90percent") or "").strip() not in ("Y", "N"): continue
        if pick_t1(bypat[i]) is not None: out.append(i)
    return sorted(out)


def _dcm2niix_series(studydir, series_number, dst_nii):
    """Convierte el directorio de estudio elegido y deja dst_nii (+ .json)."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([DCM2NIIX, "-z", "y", "-b", "y", "-ba", "n", "-p", "y",
                            "-f", "%s_%d", "-o", td, studydir],
                           capture_output=True, text=True)
        salida = (p.stdout or "") + "\n" + (p.stderr or "")
        niis = sorted(glob.glob(os.path.join(td, "*.nii.gz")))
        if not niis:
            cola = " | ".join(l.strip() for l in salida.strip().splitlines()[-4:])
            raise RuntimeError(f"dcm2niix rc={p.returncode} no produjo NIfTI en {studydir}: {cola}")
        pick = niis[0]
        if len(niis) > 1:
            for n in niis:
                j = n[:-7] + ".json"
                if os.path.exists(j):
                    try:
                        if str(json.load(open(j)).get("SeriesNumber", "")) == str(series_number):
                            pick = n; break
                    except Exception: pass
        os.makedirs(os.path.dirname(dst_nii), exist_ok=True)
        shutil.move(pick, dst_nii)
        jp = pick[:-7] + ".json"
        if os.path.exists(jp): shutil.move(jp, dst_nii[:-7] + ".json")
    warns = [l.strip() for l in salida.splitlines()
             if l.strip().startswith("Warning") or "not equidistant" in l or "Missing images" in l]
    if p.returncode != 0:
        warns.append(f"dcm2niix rc={p.returncode} (NIfTI producido igualmente)")
    return warns


# reparación de series con CORTES AUSENTES
def _series_slice_proj(studydir, series_number, u):
    """Posición de cada corte de la serie proyectada sobre el eje `u` (unitario,"""
    try:
        import SimpleITK as sitk
    except Exception:
        return []
    rd = sitk.ImageFileReader(); proj = []
    for p in glob.glob(os.path.join(studydir, "**", "*"), recursive=True):
        if not os.path.isfile(p): continue
        try:
            rd.SetFileName(p); rd.ReadImageInformation()
            if (rd.HasMetaDataKey("0020|0011")
                    and rd.GetMetaData("0020|0011").strip() != str(series_number).strip()):
                continue
            x, y, z = [float(v) for v in rd.GetMetaData("0020|0032").split("\\")]
            proj.append(float(np.dot(u, [-x, -y, z])))   # LPS -> RAS
        except Exception:
            continue
    return sorted(proj)


def _fix_slice_gaps(dst_nii, studydir, series_number):
    """Reconstruye el volumen sobre la rejilla EQUIDISTANTE REAL cuando la serie"""
    import nibabel as nib
    im = nib.load(dst_nii); A = im.affine.copy(); nz = im.shape[2]
    u = A[:3, 2] / np.linalg.norm(A[:3, 2])
    proj = np.array(_series_slice_proj(studydir, series_number, u))
    if proj.size != nz or nz < 3: return (0, nz, nz)   # no casa: no tocamos nada
    d = np.diff(proj)
    step = float(np.min(np.round(d, 4)))
    if step <= 0: return (0, nz, nz)
    idx = np.rint((proj - proj[0]) / step).astype(int)
    nz2 = int(idx[-1]) + 1
    if nz2 == nz: return (0, nz, nz)   # ya equidistante
    if not np.isclose(proj[0], float(np.dot(u, A[:3, 3])), atol=1e-2):
        return (0, nz, nz)   # supuesto de orden no verificado
    arr = np.asanyarray(im.dataobj)
    new = np.zeros(arr.shape[:2] + (nz2,), dtype=arr.dtype)
    lleno = np.zeros(nz2, bool)
    for k, j in enumerate(idx):
        new[:, :, j] = arr[:, :, k]; lleno[j] = True
    for j in np.where(~lleno)[0]:
        lo = j - 1
        while lo >= 0 and not lleno[lo]: lo -= 1
        hi = j + 1
        while hi < nz2 and not lleno[hi]: hi += 1
        if lo < 0:    new[:, :, j] = new[:, :, hi]
        elif hi >= nz2: new[:, :, j] = new[:, :, lo]
        else:
            w = (j - lo) / (hi - lo)
            new[:, :, j] = ((1 - w) * new[:, :, lo].astype(np.float32)
                            + w * new[:, :, hi].astype(np.float32)).astype(arr.dtype)
    A[:3, 2] = u * step   # espaciado z = paso real
    out = nib.Nifti1Image(new, A, im.header)
    out.header.set_zooms(tuple(np.abs(np.linalg.norm(A[:3, i])) for i in range(3)))
    nib.save(out, dst_nii)
    return (int((~lleno).sum()), nz, nz2)

def do_convert_analysis(pid):
    """Los 4 canales. NINGÚN canal aborta a los siguientes: un fallo se acumula y"""
    bypat, _ = load_meta()
    a = cf.assemble(pid, bypat[pid])
    if a["status"] != "ok":
        raise RuntimeError(f"assemble != ok ({a.get('motivo')})")
    outdir = os.path.join(RAWDATA, pid); os.makedirs(outdir, exist_ok=True)
    errores = []; avisos = []; reparados = []
    for canal, c in CH:
        s = a["chosen"][canal]
        dst = os.path.join(outdir, f"{pid}_{c}.nii.gz")
        if os.path.exists(dst): continue
        studydir = os.path.join(DICOM_IMG, s["ID_norm"], s["study"])
        try:
            w = _dcm2niix_series(studydir, s["SeriesNumber"], dst)
            if w: avisos += [f"{canal}:{x}" for x in w]
            # cortes ausentes -> rejilla equidistante real (ver _fix_slice_gaps)
            if any(("not equidistant" in x) or ("Interslice distance varies" in x)
                   or ("Missing images" in x) for x in w):
                n_gap, nz0, nz1 = _fix_slice_gaps(dst, studydir, s["SeriesNumber"])
                if n_gap:
                    reparados.append(f"{canal}:{n_gap}cortes_interpolados({nz0}->{nz1})")
                    print(f"  [convert] {pid} {canal}: serie con {n_gap} cortes AUSENTES; "
                          f"rejilla reconstruida {nz0}->{nz1} cortes (interpolación lineal)")
        except Exception as e:
            errores.append(f"{canal}({c}): {e}")
    upsert_qc("qc_convert", dict(ID=pid,
                                 convert_warn="; ".join(avisos)[:500],
                                 convert_gapfix="; ".join(reparados)[:200],
                                 convert_err="; ".join(errores)[:500]))
    if errores:
        raise RuntimeError("; ".join(errores))
    faltan = [c for _, c in CH if not os.path.exists(os.path.join(outdir, f"{pid}_{c}.nii.gz"))]
    assert not faltan, f"{pid}: faltan canales {faltan} tras convert"

def do_convert_opportunistic(pid):
    bypat, _ = load_meta()
    s = pick_t1(bypat[pid])
    if s is None: raise RuntimeError("sin T1 usable")
    outdir = os.path.join(RAWDATA, pid); os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, f"{pid}_0000.nii.gz")
    if not os.path.exists(dst):
        _dcm2niix_series(os.path.join(DICOM_IMG, s["ID_norm"], s["study"]), s["SeriesNumber"], dst)
    open(os.path.join(outdir, "OPPORTUNISTIC_T1_ONLY.txt"), "w").write(
        "T1 oportunista: fuera de la cohorte de análisis (444). Solo para recuperación anatómica.\n")

def cmd_convert(args):
    np_ = getattr(args, "nproc", 1)
    if DRY_RUN:
        print(f"  (dry-run) [convert] comando por canal: {DCM2NIIX} -z y -b y -ba n -p y "
              f"-f %s_%d -o <tmp> <DICOM_IMAGES>/<ID_norm>/<estudio>  -> {RAWDATA}/<ID>/<ID>_000X.nii.gz")
    aset = set(analysis_ids())
    fails = run_items("convert", analysis_ids(), do_convert_analysis, args.limit, args.force, np_)
    if not args.no_opportunistic:
        opp = opportunistic_ids(aset)
        print(f"[convert] oportunistas con T1 usable (fuera de análisis): {len(opp)}")
        fails += run_items("convert_opp", opp, do_convert_opportunistic, args.limit, args.force, np_)
    return fails


# FASE 2 — n4: N4 bias field correction por canal, espacio nativo
def do_n4(pid):
    import ants
    indir = os.path.join(RAWDATA, pid); outdir = os.path.join(DIR_N4, pid)
    os.makedirs(outdir, exist_ok=True)
    chans = [c for _, c in CH if os.path.exists(os.path.join(indir, f"{pid}_{c}.nii.gz"))]
    for c in chans:
        dst = os.path.join(outdir, f"{pid}_{c}.nii.gz")
        if os.path.exists(dst): continue
        img = ants.image_read(os.path.join(indir, f"{pid}_{c}.nii.gz"))
        corr = ants.n4_bias_field_correction(img, shrink_factor=4,
                    convergence={"iters": [50, 50, 50, 50], "tol": 1e-7})
        ants.image_write(corr, dst)
    upsert_qc("qc_n4", dict(ID=pid, n4_channels=len(chans),
                            n4_complete=int(len(chans) == 4)))

def _png_n4(pid, out_png):
    """Antes/después de N4 (corte axial medio) + campo de sesgo estimado."""
    import ants, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    raw = ants.image_read(os.path.join(RAWDATA, pid, f"{pid}_0000.nii.gz"))
    n4  = ants.image_read(os.path.join(DIR_N4, pid, f"{pid}_0000.nii.gz"))
    A = raw.numpy(); B = n4.numpy(); z = A.shape[2] // 2
    bias = np.divide(A, np.where(B > 0, B, np.nan))
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for k, (im, ti) in enumerate([(A, "T1 crudo"), (B, "T1 tras N4"),
                                  (bias, "campo de sesgo (crudo/N4)")]):
        sl = np.rot90(im[:, :, z])
        vmax = np.nanpercentile(sl, 99) if k < 2 else np.nanpercentile(sl, 98)
        vmin = 0 if k < 2 else np.nanpercentile(sl, 2)
        ax[k].imshow(sl, cmap="gray" if k < 2 else "magma", vmin=vmin, vmax=vmax)
        ax[k].set_title(f"{ti}"); ax[k].axis("off")
    fig.suptitle(f"N4 — {pid} (corte axial medio)", fontsize=11)
    fig.tight_layout(); os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches="tight"); plt.close(fig)

def cmd_n4(args):
    ids = analysis_ids()
    fails = run_items("n4", ids, do_n4, args.limit, args.force, getattr(args, "nproc", 1))
    png_ids = args.png_ids.split(",") if args.png_ids else fail_case_ids(ids)
    if DRY_RUN:
        dry(f"[n4] generaría PNG antes/después en {os.path.join(QC_DIR,'n4_png')} "
            f"para {[p for p in png_ids if p]}")
        return fails
    for pid in [p for p in png_ids if p]:
        try:
            if not os.path.exists(os.path.join(RAWDATA, pid, f"{pid}_0000.nii.gz")):
                do_convert_analysis(pid)   # casos FAIL: convertir bajo demanda
            if not os.path.exists(os.path.join(DIR_N4, pid, f"{pid}_0000.nii.gz")):
                do_n4(pid)
        except Exception as e:
            print(f"  (prep PNG {pid} falló: {e})"); continue
        out = os.path.join(QC_DIR, "n4_png", f"{pid}_n4.png")
        try: _png_n4(pid, out); print(f"  [n4] PNG antes/después -> {out}")
        except Exception as e: print(f"  (PNG {pid} falló: {e})")
    return fails

def fail_case_ids(analysis_ids_list, want=("UPENN-GBM-00260_11", "UPENN-GBM-00104_11", "UPENN-GBM-00606_11")):
    aset = set(analysis_ids_list)
    have = [w for w in want if w in aset]
    if len(have) >= 3: return have[:3]
    extra = []
    if os.path.exists(COHORT_FS_QC):
        for r in csv.DictReader(open(COHORT_FS_QC)):
            i = r.get("ID", "")
            if i in aset and i not in have and str(r.get("qc_zone", "")).upper() == "FAIL":
                extra.append(i)
    return (have + extra)[:3]


def _mi(a, b):
    import ants
    try: return float(ants.image_mutual_information(a, b))
    except Exception: return float("nan")

def _head_dice(a, b):
    """Dice de máscaras de cabeza (Otsu) de dos imágenes en la misma rejilla."""
    import ants
    ma = ants.get_mask(a, cleanup=0).numpy() > 0
    mb = ants.get_mask(b, cleanup=0).numpy() > 0
    inter = np.logical_and(ma, mb).sum(); s = ma.sum() + mb.sum()
    return float(2 * inter / s) if s else float("nan")

def do_coreg(pid):
    import ants
    n4 = os.path.join(DIR_N4, pid); outdir = os.path.join(DIR_COREG, pid)
    xfmdir = os.path.join(outdir, "xfm"); os.makedirs(xfmdir, exist_ok=True)
    t1p = os.path.join(n4, f"{pid}_{REF}.nii.gz")
    if not os.path.exists(t1p): raise RuntimeError(f"sin {REF_NAME} N4 (referencia)")
    fixed = ants.image_read(t1p)
    ants.image_write(fixed, os.path.join(outdir, f"{pid}_{REF}.nii.gz"))   # referencia = identidad
    qc = dict(ID=pid, ref=REF_NAME)
    for canal, c in [x for x in CH if x[1] != REF]:
        mp = os.path.join(n4, f"{pid}_{c}.nii.gz")
        if not os.path.exists(mp):
            qc[f"mi_before_{c}"] = qc[f"mi_after_{c}"] = qc[f"headdice_{c}"] = ""
            continue
        moving = ants.image_read(mp)
        before = ants.resample_image_to_target(moving, fixed, interp_type="linear")
        mi_before = _mi(fixed, before)
        reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid",
                                aff_metric="mattes", aff_sampling=32)
        warped = reg["warpedmovout"]   # interp lineal, rejilla de T1
        ants.image_write(warped, os.path.join(outdir, f"{pid}_{c}.nii.gz"))
        if reg["fwdtransforms"]:
            shutil.copy(reg["fwdtransforms"][0], os.path.join(xfmdir, f"{canal}_to_{REF_NAME}.mat"))
        mi_after = _mi(fixed, warped)
        qc[f"mi_before_{c}"] = round(mi_before, 4); qc[f"mi_after_{c}"] = round(mi_after, 4)
        qc[f"headdice_{c}"] = round(_head_dice(fixed, warped), 4)
    improved = all(qc.get(f"mi_after_{c}", 0) <= qc.get(f"mi_before_{c}", 0)
                   for _, c in [x for x in CH if x[1] != REF]
                   if qc.get(f"mi_after_{c}") not in ("", None))
    qc["coreg_improved"] = int(bool(improved))
    shapes = []
    for _, c in CH:
        f = os.path.join(outdir, f"{pid}_{c}.nii.gz")
        if os.path.exists(f):
            im = ants.image_read(f); shapes.append((im.shape, tuple(np.round(im.spacing, 4))))
    qc["grid_consistent"] = int(len(set(shapes)) == 1)
    upsert_qc("qc_coreg", qc)

def cmd_coreg(args):
    return run_items("coreg", analysis_ids(), do_coreg, args.limit, args.force, getattr(args, "nproc", 1))


# FASE 4 — qc-enhance: realce T1 vs T1ce (¿intercambiados?)
def do_enhance(pid):
    import ants
    cdir = os.path.join(DIR_COREG, pid)
    t1 = ants.image_read(os.path.join(cdir, f"{pid}_0000.nii.gz")).numpy()
    t1ce = ants.image_read(os.path.join(cdir, f"{pid}_0001.nii.gz")).numpy()
    thr = _otsu(t1[t1 > 0])
    tissue = (t1 > thr) & (t1ce > 0)
    if tissue.sum() < 1000: raise RuntimeError("máscara de tejido vacía")
    m1, m2 = np.median(t1[tissue]), np.median(t1ce[tissue])
    if m1 <= 0 or m2 <= 0: raise RuntimeError("mediana no positiva")
    diff = (t1ce[tissue] / m2) - (t1[tissue] / m1)   # normalizadas por su mediana
    stat = float(np.mean(np.sort(diff)[-max(1, diff.size // 100):]))   # media del 1% superior
    return stat

def _otsu(v):
    v = v[np.isfinite(v)]
    if v.size == 0: return 0.0
    hist, edges = np.histogram(v, bins=256)
    p = hist / hist.sum(); w = np.cumsum(p); mu = np.cumsum(p * ((edges[:-1] + edges[1:]) / 2))
    muT = mu[-1]; denom = w * (1 - w)
    sigma = np.where(denom > 0, (muT * w - mu) ** 2 / np.where(denom > 0, denom, 1), 0)
    return float(((edges[:-1] + edges[1:]) / 2)[int(np.argmax(sigma))])

def _enh_one(pid):
    try: return (pid, do_enhance(pid))
    except Exception as e: return (pid, f"ERR:{e}")

def cmd_qc_enhance(args):
    ids = [i for i in analysis_ids()
           if os.path.exists(os.path.join(DIR_COREG, i, f"{i}_0001.nii.gz"))]
    if args.limit > 0: ids = ids[:args.limit]
    np_ = getattr(args, "nproc", 1)
    if DRY_RUN:
        print(f"  (dry-run) [qc-enhance] calcularía el estadístico de realce de {len(ids)} "
              f"pacientes con T1ce coregistrada y actualizaría qc_enhance.csv + "
              f"cohort_final.csv (enhance_stat, enhance_t1t1ce_ok, seq_confidence); NO se ejecuta nada")
        for p in ids[:20]: dry(f"[qc-enhance] do_enhance({p})")
        if len(ids) > 20: dry(f"[qc-enhance] … y {len(ids)-20} pacientes más")
        return 0
    if np_ > 1 and len(ids) > 1:
        from multiprocessing import Pool
        with Pool(np_, initializer=_worker_init) as pool:
            results = list(pool.imap_unordered(_enh_one, ids))
    else:
        results = [_enh_one(p) for p in ids]
    stats = {}
    for pid, s in results:
        if isinstance(s, str):
            print(f"  [qc-enhance] FAIL {pid}: {s[4:]}"); continue
        stats[pid] = s
        upsert_qc("qc_enhance", dict(ID=pid, enhance_stat=round(s, 4),
                                     enhance_ok=int(s > 0.02),
                                     enhance_flag=("positive" if s > 0.02 else
                                                   ("near_zero" if abs(s) <= 0.02 else "negative"))))
    if stats:
        v = np.array(list(stats.values()))
        print(f"\n[qc-enhance] n={len(v)}  distribución del estadístico de realce (1% superior de T1ce−T1):")
        print(f"  media={v.mean():+.4f}  mediana={np.median(v):+.4f}  min={v.min():+.4f}  max={v.max():+.4f}")
        for lab, lo, hi in [("NEG (<-0.02, posible intercambio)", -9, -0.02),
                            ("≈0 [-0.02,0.02]", -0.02, 0.02),
                            ("POS >0.02 (realce esperado)", 0.02, 9)]:
            n = int(((v > lo) & (v <= hi)).sum()); print(f"  {lab}: {n}")
        # histograma ASCII
        edges = np.linspace(min(-0.05, v.min()), max(0.4, v.max()), 21)
        h, _ = np.histogram(v, bins=edges)
        for k in range(len(h)):
            print(f"   {edges[k]:+.2f}|{'█'*h[k]} {h[k]}")
        _merge_enhance_to_cohort(stats)
    return 0

def _merge_enhance_to_cohort(stats):
    rows = list(csv.DictReader(open(COHORT_CSV)))
    cols = list(rows[0].keys())
    for nc in ("enhance_stat", "enhance_t1t1ce_ok"):
        if nc not in cols: cols.append(nc)
    for r in rows:
        s = stats.get(r["ID"])
        if s is not None:
            r["enhance_stat"] = round(s, 4)
            ok = s > 0.02
            r["enhance_t1t1ce_ok"] = int(ok)
            if not ok and r.get("seq_confidence") in ("ALTA", "MEDIA"):
                r["seq_confidence"] = r["seq_confidence"] + "→REVISAR(realce)"
        else:
            r.setdefault("enhance_stat", ""); r.setdefault("enhance_t1t1ce_ok", "")
    tmp = COHORT_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp, COHORT_CSV)
    print(f"[qc-enhance] cohort_final.csv actualizado (enhance_stat, enhance_t1t1ce_ok, seq_confidence)")


def _channel_digest(arr):
    """Huella de contenido de un canal: sha1 exacto + (media, desv) redondeadas."""
    import hashlib
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return (hashlib.sha1(a.tobytes()).hexdigest(),
            round(float(a.mean()), 6), round(float(a.std()), 6))


def _assert_seg_input_channels(pid, digests, shapes):
    faltan = [c for _, c in CH if c not in digests]
    assert not faltan, (f"{pid}: seg_input INCOMPLETO, faltan canales {faltan} "
                        f"(el segmentador exige los 4: ¿conversión fallida?)")
    assert len(set(shapes)) == 1, f"{pid}: canales seg_input con shape/espaciado distintos: {set(shapes)}"
    porhuella = collections.defaultdict(list)
    for c, d in digests.items(): porhuella[d].append(c)
    dup = [sorted(v) for v in porhuella.values() if len(v) > 1]
    assert not dup, (f"{pid}: canales seg_input IDÉNTICOS entre sí {dup} "
                     f"(canal replicado, no 4 modalidades distintas)")


def _apply_mask_and_stage(pid, mask_path):
    import ants
    mask = ants.image_read(mask_path)
    mnp = mask.numpy() > 0.5
    # seg_input: 4 canales coregistrados, sin cráneo
    os.makedirs(os.path.join(DIR_SEGIN, pid), exist_ok=True)
    shapes = []; digests = {}
    for _, c in CH:
        src = os.path.join(DIR_COREG, pid, f"{pid}_{c}.nii.gz")
        if not os.path.exists(src): continue
        im = ants.image_read(src); arr = im.numpy() * mnp
        out = ants.from_numpy(arr, origin=im.origin, spacing=im.spacing, direction=im.direction)
        dst = os.path.join(DIR_SEGIN, pid, f"{pid}_{c}.nii.gz")
        ants.image_write(out, dst)
        shapes.append((im.shape, tuple(np.round(im.spacing, 4))))
        digests[c] = _channel_digest(arr)
    _assert_seg_input_channels(pid, digests, shapes)
    # fastsurfer_input: T1_n4 CON cráneo
    if WRITE_FS_INPUT:
        os.makedirs(os.path.join(DIR_FSIN, pid), exist_ok=True)
        shutil.copy(os.path.join(DIR_N4, pid, f"{pid}_0000.nii.gz"),
                    os.path.join(DIR_FSIN, pid, "T1_n4.nii.gz"))
    # QC: volumen de máscara en mL
    vox = float(np.prod(mask.spacing)); vol = mnp.sum() * vox / 1000.0
    ok = 900 <= vol <= 1900
    upsert_qc("qc_brainmask", dict(ID=pid, mask_vol_ml=round(vol, 1), mask_vol_ok=int(ok)))
    return vol, ok

def brainmask_products_ok(pid):
    """Los 3 productos de la FASE 5 de UN paciente, comprobados EN DISCO:"""
    if not os.path.exists(os.path.join(DIR_BMASK, pid, "brainmask.nii.gz")): return False
    if WRITE_FS_INPUT and not os.path.exists(os.path.join(DIR_FSIN, pid, "T1_n4.nii.gz")): return False
    n_coreg = sum(os.path.exists(os.path.join(DIR_COREG, pid, f"{pid}_{c}.nii.gz")) for _, c in CH)
    n_seg   = sum(os.path.exists(os.path.join(DIR_SEGIN, pid, f"{pid}_{c}.nii.gz")) for _, c in CH)
    return n_seg > 0 and n_seg == n_coreg


def _brainmask_migrate_batch_sentinels():
    d = os.path.join(STATE_DIR, "brainmask")
    viejos = sorted(glob.glob(os.path.join(d, "batch_*.DONE")))
    pend = [pid for pid in analysis_ids()
            if not is_done("brainmask", pid) and brainmask_products_ok(pid)]
    if DRY_RUN:
        if pend or viejos:
            print(f"  (dry-run) [brainmask] migraría {len(pend)} sentinelas de paciente "
                  f"(productos en disco) y archivaría {len(viejos)} sentinelas de lote "
                  f"en _legacy_batch/")
        return len(pend)
    for pid in pend: mark_done("brainmask", pid)
    if viejos:
        arch = os.path.join(d, "_legacy_batch")
        os.makedirs(arch, exist_ok=True)
        for f in viejos: shutil.move(f, os.path.join(arch, os.path.basename(f)))
    if pend or viejos:
        print(f"[brainmask] migración de sentinelas: {len(pend)} pacientes marcados por "
              f"productos en disco; {len(viejos)} sentinelas de lote archivados en _legacy_batch/")
    return len(pend)


def do_brainmask_batch(batch_ids):
    """HD-BET en 1 llamada por lote (amortiza los ~16 s de carga del modelo) y"""
    res = {pid: "no procesado" for pid in batch_ids}
    with tempfile.TemporaryDirectory() as tin, tempfile.TemporaryDirectory() as tout:
        present = []
        for pid in batch_ids:
            t1 = os.path.join(DIR_N4, pid, f"{pid}_{REF}.nii.gz")   # HD-BET sobre la referencia
            if os.path.exists(t1):
                os.symlink(t1, os.path.join(tin, f"{pid}.nii.gz")); present.append(pid)
            else:
                res[pid] = "sin T1 N4"
        if not present: return res
        penv = dict(os.environ)
        if os.environ.get("HDBET_THREADS"):
            penv["OMP_NUM_THREADS"] = penv["MKL_NUM_THREADS"] = os.environ["HDBET_THREADS"]
        p = subprocess.run([HDBET, "-i", tin, "-o", tout, "-device", HDBET_DEVICE, "--save_bet_mask"],
                           capture_output=True, text=True, env=penv)
        if p.returncode != 0:
            cola = " | ".join(((p.stderr or p.stdout) or "").strip().splitlines()[-3:])
            for pid in present: res[pid] = f"HD-BET rc={p.returncode}: {cola}"
            return res
        for pid in present:
            try:
                # HD-BET escribe <ID>.nii.gz (cerebro) y <ID>_bet.nii.gz (máscara)
                msk = os.path.join(tout, f"{pid}_bet.nii.gz")
                if not os.path.exists(msk):
                    cand = glob.glob(os.path.join(tout, f"{pid}*bet*.nii.gz"))
                    msk = cand[0] if cand else None
                if not msk or not os.path.exists(msk):
                    raise RuntimeError("HD-BET no produjo máscara")
                os.makedirs(os.path.join(DIR_BMASK, pid), exist_ok=True)
                dst = os.path.join(DIR_BMASK, pid, "brainmask.nii.gz")
                shutil.copy(msk, dst)
                _apply_mask_and_stage(pid, dst)
                res[pid] = None
            except Exception as e:
                res[pid] = str(e)
    return res


def cmd_brainmask(args):
    """Sentinela por PACIENTE (no por lote). El lote sigue existiendo, pero solo"""
    ids = [i for i in analysis_ids()
           if os.path.exists(os.path.join(DIR_N4, i, f"{i}_{REF}.nii.gz"))]
    if args.limit > 0: ids = ids[:args.limit]
    if not args.force: _brainmask_migrate_batch_sentinels()
    def hecho(i):
        return brainmask_products_ok(i) and (DRY_RUN or is_done("brainmask", i))
    todo = [i for i in ids if args.force or not hecho(i)]
    skip = len(ids) - len(todo)
    batches = [todo[i:i + HDBET_BATCH] for i in range(0, len(todo), HDBET_BATCH)]

    if DRY_RUN:
        print(f"  (dry-run) [brainmask] {len(todo)} pacientes pendientes (skip={skip}) en "
              f"{len(batches)} lotes de {HDBET_BATCH}; NO se ejecuta HD-BET")
        for bi, b in enumerate(batches[:3]):
            dry(f"[brainmask] lote {bi}: {HDBET} -i <tmp:{len(b)} enlaces> -o <tmp> "
                f"-device {HDBET_DEVICE} --save_bet_mask   [{b[0]} … {b[-1]}]")
        if len(batches) > 3: dry(f"[brainmask] … y {len(batches)-3} lotes más")
        print(f"[brainmask] (dry-run) pendientes={len(todo)} skip={skip} lotes={len(batches)}")
        return 0

    ok = fail = 0
    for bi, batch in enumerate(batches):
        t = time.time()
        res = do_brainmask_batch(batch)
        dt = time.time() - t
        for pid in batch:
            err = res.get(pid, "no procesado")
            if err is None:
                record_timing("brainmask", pid, dt / max(len(batch), 1), "ok")
                mark_done("brainmask", pid); ok += 1
            else:
                record_timing("brainmask", pid, dt / max(len(batch), 1), "fail")
                print(f"  [brainmask] FAIL {pid}: {err}"); fail += 1
        print(f"  [brainmask] lote {bi:03d}: {len(batch)} pac en {dt:.1f}s "
              f"({dt/max(len(batch),1):.1f}s/pac)")
    print(f"[brainmask] lotes={len(batches)} pac_ok={ok} skip={skip} fail={fail} (batch={HDBET_BATCH})")
    return fail


# qc: consolida qc_preproc.csv (una fila/paciente, todas las fases)
def cmd_qc(args):
    if DRY_RUN:
        print(f"  (dry-run) [qc] consolidaría qc_{{n4,coreg,enhance,brainmask}}.csv en "
              f"{os.path.join(RESULTS,'qc_preproc.csv')}; NO se escribe nada")
        return 0
    parts = {}
    for name in ("qc_n4", "qc_coreg", "qc_enhance", "qc_brainmask"):
        p = os.path.join(QC_DIR, name + ".csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                parts.setdefault(r["ID"], {}).update(r)
    cols = ["ID", "n4_complete", "coreg_improved", "grid_consistent",
            "mi_before_0001", "mi_after_0001", "mi_before_0002", "mi_after_0002",
            "mi_before_0003", "mi_after_0003", "enhance_stat", "enhance_ok",
            "mask_vol_ml", "mask_vol_ok"]
    out = os.path.join(RESULTS, "qc_preproc.csv"); tmp = out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for _id in sorted(parts):
            w.writerow({c: parts[_id].get(c, "") for c in cols})
    os.replace(tmp, out)
    print(f"[qc] qc_preproc.csv ({len(parts)} pacientes) -> {out}")
    return 0


PRODUCTOS = ("rawdata", "n4", "coreg", "qc_enhance", "brainmask")

def patient_products(pid, enh_ids):
    """Los 5 productos (uno por FASE) de un paciente, comprobados EN DISCO."""
    def n_ch(root): return sum(os.path.exists(os.path.join(root, pid, f"{pid}_{c}.nii.gz"))
                               for _, c in CH)
    return {
        "rawdata":    n_ch(RAWDATA) == 4,
        "n4":         n_ch(DIR_N4) == 4,
        "coreg":      n_ch(DIR_COREG) == 4,
        "qc_enhance": pid in enh_ids,
        "brainmask":  brainmask_products_ok(pid) and n_ch(DIR_SEGIN) == 4,
    }


def check_channels_distinct(pid, root):
    """Assert ENDURECIDO en modo AUDITORÍA (no lanza): devuelve None si el"""
    import nibabel as nib
    shapes = []; claves = {}; tam = {}
    for _, c in CH:
        f = os.path.join(root, pid, f"{pid}_{c}.nii.gz")
        if not os.path.exists(f): continue
        im = nib.load(f)
        shapes.append((tuple(im.shape), tuple(np.round(im.header.get_zooms()[:3], 4))))
        tam[c] = os.path.getsize(f)
        claves[c] = ("size", tam[c])
    # nivel 2: desempatar los canales que pesan lo mismo
    empates = [c for c in tam if list(tam.values()).count(tam[c]) > 1]
    for c in empates:
        arr = np.asanyarray(nib.load(os.path.join(root, pid, f"{pid}_{c}.nii.gz")).dataobj)
        claves[c] = _channel_digest(arr)
    try:
        _assert_seg_input_channels(pid, claves, shapes)
        return None
    except AssertionError as e:
        return str(e)


def cmd_verify(args):
    ids = analysis_ids(); n = len(ids)
    enh_ids = {r["ID"] for r in _read_qc("qc_enhance")
               if r.get("enhance_stat") not in ("", None)}
    print(f"\n########## VERIFY — completitud del preproceso (cohorte {n}) ##########")
    tabla = {p: 0 for p in PRODUCTOS}
    incompletos = {}
    for pid in ids:
        pr = patient_products(pid, enh_ids)
        for p, v in pr.items(): tabla[p] += int(v)
        falta = [p for p, v in pr.items() if not v]
        if falta: incompletos[pid] = falta
    print("\n  Progreso por etapa (N/{}):".format(n))
    for p in PRODUCTOS:
        marca = "OK " if tabla[p] == n else "!! "
        print(f"    {marca}{p:12s} {tabla[p]:4d}/{n}")
    completos = n - len(incompletos)
    print(f"\n  PACIENTES CON LOS 5 PRODUCTOS: {completos}/{n}")
    if incompletos:
        print(f"  INCOMPLETOS ({len(incompletos)}):")
        for pid, falta in list(incompletos.items())[:40]:
            print(f"    - {pid}: falta {','.join(falta)}")
        if len(incompletos) > 40: print(f"    … y {len(incompletos)-40} más")

    # assert ENDURECIDO de canales sobre TODA la cohorte
    print(f"\n  ASSERT ENDURECIDO de canales (4 presentes ∧ misma rejilla ∧ contenido DISTINTO)")
    print(f"  sobre seg_input, para los {tabla['brainmask']} pacientes que lo tienen materializado:")
    infractores = []
    for pid in ids:
        if not os.path.isdir(os.path.join(DIR_SEGIN, pid)): continue
        msg = check_channels_distinct(pid, DIR_SEGIN)
        if msg: infractores.append((pid, msg))
    if infractores:
        print(f"    !! INCUMPLEN: {len(infractores)}")
        for pid, m in infractores: print(f"      - {m}")
    else:
        print(f"    OK  ninguno lo incumple (0 pacientes con canales ausentes o duplicados)")

    ok = (completos == n) and not infractores
    print(f"\n  VEREDICTO: {'COMPLETO' if ok else 'INCOMPLETO'} "
          f"-> {'se PUEDE' if ok else 'NO se puede'} escribir el sentinela de etapa")
    print(f"##############################################################\n")
    return 0 if ok else 1


# report — entregables a-e sobre la cohorte completa
def _hist_png(vals, out_png, title, xlabel, vlines=()):
    if DRY_RUN: dry(f"escribiría {out_png}"); return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=40, color="#3a6ea5", edgecolor="white")
    for x, cl, lab in vlines:
        ax.axvline(x, color=cl, ls="--", lw=1, label=lab)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("nº pacientes")
    if vlines: ax.legend(fontsize=8)
    fig.tight_layout(); os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=120); plt.close(fig)

def _read_qc(name):
    p = os.path.join(QC_DIR, name + ".csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

def cmd_report(args):
    aids = analysis_ids(); aset = set(aids); n = len(aids)
    print(f"\n########## INFORME FINAL PREPROCESO (cohorte 444) ##########")

    # a) ESTADÍSTICO DE REALCE
    enh = {r["ID"]: float(r["enhance_stat"]) for r in _read_qc("qc_enhance")
           if r.get("enhance_stat") not in ("", None)}
    print(f"\n[a] REALCE T1 vs T1ce  (n={len(enh)}/{n})")
    if enh:
        v = np.array(list(enh.values()))
        print(f"    media={v.mean():+.3f} mediana={np.median(v):+.3f} min={v.min():+.3f} max={v.max():+.3f}")
        neg = sorted([(i, s) for i, s in enh.items() if s <= 0.02], key=lambda x: x[1])
        print(f"    COLA NEGATIVA/≈0 (≤0.02 → posible T1/T1ce INTERCAMBIADO): {len(neg)}")
        for i, s in neg: print(f"      {i}: stat={s:+.4f}")
        _hist_png(v, os.path.join(QC_DIR, "dist_enhance.png"),
                  "Estadístico de realce T1ce−T1 (1% superior)", "stat",
                  vlines=[(0.02, "red", "umbral 0.02")])
        print(f"    histograma -> {os.path.join(QC_DIR,'dist_enhance.png')}")

    # b) VOLUMEN DE MÁSCARA
    mv = {r["ID"]: float(r["mask_vol_ml"]) for r in _read_qc("qc_brainmask")
          if r.get("mask_vol_ml") not in ("", None)}
    print(f"\n[b] VOLUMEN DE MÁSCARA HD-BET  (n={len(mv)}/{n})")
    if mv:
        v = np.array(list(mv.values()))
        print(f"    media={v.mean():.0f} mediana={np.median(v):.0f} min={v.min():.0f} max={v.max():.0f} mL")
        out = sorted([(i, x) for i, x in mv.items() if not (900 <= x <= 1900)], key=lambda z: z[1])
        print(f"    FUERA de 900-1900 mL (probable fallo): {len(out)}")
        for i, x in out: print(f"      {i}: {x:.0f} mL")
        _hist_png(v, os.path.join(QC_DIR, "dist_maskvol.png"),
                  "Volumen de máscara HD-BET", "mL",
                  vlines=[(900, "red", "900"), (1900, "red", "1900")])
        print(f"    histograma -> {os.path.join(QC_DIR,'dist_maskvol.png')}")

    # c) MEJORA DE INFORMACIÓN MUTUA (coreg)
    cor = _read_qc("qc_coreg")
    print(f"\n[c] MEJORA DE MI EN CO-REGISTRO  (n={len(cor)}/{n})  [ANTs: más negativa=mejor -> delta<0 mejora]")
    deltas_all = []; not_improved = []
    for r in cor:
        ds = []
        for c in ("0001", "0002", "0003"):
            a, b = r.get(f"mi_before_{c}", ""), r.get(f"mi_after_{c}", "")
            if a not in ("", None) and b not in ("", None):
                d = float(b) - float(a); ds.append(d); deltas_all.append(d)
        if ds and any(d > 0 for d in ds): not_improved.append((r["ID"], [round(x, 3) for x in ds]))
    if deltas_all:
        v = np.array(deltas_all)
        print(f"    delta MI (after−before) por canal: media={v.mean():+.3f} mediana={np.median(v):+.3f}  (negativo=mejora)")
        print(f"    pacientes con ALGÚN canal que NO mejora (delta>0): {len(not_improved)}")
        for i, ds in not_improved[:20]: print(f"      {i}: deltas={ds}")
        _hist_png(v, os.path.join(QC_DIR, "dist_mi_delta.png"),
                  "Δ MI co-registro (after−before, <0 = mejora)", "Δ MI",
                  vlines=[(0, "red", "0 (sin mejora)")])
        print(f"    histograma -> {os.path.join(QC_DIR,'dist_mi_delta.png')}")

    # d) ASSERT path_0000..3 sobre los 444
    rows = list(csv.DictReader(open(COHORT_CSV)))
    done = [r for r in rows if all(os.path.exists(r[f"path_{c}"]) for _, c in CH)]
    print(f"\n[d] ASSERT path_0000..3 sobre los 444: materializados={len(done)}/{len(rows)}")
    missing = [r["ID"] for r in rows if r not in done]
    if missing: print(f"    faltan {len(missing)}: {missing[:10]}{'…' if len(missing)>10 else ''}")
    else: print(f"    los 444 tienen los 4 canales en disco")

    # e) disco
    print(f"\n[e] DISCO (derivatives/):")
    try:
        du = subprocess.run(["du", "-sh", DERIV_ROOT_REPORT()], capture_output=True, text=True)
        print("    " + du.stdout.strip())
    except Exception as e: print(f"    (du falló: {e})")
    df = subprocess.run(["df", "-h", GTR_DATA], capture_output=True, text=True)
    print("    " + "\n    ".join(df.stdout.strip().splitlines()[-1:]))
    print(f"\n############################################################")
    return 0

def DERIV_ROOT_REPORT():
    return env("DERIV_ROOT", os.path.join(GTR_DATA, "hucalike", "derivatives"))


def main():
    global DRY_RUN, _ONLY_IDS
    ap = argparse.ArgumentParser(description="Preprocesado en espacio nativo (FASES 1-5)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "n4", "coreg", "qc-enhance", "brainmask", "qc", "report", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--limit", type=int, default=0)
        sp.add_argument("--force", action="store_true")
        sp.add_argument("--dry-run", action="store_true",
                        help="imprime qué haría y NO ejecuta ni escribe nada")
        sp.add_argument("--ids", default="",
                        help="lista de IDs separada por comas: restringe la etapa a "
                             "esos pacientes (reparaciones dirigidas)")
        if name in ("convert", "n4", "coreg", "qc-enhance"):
            sp.add_argument("--nproc", type=int, default=1)
        if name == "convert": sp.add_argument("--no-opportunistic", action="store_true")
        if name == "n4": sp.add_argument("--png-ids", default="")
    args = ap.parse_args()
    DRY_RUN = bool(getattr(args, "dry_run", False))
    if getattr(args, "ids", ""):
        _ONLY_IDS = [i.strip() for i in args.ids.split(",") if i.strip()]
        print(f"[preproc:{args.cmd}] --ids: restringido a {len(_ONLY_IDS)} pacientes")
    if DRY_RUN:
        print(f"[preproc:{args.cmd}] === DRY-RUN: no se ejecuta ni se escribe NADA ===")
    fn = {"convert": cmd_convert, "n4": cmd_n4, "coreg": cmd_coreg,
          "qc-enhance": cmd_qc_enhance, "brainmask": cmd_brainmask, "qc": cmd_qc,
          "report": cmd_report, "verify": cmd_verify}[args.cmd]
    return fn(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
