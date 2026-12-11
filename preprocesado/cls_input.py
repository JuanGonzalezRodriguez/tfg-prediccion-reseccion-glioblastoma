#!/usr/bin/env python3
import os, sys, csv, json, time, shutil, signal, argparse, hashlib, functools
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

def env(k, d=""): return os.environ.get(k, d)
GTR_DATA  = env("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
COH_ROOT  = env("COHORT_ROOT", GTR_DATA + "/hucalike")
DERIV     = env("DERIV_ROOT", COH_ROOT + "/derivatives")
DIR_N4    = env("DIR_N4", DERIV + "/n4")
DIR_COREG = env("DIR_COREG", DERIV + "/coreg")
DIR_BMASK = env("DIR_BRAINMASK", DERIV + "/brainmask")
DIR_SEG   = env("DIR_SEG", COH_ROOT + "/seg")
DIR_OUT   = env("DIR_CLS_INPUT", DERIV + "/cls_input")
IDS_FILE  = env("COHORT_IDS_FILE", COH_ROOT + "/cohort_ids.txt")
QC_DIR    = os.path.join(env("RESULTS_ING", COH_ROOT + "/results"), "qc")
COHORT_CSV = env("COHORT_CSV", COH_ROOT + "/tables/cohort_final.csv")
SPLITS    = env("SPLITS", GTR_DATA + "/cv_splits_5fold_444.json")
CLS_MANIFEST = env("CLS_MANIFEST", COH_ROOT + "/tables/cls_manifest.csv")
CROP      = tuple(int(x) for x in env("CLS_CROP", "160 192 160").split())
SCHEMA    = 1

CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
REF = env("REF_CHANNEL", "0000")
REF_NAME = {c: n for n, c in CH}[REF]
TUMOR_LABELS = {0, 1, 2, 4}
NCC_MIN = 0.95
CENTROID_TOL_MM = 3.0
DRY_RUN = False


def _world(img, m):
    """Coordenadas de mundo (RAS, mm) de los vóxeles True de m."""
    ijk = np.argwhere(m).astype(np.float64)
    return ijk @ img.affine[:3, :3].T + img.affine[:3, 3]

def crop_affine(center):
    """Affine RAS 1 mm cuyo vóxel central ((n-1)/2) cae en `center`."""
    a = np.eye(4); a[:3, 3] = np.asarray(center, float) - (np.array(CROP) - 1) / 2.0
    return a

def ants_ref(aff):
    """Imagen de referencia ANTs con la MISMA rejilla que `aff` (ANTs/ITK = LPS)."""
    import ants
    o = aff[:3, 3]
    return ants.from_numpy(np.zeros(CROP, np.float32),
                           origin=(-o[0], -o[1], o[2]), spacing=(1.0, 1.0, 1.0),
                           direction=np.diag([-1.0, -1.0, 1.0]))

def plan_crop(pid):
    """Centro del crop + métricas en MUNDO sobre los productos nativos (exactas,"""
    import nibabel as nib
    bimg = nib.load(f"{DIR_BMASK}/{pid}/brainmask.nii.gz")
    wb = _world(bimg, np.asarray(bimg.dataobj) > 0)
    if len(wb) == 0: raise ValueError("máscara de cerebro vacía")
    c = wb.mean(0)
    timg = nib.load(f"{DIR_SEG}/{pid}/mask.nii.gz")
    wt = _world(timg, np.asarray(timg.dataobj) > 0)
    half = np.array(CROP) / 2.0 - 1.0   # 1 mm de margen para la interpolación
    shift = np.zeros(3)
    if len(wt):
        lo, hi = wt.min(0) - c, wt.max(0) - c
        for k in range(3):
            if hi[k] - lo[k] > 2 * half[k]: continue   # no cabe: no se fuerza
            if hi[k] > half[k]: shift[k] = hi[k] - half[k]
            elif lo[k] < -half[k]: shift[k] = lo[k] + half[k]
    center = c + shift
    h = np.array(CROP) / 2.0
    fuera = lambda w: float((np.abs(w - center) > h).any(1).mean()) if len(w) else 0.0
    return dict(center=center, brain_centroid=c, shift=shift,
                brain_out_frac=fuera(wb), tumor_out_frac=fuera(wt),
                tumor_native_vox=int(len(wt)),
                tumor_centroid_native=(wt.mean(0) if len(wt) else None),
                native_axcodes="".join(nib.aff2axcodes(timg.affine)),
                native_tumor_vox_side=(_native_voxel_side(timg, wt, c) if len(wt) else 0))

def _native_voxel_side(img, wt, c):
    """Lado del tumor leído en ÍNDICES de vóxel nativos (como haría un consumidor"""
    inv = np.linalg.inv(img.affine)
    it = (inv[:3, :3] @ wt.mean(0) + inv[:3, 3])[0]
    ic = (inv[:3, :3] @ c + inv[:3, 3])[0]
    return int(np.sign(it - ic))


# construcción de un paciente
def entradas(pid):
    f = {c: f"{DIR_N4}/{pid}/{pid}_{c}.nii.gz" for _, c in CH}
    f.update({f"xfm_{n}": f"{DIR_COREG}/{pid}/xfm/{n}_to_{REF_NAME}.mat" for n, c in CH if c != REF})
    f["brainmask"] = f"{DIR_BMASK}/{pid}/brainmask.nii.gz"
    f["tumor"] = f"{DIR_SEG}/{pid}/mask.nii.gz"
    return f

def build(pid, png=False):
    import ants, nibabel as nib
    src = entradas(pid)
    falta = [k for k, p in src.items() if not os.path.exists(p)]
    if falta: raise FileNotFoundError(f"faltan entradas: {falta}")

    plan = plan_crop(pid)
    aff = crop_affine(plan["center"]); ref = ants_ref(aff)

    bm = ants.resample_image_to_target(ants.image_read(src["brainmask"]), ref,
                                       interp_type="linear").numpy() > 0.5
    tum = np.rint(ants.resample_image_to_target(ants.image_read(src["tumor"]), ref,
                                                interp_type="nearestNeighbor").numpy()).astype(np.uint8)
    chans = {}; sp_in = {}
    for name, c in CH:
        mov = ants.image_read(src[c]); sp_in[c] = [round(float(s), 3) for s in mov.spacing]
        if c == REF:
            w = ants.resample_image_to_target(mov, ref, interp_type="bSpline")
        else:
            w = ants.apply_transforms(fixed=ref, moving=mov, transformlist=[src[f"xfm_{name}"]],
                                      interpolator="bSpline")
        a = w.numpy().astype(np.float32)
        chans[c] = np.where(bm, np.maximum(a, 0.0), 0.0).astype(np.float32)

    tmp = os.path.join(DIR_OUT, f".tmp_{pid}")
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    def save(arr, name):
        im = nib.Nifti1Image(arr, aff); im.set_qform(aff, code=1); im.set_sform(aff, code=1)
        nib.save(im, os.path.join(tmp, name))
    for _, c in CH: save(chans[c], f"{pid}_{c}.nii.gz")
    save(bm.astype(np.uint8), "brainmask.nii.gz")
    save(tum, "tumor.nii.gz")

    qc = verify_dir(pid, tmp, plan)
    qc["ncc_vs_coreg"] = _ncc_vs_coreg(pid, ref, chans, bm)
    qc.update(dict(spacing_in=sp_in))
    malos = [c for c, v in qc["ncc_vs_coreg"].items() if not (v >= NCC_MIN)]
    if malos: qc["errores"].append(f"NCC vs coreg < {NCC_MIN} en {malos} (¿xfm invertido?)")
    qc["verified"] = not qc["errores"]
    meta = dict(schema=SCHEMA, id=pid, ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                crop=list(CROP), spacing_mm=1.0, axcodes="RAS",
                interp=dict(imagen="bSpline", brainmask="linear>0.5", tumor="nearestNeighbor"),
                center_ras=[round(float(x), 3) for x in plan["center"]],
                brain_centroid_ras=[round(float(x), 3) for x in plan["brain_centroid"]],
                shift_mm=[round(float(x), 3) for x in plan["shift"]],
                fuentes=src, **qc)
    json.dump(meta, open(os.path.join(tmp, "cls_input.json"), "w"), indent=1, default=_js)
    if not qc["verified"]:
        raise RuntimeError("verificación FALLIDA: " + " | ".join(qc["errores"])
                           + f"  (producto retenido en {tmp})")
    dst = os.path.join(DIR_OUT, pid)
    if os.path.exists(dst): shutil.rmtree(dst)
    os.replace(tmp, dst)
    if png: qc_png(pid)
    return meta

def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)

def _ncc_vs_coreg(pid, ref, chans, bm):
    """Chequeo GEOMÉTRICO: el mismo canal llegado por OTRO camino. coreg/<ID>_000c"""
    import ants
    out = {}
    nbm = ants.image_read(f"{DIR_BMASK}/{pid}/brainmask.nii.gz").numpy() > 0.5
    bm_back = ants.resample_image_to_target(ref.new_image_like(bm.astype(np.float32)),
                                            ants.image_read(f"{DIR_BMASK}/{pid}/brainmask.nii.gz"),
                                            interp_type="nearestNeighbor").numpy() > 0.5
    sel = nbm & bm_back   # cerebro nativo que además cae en el crop
    for _, c in CH:
        co = ants.image_read(f"{DIR_COREG}/{pid}/{pid}_{c}.nii.gz")
        back = ants.resample_image_to_target(ref.new_image_like(chans[c]), co,
                                             interp_type="linear").numpy()[sel]
        b = co.numpy()[sel]
        a = back - back.mean(); b = b - b.mean()
        out[c] = round(float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12)), 4)
    return out


# verificación del PRODUCTO (relee de disco)
def verify_dir(pid, d, plan=None):
    import nibabel as nib
    err = []
    files = [f"{pid}_{c}.nii.gz" for _, c in CH] + ["brainmask.nii.gz", "tumor.nii.gz"]
    falta = [f for f in files if not os.path.exists(os.path.join(d, f))]
    if falta: return dict(errores=[f"faltan {falta}"])
    imgs = {f: nib.load(os.path.join(d, f)) for f in files}
    a0 = imgs[files[0]].affine
    for f, im in imgs.items():
        if tuple(im.shape) != CROP: err.append(f"{f} shape {im.shape} != {CROP}")
        if not np.array_equal(im.affine, a0): err.append(f"{f} affine distinto")
        if "".join(nib.aff2axcodes(im.affine)) != "RAS": err.append(f"{f} no RAS")
        if not np.allclose(im.header.get_zooms()[:3], 1.0): err.append(f"{f} zooms != 1")
    bm = np.asarray(imgs["brainmask.nii.gz"].dataobj) > 0
    tum = np.asarray(imgs["tumor.nii.gz"].dataobj)
    if bm.sum() == 0: err.append("brainmask vacía")
    labs = set(np.unique(tum).tolist())
    if not labs <= TUMOR_LABELS: err.append(f"etiquetas tumor {labs}")
    q = dict(brain_vox=int(bm.sum()))
    dig = set()
    for _, c in CH:
        x = np.asarray(imgs[f"{pid}_{c}.nii.gz"].dataobj)
        if x.dtype != np.float32: err.append(f"{c} dtype {x.dtype}")
        if not np.isfinite(x).all(): err.append(f"{c} no finito")
        if np.count_nonzero(x[~bm]): err.append(f"{c} fondo != 0 ({np.count_nonzero(x[~bm])} vóx)")
        q[f"inbrain_zero_frac_{c}"] = round(float((x[bm] <= 0).mean()), 6)
        q[f"p99_{c}"] = round(float(np.percentile(x[bm], 99)), 2)
        dig.add(hashlib.sha1(x.tobytes()).hexdigest())
    if len(dig) != 4: err.append("canales duplicados")
    # tumor: cuánto queda, y lateralidad mundo/índice
    tv = tum > 0
    q["tumor_vox"] = int(tv.sum())
    if plan is not None:
        q["brain_out_frac"] = round(plan["brain_out_frac"], 6)
        q["tumor_out_frac"] = round(plan["tumor_out_frac"], 6)
        q["native_axcodes"] = plan["native_axcodes"]
        if plan["tumor_out_frac"] > 0: err.append(f"tumor cortado por el crop ({plan['tumor_out_frac']:.4%})")
        if plan["tumor_native_vox"] and not tv.any(): err.append("tumor desaparece al remuestrear")
        if plan["tumor_native_vox"] and tv.any():
            wt = _world(imgs["tumor.nii.gz"], tv).mean(0)
            tn = plan["tumor_centroid_native"]; bc = plan["brain_centroid"]
            q["tumor_centroid_shift_mm"] = round(float(np.linalg.norm(wt - tn)), 3)
            s_nat = int(np.sign(tn[0] - bc[0])); s_new = int(np.sign(wt[0] - bc[0]))
            i_new = np.argwhere(tv).mean(0)[0]
            i_c = (np.linalg.inv(a0) @ np.r_[bc, 1])[0]
            s_idx = int(np.sign(i_new - i_c))
            q.update(lat_world_native=s_nat, lat_world_new=s_new, lat_index_new=s_idx,
                     lat_index_native=plan["native_tumor_vox_side"])
            if q["tumor_centroid_shift_mm"] > CENTROID_TOL_MM:
                err.append(f"centroide tumor se mueve {q['tumor_centroid_shift_mm']} mm")
            if not (s_nat == s_new == s_idx): err.append(f"LATERALIDAD espejada nat={s_nat} new={s_new} idx={s_idx}")
    q["errores"] = err
    return q


def producto_ok(pid):
    """Lo mismo que exige verify_item (cls_input.sh): ficheros + json verified+schema."""
    d = os.path.join(DIR_OUT, pid)
    try:
        m = json.load(open(os.path.join(d, "cls_input.json")))
    except Exception:
        return False
    files = [f"{pid}_{c}.nii.gz" for _, c in CH] + ["brainmask.nii.gz", "tumor.nii.gz"]
    ok_f = lambda f: os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 0
    return m.get("schema") == SCHEMA and m.get("verified") is True and all(ok_f(f) for f in files)


# PNG de QC: corte axial por el centroide del tumor, 4 canales + máscara
def qc_png(pid, out_dir=None):
    import nibabel as nib
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = os.path.join(DIR_OUT, pid); out_dir = out_dir or os.path.join(QC_DIR, "cls_input")
    os.makedirs(out_dir, exist_ok=True)
    x = {c: np.asarray(nib.load(f"{d}/{pid}_{c}.nii.gz").dataobj) for _, c in CH}
    tum = np.asarray(nib.load(f"{d}/tumor.nii.gz").dataobj)
    bm = np.asarray(nib.load(f"{d}/brainmask.nii.gz").dataobj) > 0
    ctr = np.argwhere(tum > 0).mean(0).astype(int) if (tum > 0).any() else np.array(CROP) // 2
    m = json.load(open(f"{d}/cls_input.json"))
    fig, ax = plt.subplots(2, 5, figsize=(17, 7.6))
    show = lambda a, A: A.imshow(a.T, cmap="gray", origin="lower",
                                 vmin=0, vmax=np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1)
    for k, (n, c) in enumerate(CH):
        show(x[c][:, :, ctr[2]], ax[0, k]); ax[0, k].set_title(f"{n} axial z={ctr[2]}")
    show(x["0001"][:, :, ctr[2]], ax[0, 4])
    t = np.ma.masked_equal(tum[:, :, ctr[2]], 0)
    ax[0, 4].imshow(t.T, origin="lower", cmap="autumn", alpha=0.55, vmin=0, vmax=4)
    ax[0, 4].set_title("T1ce + tumor")
    show(x["0001"][:, ctr[1], :], ax[1, 0]); ax[1, 0].set_title(f"T1ce coronal y={ctr[1]}")
    show(x["0001"][ctr[0], :, :], ax[1, 1]); ax[1, 1].set_title(f"T1ce sagital x={ctr[0]} (A→)")
    show(x["0003"][ctr[0], :, :], ax[1, 2]); ax[1, 2].set_title("FLAIR sagital (3 mm nativo)")
    ax[1, 3].imshow(bm.max(2).T, origin="lower", cmap="Blues"); ax[1, 3].set_title("cerebro, MIP axial")
    ax[1, 4].imshow(bm.max(0).T, origin="lower", cmap="Blues"); ax[1, 4].set_title("cerebro, MIP sagital (A→)")
    for A in ax.flat:
        A.set_xticks([]); A.set_yticks([])
    for A in ax[0]:
        A.text(2, 2, "R →", color="yellow", fontsize=9)
    fig.suptitle(f"{pid}  nativo {m.get('native_axcodes')} → RAS 1mm {CROP}  | "
                 f"cerebro fuera {m.get('brain_out_frac',0):.3%}  tumor fuera {m.get('tumor_out_frac',0):.3%}  "
                 f"lat mundo nat/new/idx {m.get('lat_world_native')}/{m.get('lat_world_new')}/{m.get('lat_index_new')}  "
                 f"shift {m.get('shift_mm')}", fontsize=10)
    fig.tight_layout()
    p = os.path.join(out_dir, f"{pid}.png"); fig.savefig(p, dpi=90); plt.close(fig)
    return p


# motor por paciente: idempotencia por PRODUCTO, timeout por paciente
class _Timeout(Exception): pass
def _alarm(*_): raise _Timeout()

def _one(pid, timeout, png):
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    t = time.time()
    try:
        m = build(pid, png=png)
        return pid, "ok", time.time() - t, m
    except _Timeout:
        return pid, f"timeout>{timeout}s", time.time() - t, None
    except Exception as e:
        return pid, f"fail: {e}", time.time() - t, None
    finally:
        signal.alarm(0)

def upsert_qc(rows, name="qc_cls_input"):
    """Upsert POR ID: una corrida --limit añade/actualiza sus filas, no reescribe"""
    os.makedirs(QC_DIR, exist_ok=True)
    p = os.path.join(QC_DIR, name + ".csv")
    old = {r["ID"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
    cols = ["ID"]
    for r in list(old.values()) + rows:
        for k in r:
            if k not in cols: cols.append(k)
    for r in rows: old[r["ID"]] = r
    tmp = p + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for i in sorted(old): w.writerow({c: old[i].get(c, "") for c in cols})
    os.replace(tmp, p)
    return p

def _qc_row(m):
    keys = ["brain_out_frac", "tumor_out_frac", "tumor_vox", "tumor_centroid_shift_mm",
            "lat_world_native", "lat_world_new", "lat_index_new", "lat_index_native",
            "native_axcodes", "brain_vox"]
    r = {"ID": m["id"], **{k: m.get(k, "") for k in keys}}
    r["shift_mm"] = " ".join(str(x) for x in m["shift_mm"])
    for c, v in m.get("ncc_vs_coreg", {}).items(): r[f"ncc_{c}"] = v
    for _, c in CH: r[f"inbrain_zero_frac_{c}"] = m.get(f"inbrain_zero_frac_{c}", "")
    return r

# manifest común de clasificación
MANIFEST_COLS = ["ID", "GTR_over90percent", "gtr_binary", "fold",
                 "t1_path", "t1ce_path", "t2_path", "flair_path", "mask_path",
                 "brainmask_path", "cls_ready", "Age_at_scan_years", "Gender"]

def write_manifest():
    """cls_manifest.csv: UNA fila por paciente de cohort_final (444), siempre."""
    rows = list(csv.DictReader(open(COHORT_CSV)))
    folds = json.load(open(SPLITS))["folds"]
    test_fold = {}
    for k, v in folds.items():
        for i in v["test"]:
            if i in test_fold: raise ValueError(f"{i} en el test de 2 folds")
            test_fold[i] = int(k.split("_")[1])
    ids = [r["ID"] for r in rows]
    if set(ids) != set(test_fold):
        raise ValueError(f"cohort_final ({len(ids)}) y splits ({len(test_fold)}) no casan")
    out = []
    for r in rows:
        pid = r["ID"]; d = os.path.join(DIR_OUT, pid)
        out.append({"ID": pid, "GTR_over90percent": r["GTR_over90percent"],
                    "gtr_binary": r["gtr_binary"], "fold": test_fold[pid],
                    "t1_path": f"{d}/{pid}_0000.nii.gz", "t1ce_path": f"{d}/{pid}_0001.nii.gz",
                    "t2_path": f"{d}/{pid}_0002.nii.gz", "flair_path": f"{d}/{pid}_0003.nii.gz",
                    "mask_path": f"{d}/tumor.nii.gz", "brainmask_path": f"{d}/brainmask.nii.gz",
                    "cls_ready": int(producto_ok(pid)),
                    "Age_at_scan_years": r.get("Age_at_scan_years", ""), "Gender": r.get("Gender", "")})
    os.makedirs(os.path.dirname(CLS_MANIFEST), exist_ok=True)
    tmp = CLS_MANIFEST + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS); w.writeheader(); w.writerows(out)
    os.replace(tmp, CLS_MANIFEST)
    n = sum(r["cls_ready"] for r in out)
    print(f"[cls_input] manifest -> {CLS_MANIFEST}  filas={len(out)} cls_ready={n}")
    return n

def cohort_ids():
    return [l.strip() for l in open(IDS_FILE) if l.strip() and not l.startswith("#")]

def main():
    global DRY_RUN
    ap = argparse.ArgumentParser(description="espacio de clasificación nativo canónico")
    ap.add_argument("--ids", default="", help="fichero (un ID/línea) o lista a,b,c")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nproc", type=int, default=int(env("CLS_NPROC", "8")))
    ap.add_argument("--timeout", type=int, default=int(env("TIMEOUT_CLS_INPUT", "600")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--png", action="store_true", help="PNG de QC por paciente procesado")
    ap.add_argument("--check", default="", help="solo verifica el producto en disco de ese ID")
    ap.add_argument("--manifest-only", action="store_true", help="solo reescribe cls_manifest.csv")
    a = ap.parse_args(); DRY_RUN = a.dry_run

    if a.manifest_only:
        write_manifest(); return 0
    if a.check:
        ok = producto_ok(a.check); print(f"{a.check}: {'OK' if ok else 'SIN PRODUCTO VERIFICADO'}")
        return 0 if ok else 1
    if a.ids:
        ids = ([l.strip() for l in open(a.ids) if l.strip()] if os.path.isfile(a.ids)
               else [i.strip() for i in a.ids.split(",") if i.strip()])
    else:
        ids = cohort_ids()
    if a.limit > 0: ids = ids[:a.limit]
    todo = [i for i in ids if a.force or not producto_ok(i)]
    print(f"[cls_input] crop={CROP} RAS 1mm  ids={len(ids)} pendientes={len(todo)} "
          f"skip={len(ids)-len(todo)} nproc={a.nproc} timeout={a.timeout}s/paciente -> {DIR_OUT}")
    if DRY_RUN:
        for i in todo[:20]: print(f"   (dry-run) build({i})")
        return 0
    os.makedirs(DIR_OUT, exist_ok=True)
    fn = functools.partial(_one, timeout=a.timeout, png=a.png)
    ok = fail = 0; rows = []
    if a.nproc > 1 and len(todo) > 1:
        from multiprocessing import Pool
        with Pool(min(a.nproc, len(todo))) as pool:
            it = pool.imap_unordered(fn, todo)
            for pid, st, dt, m in it:
                ok, fail = _report(pid, st, dt, m, rows, ok, fail)
    else:
        for pid in todo:
            ok, fail = _report(*fn(pid), rows, ok, fail)
    if rows: print(f"[cls_input] QC -> {upsert_qc(rows)}")
    write_manifest()
    print(f"[cls_input] ok={ok} fail={fail} skip={len(ids)-len(todo)}")
    return 1 if fail else 0

def _report(pid, st, dt, m, rows, ok, fail):
    if st == "ok":
        rows.append(_qc_row(m)); ok += 1
        print(f"  DONE {pid} ({dt:.1f}s) cerebro_fuera={m['brain_out_frac']:.4%} "
              f"tumor_fuera={m['tumor_out_frac']:.4%} lat={m.get('lat_world_native')}/"
              f"{m.get('lat_world_new')}/{m.get('lat_index_new')} ncc={m['ncc_vs_coreg']}")
    else:
        fail += 1; print(f"  FAIL {pid} ({dt:.1f}s): {st}")
    return ok, fail


if __name__ == "__main__":
    sys.exit(main())
