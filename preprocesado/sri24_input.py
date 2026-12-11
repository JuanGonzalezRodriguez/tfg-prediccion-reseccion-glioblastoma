#!/usr/bin/env python3
import os, sys, csv, json, time, shutil, signal, argparse, functools, hashlib
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cls_input as A

env = A.env
GTR_DATA = A.GTR_DATA
DIR_OUT  = env("DIR_SRI24_INPUT", A.DERIV + "/sri24_input")
TEMPLATE = env("SRI24_TEMPLATE_LPS", GTR_DATA + "/atlas/sri24/sri24_spgr_brain_lps.nii.gz")
VENTR_ATLAS = env("SRI24_VENTRICLES", GTR_DATA + "/atlas/structures/ventricles.nii.gz")
FS_DIR   = env("SRI24_FS_DIR", GTR_DATA + "/fastsurfer_native/output")
SRI24_MANIFEST = env("SRI24_MANIFEST", A.COH_ROOT + "/tables/sri24_manifest.csv")
REG_SEQ  = env("SRI24_REG_SEQ", "T1")   # T1 | T1ce
REG_MASK_TUMOR = env("SRI24_REG_MASK_TUMOR", "1") == "1"
QC_DIR   = A.QC_DIR
SHAPE    = (240, 240, 155)
SCHEMA   = 2
CH, TUMOR_LABELS = A.CH, A.TUMOR_LABELS
DICE_OK, DICE_FAIL = 0.90, 0.85
DET_RANGO = (0.6, 1.6)
VENTR_LABELS = (4, 5, 43, 44)
SEED = 42
LAT_TOL_MM = 2.0
CLS_CROP  = A.CROP
CROP_START = tuple(int(x) for x in env("SRI24_CROP_START", "40 14 -7").split())


# plantilla y rejillas
@functools.lru_cache(None)
def template():
    import ants, nibabel as nib
    t = ants.image_read(TEMPLATE)
    n = nib.load(TEMPLATE)
    if tuple(n.shape) != SHAPE or "".join(nib.aff2axcodes(n.affine)) != "LPS":
        raise ValueError(f"plantilla {TEMPLATE}: {n.shape} {nib.aff2axcodes(n.affine)} != {SHAPE} LPS")
    return t, n.affine.copy(), np.asarray(n.dataobj) > 0

def to_cls(a_lps):
    """Rejilla SRI24 (LPS) -> caja de clasificación RAS CLS_CROP, por índices (exacto)."""
    a = np.asarray(a_lps)[::-1, ::-1, :]
    pad = [(max(0, -s), max(0, s + n - d)) for s, n, d in zip(CROP_START, CLS_CROP, a.shape)]
    a = np.pad(a, pad)
    o = [s + p[0] for s, p in zip(CROP_START, pad)]
    return np.ascontiguousarray(a[o[0]:o[0] + CLS_CROP[0], o[1]:o[1] + CLS_CROP[1], o[2]:o[2] + CLS_CROP[2]])

def cls_affine():
    """Affine RAS de la caja: vóxel (0,0,0) = índice RAS CROP_START de la rejilla SRI24."""
    t_aff = template()[1]
    flip = np.eye(4); flip[0, 0] = flip[1, 1] = -1; flip[0, 3] = SHAPE[0] - 1; flip[1, 3] = SHAPE[1] - 1
    sh = np.eye(4); sh[:3, 3] = CROP_START
    return t_aff @ flip @ sh

def crop_out_frac(m_lps):
    """Fracción de la máscara (rejilla SRI24) que queda FUERA de la caja de clasificación."""
    tot = int(np.count_nonzero(m_lps))
    return round(1 - int(np.count_nonzero(to_cls(m_lps))) / tot, 6) if tot else 0.0

def moving_grid(pid):
    """Rejilla 1 mm RAS en el espacio físico de la T1 que cubre el cerebro + 10 mm."""
    import ants, nibabel as nib
    b = nib.load(f"{A.DIR_BMASK}/{pid}/brainmask.nii.gz")
    w = A._world(b, np.asarray(b.dataobj) > 0)
    lo, hi = np.floor(w.min(0)) - 10, np.ceil(w.max(0)) + 10
    n = (hi - lo + 1).astype(int)
    return ants.from_numpy(np.zeros(tuple(n), np.float32), origin=(-lo[0], -lo[1], lo[2]),
                           spacing=(1.0, 1.0, 1.0), direction=np.diag([-1.0, -1.0, 1.0]))

def moving_image(pid, seq, src, grid):
    import ants
    name = {n: c for n, c in CH}[seq]
    mov = ants.image_read(src[name])
    if name == A.REF:
        x = ants.resample_image_to_target(mov, grid, interp_type="linear")
    else:
        x = ants.apply_transforms(fixed=grid, moving=mov, transformlist=[src[f"xfm_{seq}"]],
                                  interpolator="linear")
    bm = ants.resample_image_to_target(ants.image_read(src["brainmask"]), grid,
                                       interp_type="linear").numpy() > 0.5
    tum = ants.resample_image_to_target(ants.image_read(src["tumor"]), grid,
                                        interp_type="nearestNeighbor").numpy() > 0
    a = np.where(bm, np.maximum(x.numpy(), 0), 0).astype(np.float32)
    return grid.new_image_like(a), bm, tum

def register(pid, src, seq, mask_tumor, outprefix):
    """Afín T1-físico -> SRI24. Devuelve (ruta .mat, imagen móvil registrada, info)."""
    import ants
    tmpl = template()[0]
    grid = moving_grid(pid)
    mov, bm, tum = moving_image(pid, seq, src, grid)
    kw = {}
    if mask_tumor:
        kw["moving_mask"] = grid.new_image_like((~tum).astype(np.float32))
    ants.config._random_seed = SEED
    t = time.time()
    r = ants.registration(fixed=tmpl, moving=mov, type_of_transform="Affine",
                          aff_metric="mattes", aff_sampling=32,
                          outprefix=outprefix, **kw)
    mat = r["fwdtransforms"][0]
    mi = float(ants.image_mutual_information(tmpl, r["warpedmovout"]))
    return mat, r["warpedmovout"], dict(reg_s=round(time.time() - t, 1), mi=round(mi, 4))

def affine_info(mat):
    """El .mat de ANTs mapea puntos de la PLANTILLA a puntos del paciente (LPS)."""
    import ants
    tx = ants.read_transform(mat)
    p = np.asarray(tx.parameters, float)
    M = p[:9].reshape(3, 3)
    sv = np.linalg.svd(M, compute_uv=False)
    return dict(det=round(float(np.linalg.det(M)), 4),
                escalas=[round(float(s), 4) for s in sv],
                traslacion_mm=[round(float(x), 2) for x in p[9:12]])


# aplicar (UNA interpolación por canal) y métricas
def warp_all(pid, src, mat):
    import ants
    tmpl = template()[0]
    bm = ants.apply_transforms(fixed=tmpl, moving=ants.image_read(src["brainmask"]),
                               transformlist=[mat], interpolator="linear").numpy() > 0.5
    tum = np.rint(ants.apply_transforms(fixed=tmpl, moving=ants.image_read(src["tumor"]),
                                        transformlist=[mat], interpolator="nearestNeighbor")
                  .numpy()).astype(np.uint8)
    chans = {}
    for name, c in CH:
        tl = [mat] if c == A.REF else [mat, src[f"xfm_{name}"]]   # ANTs: el último se aplica primero
        w = ants.apply_transforms(fixed=tmpl, moving=ants.image_read(src[c]), transformlist=tl,
                                  interpolator="bSpline").numpy().astype(np.float32)
        chans[c] = np.where(bm, np.maximum(w, 0.0), 0.0).astype(np.float32)
    return chans, bm, tum

def fov_frac(src_path, mat, pad=48, interp="nearestNeighbor"):
    """Fracción de la máscara que cae DENTRO de la rejilla de la plantilla: se lleva"""
    import ants
    tmpl = template()[0]
    o = np.array(tmpl.origin); d = np.array(tmpl.direction).reshape(3, 3)
    big = ants.from_numpy(np.zeros(tuple(np.array(SHAPE) + 2 * pad), np.float32),
                          origin=tuple(o - d @ np.full(3, pad)), spacing=tmpl.spacing,
                          direction=d)
    m = ants.apply_transforms(fixed=big, moving=ants.image_read(src_path), transformlist=[mat],
                              interpolator=interp).numpy() > 0.5
    tot = m.sum()
    if tot == 0: return None
    inner = m[pad:pad + SHAPE[0], pad:pad + SHAPE[1], pad:pad + SHAPE[2]].sum()
    return round(float(inner / tot), 6)

def dice(a, b):
    s = a.sum() + b.sum()
    return round(float(2 * (a & b).sum() / s), 4) if s else None

def ventr_dice(pid, mat):
    """Ventrículos de FastSurfer (rejilla T1 nativa, --keepgeom) llevados con el afín vs"""
    import ants, nibabel as nib
    f = f"{FS_DIR}/{pid}/mri/aparc.DKTatlas+aseg.deep.mgz"
    if not (os.path.exists(f) and os.path.exists(VENTR_ATLAS)): return None
    img = nib.load(f); v = np.isin(np.asarray(img.dataobj), VENTR_LABELS).astype(np.float32)
    if v.sum() < 1000: return None   # FastSurfer fallido
    tmp = os.path.join(DIR_OUT, f".v_{pid}_{os.getpid()}.nii.gz")
    nib.save(nib.Nifti1Image(v, img.affine), tmp)
    try:
        w = ants.apply_transforms(fixed=template()[0], moving=ants.image_read(tmp),
                                  transformlist=[mat], interpolator="linear").numpy() > 0.5
    finally:
        os.remove(tmp)
    return dice(w, np.asarray(nib.load(VENTR_ATLAS).dataobj) > 0)

def lateralidad(pid, tum_new, bm_new, t_aff, mat):
    """Coherencia geométrica del tumor en SRI24. v = centroide tumor − centroide"""
    import nibabel as nib
    timg = nib.load(f"{A.DIR_SEG}/{pid}/mask.nii.gz")
    bimg = nib.load(f"{A.DIR_BMASK}/{pid}/brainmask.nii.gz")
    wt = A._world(timg, np.asarray(timg.dataobj) > 0)
    wb = A._world(bimg, np.asarray(bimg.dataobj) > 0)
    v_nat = wt.mean(0) - wb.mean(0)
    im = lambda a: nib.Nifti1Image(a.astype(np.uint8), t_aff)
    wn = A._world(im(tum_new), tum_new > 0).mean(0)
    v_new = wn - A._world(im(bm_new), bm_new).mean(0)
    import ants
    p = np.asarray(ants.read_transform(mat).parameters, float)
    F = np.diag([-1.0, -1.0, 1.0])   # RAS <-> LPS (ANTs)
    v_pred = F @ np.linalg.inv(p[:9].reshape(3, 3)) @ F @ v_nat   # el .mat va plantilla->paciente
    tb = template()[2]
    ctr_t = A._world(im(tb), tb).mean(0)
    i_t = np.argwhere(tum_new > 0).mean(0)[0]; i_c = np.argwhere(bm_new).mean(0)[0]
    s_nat, s_new, s_idx = int(np.sign(v_nat[0])), int(np.sign(v_new[0])), int(-np.sign(i_t - i_c))
    return dict(lat_world_native=s_nat, lat_world_sri24=s_new, lat_index_sri24=s_idx,
                lat_delta_native_mm=round(float(v_nat[0]), 2), lat_delta_sri24_mm=round(float(v_new[0]), 2),
                lat_pred_err_mm=round(float(np.linalg.norm(v_new - v_pred)), 3),
                lat_cambia=int(s_nat != s_new), lat_vs_plantilla=int(np.sign(wn[0] - ctr_t[0])),
                tumor_native_vox=len(wt),
                tumor_native_mm3=round(float(len(wt) * abs(np.linalg.det(timg.affine[:3, :3]))), 1))


# construcción de un paciente
def build(pid, png=False):
    import nibabel as nib
    src = A.entradas(pid)
    falta = [k for k, p in src.items() if not os.path.exists(p)]
    if falta: raise FileNotFoundError(f"faltan entradas: {falta}")
    _, t_aff, t_brain = template()
    tmp = os.path.join(DIR_OUT, f".tmp_{pid}")
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(f"{tmp}/xfm")

    mat0, _, rinfo = register(pid, src, REG_SEQ, REG_MASK_TUMOR, f"{tmp}/xfm/reg_")
    mat = f"{tmp}/xfm/T1_to_SRI24.mat"; os.replace(mat0, mat)
    for f in os.listdir(f"{tmp}/xfm"):
        if f.startswith("reg_"): os.remove(f"{tmp}/xfm/{f}")
    chans, bm, tum = warp_all(pid, src, mat)

    def save(arr, name):
        im = nib.Nifti1Image(arr, t_aff); im.set_qform(t_aff, code=1); im.set_sform(t_aff, code=1)
        nib.save(im, os.path.join(tmp, name))
    for _, c in CH: save(chans[c], f"{pid}_{c}.nii.gz")
    save(bm.astype(np.uint8), "brainmask.nii.gz")
    save(tum, "tumor.nii.gz")
    os.makedirs(f"{tmp}/cls")
    c_aff = cls_affine()
    def save_cls(arr, name):
        im = nib.Nifti1Image(to_cls(arr), c_aff); im.set_qform(c_aff, code=1); im.set_sform(c_aff, code=1)
        nib.save(im, os.path.join(tmp, "cls", name))
    for _, c in CH: save_cls(chans[c], f"{pid}_{c}.nii.gz")
    save_cls(bm.astype(np.uint8), "brainmask.nii.gz")
    save_cls(tum, "tumor.nii.gz")

    qc = verify_dir(pid, tmp)
    qc["errores"] += verify_cls(pid, tmp)
    qc["crop_brain_out_frac"] = crop_out_frac(bm)
    qc["crop_tumor_out_frac"] = crop_out_frac(tum > 0)
    qc.update(rinfo); qc.update(affine_info(mat))
    qc["dice_brain"] = dice(bm, t_brain)
    qc["brain_fov_frac"] = fov_frac(src["brainmask"], mat, interp="linear")
    qc["tumor_fov_frac"] = fov_frac(src["tumor"], mat)
    qc["dice_ventr"] = ventr_dice(pid, mat)
    qc.update(lateralidad(pid, tum, bm, t_aff, mat))
    # volumen: el afín escala por 1/det (det = vol paciente / vol plantilla)
    qc["tumor_sri24_mm3"] = int((tum > 0).sum())
    qc["tumor_vol_ratio_vs_det"] = round(qc["tumor_sri24_mm3"] * qc["det"] / qc["tumor_native_mm3"], 4)
    clasifica(qc)
    meta = dict(schema=SCHEMA, id=pid, ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                shape=list(SHAPE), spacing_mm=1.0, axcodes="LPS", plantilla=TEMPLATE,
                registro=dict(tipo="Affine", metrica="Mattes MI", secuencia=REG_SEQ,
                              tumor_enmascarado_en_coste=REG_MASK_TUMOR, seed=SEED),
                interp=dict(imagen="bSpline", brainmask="linear>0.5", tumor="nearestNeighbor"),
                fuentes=src, **qc)
    json.dump(meta, open(os.path.join(tmp, "sri24_input.json"), "w"), indent=1, default=A._js)
    if qc["estado"] == "FALLA":
        raise RuntimeError("FALLA: " + " | ".join(qc["errores"]) + f"  (retenido en {tmp})")
    dst = os.path.join(DIR_OUT, pid)
    if os.path.exists(dst): shutil.rmtree(dst)
    os.replace(tmp, dst)
    if png: qc_png(pid)
    return meta

def clasifica(qc):
    e = qc["errores"]
    if qc["det"] <= 0: e.append(f"afín con REFLEXIÓN (det={qc['det']})")
    elif not DET_RANGO[0] <= qc["det"] <= DET_RANGO[1]: e.append(f"det={qc['det']} fuera de {DET_RANGO}")
    if qc["lat_pred_err_mm"] > LAT_TOL_MM:
        e.append(f"tumor−cerebro medido ≠ predicho por el afín ({qc['lat_pred_err_mm']} mm)")
    if abs(qc["lat_delta_sri24_mm"]) >= 1.0 and qc["lat_world_sri24"] != qc["lat_index_sri24"]:
        e.append(f"LATERALIDAD mundo≠índice en SRI24 (mundo={qc['lat_world_sri24']} idx={qc['lat_index_sri24']})")
    if qc.get("crop_tumor_out_frac", 0) > 0:
        e.append(f"tumor cortado por la caja de clasificación ({qc['crop_tumor_out_frac']:.4%})")
    if qc["tumor_fov_frac"] is None or qc["tumor_fov_frac"] < 1.0:
        e.append(f"tumor fuera del FOV (dentro={qc['tumor_fov_frac']})")
    if not 0.9 <= qc["tumor_vol_ratio_vs_det"] <= 1.1:
        e.append(f"volumen tumor incoherente con det ({qc['tumor_vol_ratio_vs_det']})")
    d = qc["dice_brain"] or 0
    if d < DICE_FAIL: e.append(f"Dice cerebro {d} < {DICE_FAIL}")
    if e: qc["estado"] = "FALLA"
    elif d < DICE_OK: qc["estado"] = "REVISAR"
    else: qc["estado"] = "PASA"
    qc["verified"] = qc["estado"] == "PASA"

def verify_dir(pid, d):
    """Relee el producto de disco: geometría idéntica a la plantilla, fondo 0, etiquetas."""
    import nibabel as nib
    err = []
    _, t_aff, _ = template()
    files = [f"{pid}_{c}.nii.gz" for _, c in CH] + ["brainmask.nii.gz", "tumor.nii.gz"]
    falta = [f for f in files if not os.path.exists(os.path.join(d, f))]
    if falta: return dict(errores=[f"faltan {falta}"])
    imgs = {f: nib.load(os.path.join(d, f)) for f in files}
    for f, im in imgs.items():
        if tuple(im.shape) != SHAPE: err.append(f"{f} shape {im.shape}")
        if not np.allclose(im.affine, t_aff): err.append(f"{f} affine != plantilla")
    bm = np.asarray(imgs["brainmask.nii.gz"].dataobj) > 0
    tum = np.asarray(imgs["tumor.nii.gz"].dataobj)
    if not bm.any(): err.append("brainmask vacía")
    labs = set(np.unique(tum).tolist())
    if not labs <= TUMOR_LABELS: err.append(f"etiquetas tumor {labs}")
    if not (tum > 0).any(): err.append("tumor vacío")
    if ((tum > 0) & ~bm).sum() > 0.01 * (tum > 0).sum(): err.append("tumor >1 % fuera del cerebro")
    q = dict(brain_vox=int(bm.sum()))
    dig = set()
    for _, c in CH:
        x = np.asarray(imgs[f"{pid}_{c}.nii.gz"].dataobj)
        if x.dtype != np.float32: err.append(f"{c} dtype {x.dtype}")
        if not np.isfinite(x).all(): err.append(f"{c} no finito")
        if np.count_nonzero(x[~bm]): err.append(f"{c} fondo != 0")
        dig.add(hashlib.sha1(x.tobytes()).hexdigest())
    if len(dig) != 4: err.append("canales duplicados")
    q["errores"] = err
    return q

def verify_cls(pid, d):
    """La caja cls/ RELEÍDA de disco == to_cls(producto SRI24 releído), exacto, en RAS"""
    import nibabel as nib
    err = []
    c_aff = cls_affine()
    for f in [f"{pid}_{c}.nii.gz" for _, c in CH] + ["brainmask.nii.gz", "tumor.nii.gz"]:
        p = os.path.join(d, "cls", f)
        if not os.path.exists(p): err.append(f"cls/{f} falta"); continue
        im = nib.load(p); full = np.asarray(nib.load(os.path.join(d, f)).dataobj)
        if tuple(im.shape) != CLS_CROP: err.append(f"cls/{f} shape {im.shape}")
        if "".join(nib.aff2axcodes(im.affine)) != "RAS": err.append(f"cls/{f} no RAS")
        if not np.allclose(im.affine, c_aff): err.append(f"cls/{f} affine")
        if not np.array_equal(np.asarray(im.dataobj), to_cls(full)): err.append(f"cls/{f} != recorte del producto")
    t_full = nib.load(os.path.join(d, "tumor.nii.gz")); t_cls = nib.load(os.path.join(d, "cls", "tumor.nii.gz"))
    a, b = np.asarray(t_full.dataobj) > 0, np.asarray(t_cls.dataobj) > 0
    if a.any() and b.any():
        dmm = np.linalg.norm(A._world(t_full, a).mean(0) - A._world(t_cls, b).mean(0))
        if dmm > 0.5 and np.count_nonzero(a) == np.count_nonzero(b): err.append(f"cls/ desplazado {dmm:.2f} mm en mundo")
    return err

CLS_FILES = lambda pid: [f"cls/{pid}_{c}.nii.gz" for _, c in CH] + ["cls/brainmask.nii.gz", "cls/tumor.nii.gz"]

def producto_ok(pid):
    d = os.path.join(DIR_OUT, pid)
    try: m = json.load(open(os.path.join(d, "sri24_input.json")))
    except Exception: return False
    files = ([f"{pid}_{c}.nii.gz" for _, c in CH] + ["brainmask.nii.gz", "tumor.nii.gz",
             "xfm/T1_to_SRI24.mat"] + CLS_FILES(pid))
    ok_f = lambda f: os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 0
    return m.get("schema") == SCHEMA and m.get("verified") is True and all(ok_f(f) for f in files)


def write_manifest():
    """sri24_manifest.csv: una fila por paciente de cohort_final (444), siempre, con"""
    rows = list(csv.DictReader(open(A.COHORT_CSV)))
    folds = json.load(open(A.SPLITS))["folds"]
    test_fold = {i: int(k.split("_")[1]) for k, v in folds.items() for i in v["test"]}
    if set(r["ID"] for r in rows) != set(test_fold):
        raise ValueError("cohort_final y splits no casan")
    out = []
    for r in rows:
        pid = r["ID"]; d = os.path.join(DIR_OUT, pid, "cls")
        out.append({"ID": pid, "GTR_over90percent": r["GTR_over90percent"],
                    "gtr_binary": r["gtr_binary"], "fold": test_fold[pid],
                    "t1_path": f"{d}/{pid}_0000.nii.gz", "t1ce_path": f"{d}/{pid}_0001.nii.gz",
                    "t2_path": f"{d}/{pid}_0002.nii.gz", "flair_path": f"{d}/{pid}_0003.nii.gz",
                    "mask_path": f"{d}/tumor.nii.gz", "brainmask_path": f"{d}/brainmask.nii.gz",
                    "cls_ready": int(producto_ok(pid)),
                    "Age_at_scan_years": r.get("Age_at_scan_years", ""), "Gender": r.get("Gender", "")})
    os.makedirs(os.path.dirname(SRI24_MANIFEST), exist_ok=True)
    tmp = SRI24_MANIFEST + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=A.MANIFEST_COLS); w.writeheader(); w.writerows(out)
    os.replace(tmp, SRI24_MANIFEST)
    n = sum(r["cls_ready"] for r in out)
    print(f"[sri24_input] manifest -> {SRI24_MANIFEST}  filas={len(out)} cls_ready={n}")
    return n


# PNG de QC: 4 canales + tumor + contorno de la plantilla en 3 planos
def qc_png(pid, out_dir=None):
    import nibabel as nib
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = os.path.join(DIR_OUT, pid); out_dir = out_dir or os.path.join(QC_DIR, "sri24_input")
    os.makedirs(out_dir, exist_ok=True)
    ras = lambda a: a[::-1, ::-1, :]   # LPS -> RAS para dibujar (R a la derecha)
    x = {c: ras(np.asarray(nib.load(f"{d}/{pid}_{c}.nii.gz").dataobj)) for _, c in CH}
    tum = ras(np.asarray(nib.load(f"{d}/tumor.nii.gz").dataobj))
    tb = ras(template()[2]); tv = ras(np.asarray(nib.load(TEMPLATE).dataobj))
    ctr = np.argwhere(tum > 0).mean(0).astype(int)
    m = json.load(open(f"{d}/sri24_input.json"))
    fig, ax = plt.subplots(3, 5, figsize=(17, 10.5))
    def show(a, A_, cont=None, t=None):
        A_.imshow(a.T, cmap="gray", origin="lower",
                  vmin=0, vmax=np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1)
        if cont is not None: A_.contour(cont.T.astype(float), levels=[0.5], colors="cyan", linewidths=0.7)
        if t is not None:
            A_.imshow(np.ma.masked_equal(t, 0).T, origin="lower", cmap="autumn", alpha=0.5, vmin=0, vmax=4)
    z, y, xx = ctr[2], ctr[1], ctr[0]
    for k, (n, c) in enumerate(CH):
        show(x[c][:, :, z], ax[0, k], tb[:, :, z]); ax[0, k].set_title(f"{n} axial z={z}")
    show(x["0001"][:, :, z], ax[0, 4], tb[:, :, z], tum[:, :, z]); ax[0, 4].set_title("T1ce + tumor")
    for k, (n, c) in enumerate(CH):
        show(x[c][:, y, :], ax[1, k], tb[:, y, :]); ax[1, k].set_title(f"{n} coronal y={y}")
    show(x["0001"][:, y, :], ax[1, 4], tb[:, y, :], tum[:, y, :]); ax[1, 4].set_title("T1ce + tumor coronal")
    show(x["0000"][xx, :, :], ax[2, 0], tb[xx, :, :]); ax[2, 0].set_title(f"T1 sagital x={xx} (A→)")
    show(x["0001"][xx, :, :], ax[2, 1], tb[xx, :, :], tum[xx, :, :]); ax[2, 1].set_title("T1ce + tumor sagital")
    show(tv[:, :, z], ax[2, 2]); ax[2, 2].set_title("PLANTILLA SRI24 axial z")
    show(tv[:, y, :], ax[2, 3]); ax[2, 3].set_title("PLANTILLA coronal y")
    show(x["0000"][:, :, z] / (np.percentile(x["0000"][x["0000"] > 0], 99) + 1e-6) -
         tv[:, :, z] / np.percentile(tv[tv > 0], 99), ax[2, 4])
    ax[2, 4].images[0].set_cmap("bwr"); ax[2, 4].images[0].set_clim(-1, 1)
    ax[2, 4].set_title("T1 − plantilla (norm.)")
    for A_ in ax.flat: A_.set_xticks([]); A_.set_yticks([])
    for A_ in ax[0]: A_.text(2, 2, "R →", color="yellow", fontsize=9)
    fig.suptitle(f"{pid} [{m['estado']}]  Dice cerebro={m['dice_brain']}  ventr={m.get('dice_ventr')}  "
                 f"det={m['det']} esc={m['escalas']}  tumor FOV={m['tumor_fov_frac']}  "
                 f"lat nat/sri/idx={m['lat_world_native']}/{m['lat_world_sri24']}/{m['lat_index_sri24']}  "
                 f"reg={m['registro']['secuencia']}{'+máscara tumor' if m['registro']['tumor_enmascarado_en_coste'] else ''}"
                 + ("\n" + " | ".join(m["errores"]) if m["errores"] else ""), fontsize=10)
    fig.tight_layout()
    p = os.path.join(out_dir, f"{pid}.png"); fig.savefig(p, dpi=85); plt.close(fig)
    return p


# compare: ¿qué secuencia registrar y con qué máscara de coste?
def compare(pid):
    src = A.entradas(pid)
    _, t_aff, t_brain = template()
    work = os.path.join(DIR_OUT, f".cmp_{pid}"); os.makedirs(work, exist_ok=True)
    rows = []
    try:
        for seq in ("T1", "T1ce"):
            for mt in (False, True):
                mat, _, info = register(pid, src, seq, mt, f"{work}/{seq}_{int(mt)}_")
                import ants
                bm = ants.apply_transforms(fixed=template()[0], moving=ants.image_read(src["brainmask"]),
                                           transformlist=[mat], interpolator="linear").numpy() > 0.5
                rows.append(dict(ID=pid, seq=seq, mask_tumor=int(mt), **info, **affine_info(mat),
                                 dice_brain=dice(bm, t_brain), dice_ventr=ventr_dice(pid, mat)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rows


class _Timeout(Exception): pass
def _alarm(*_): raise _Timeout()

def _one(pid, timeout, png, cmp):
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    t = time.time()
    try:
        out = compare(pid) if cmp else build(pid, png=png)
        return pid, "ok", None, out, time.time() - t
    except _Timeout:
        return pid, f"timeout>{timeout}s", None, None, time.time() - t
    except Exception as e:
        return pid, f"fail: {e}", None, None, time.time() - t
    finally:
        signal.alarm(0)

QC_KEYS = ["estado", "dice_brain", "dice_ventr", "det", "escalas", "traslacion_mm", "mi",
           "brain_fov_frac", "tumor_fov_frac", "crop_brain_out_frac", "crop_tumor_out_frac", "tumor_native_mm3", "tumor_sri24_mm3",
           "tumor_vol_ratio_vs_det", "lat_world_native", "lat_world_sri24", "lat_index_sri24",
           "lat_delta_native_mm", "lat_delta_sri24_mm", "lat_pred_err_mm", "lat_cambia", "lat_vs_plantilla",
           "brain_vox", "reg_s", "errores"]

def main():
    ap = argparse.ArgumentParser(description="espacio de clasificación B: afín a SRI24")
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nproc", type=int, default=int(env("SRI24_NPROC", "6")))
    ap.add_argument("--timeout", type=int, default=int(env("TIMEOUT_SRI24_INPUT", "900")))
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--check", default="")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    if a.manifest_only:
        write_manifest(); return 0
    if a.check:
        ok = producto_ok(a.check); print(f"{a.check}: {'OK' if ok else 'SIN PRODUCTO VERIFICADO'}")
        return 0 if ok else 1
    if a.ids:
        ids = ([l.strip() for l in open(a.ids) if l.strip()] if os.path.isfile(a.ids)
               else [i.strip() for i in a.ids.split(",") if i.strip()])
    else:
        ids = A.cohort_ids()
    if a.limit > 0: ids = ids[:a.limit]
    todo = ids if (a.force or a.compare) else [i for i in ids if not producto_ok(i)]
    print(f"[sri24_input] {'COMPARE ' if a.compare else ''}reg={REG_SEQ} mask_tumor={REG_MASK_TUMOR} "
          f"ids={len(ids)} pendientes={len(todo)} nproc={a.nproc} timeout={a.timeout}s -> {DIR_OUT}")
    if a.dry_run: return 0
    os.makedirs(DIR_OUT, exist_ok=True); template()
    fn = functools.partial(_one, timeout=a.timeout, png=a.png, cmp=a.compare)
    res = []
    if a.nproc > 1 and len(todo) > 1:
        from multiprocessing import Pool
        with Pool(min(a.nproc, len(todo))) as pool:
            for r in pool.imap_unordered(fn, todo): res.append(r); _report(r, a.compare)
    else:
        for pid in todo: r = fn(pid); res.append(r); _report(r, a.compare)
    if a.compare:
        rows = [x for r in res if r[1] == "ok" for x in r[3]]
        if rows:
            p = os.path.join(QC_DIR, "sri24_compare_reg.csv"); os.makedirs(QC_DIR, exist_ok=True)
            old = [x for x in csv.DictReader(open(p))] if os.path.exists(p) else []
            keep = [x for x in old if x["ID"] not in {r["ID"] for r in rows}]
            cols = list(rows[0].keys())
            with open(p, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(keep + rows)
            print(f"[sri24_input] comparativa -> {p}")
        return 0
    rows, revisar = [], []
    for pid, st, _, m, dt in res:
        if st == "ok":
            rows.append({"ID": pid, **{k: m.get(k, "") for k in QC_KEYS}})
            if m["estado"] != "PASA": revisar.append(f"{pid}\t{m['estado']}\t{m['dice_brain']}")
        else:
            rows.append({"ID": pid, "estado": "FALLA", "errores": st}); revisar.append(f"{pid}\tFALLA\t{st}")
    if rows: print(f"[sri24_input] QC -> {A.upsert_qc(rows, 'qc_sri24_registro')}")
    if revisar:
        p = os.path.join(QC_DIR, "sri24_revision.txt")
        with open(p, "a") as fh: fh.write("\n".join(revisar) + "\n")
        print(f"[sri24_input] revisión manual ({len(revisar)}) -> {p}")
    write_manifest()
    nok = sum(r[1] == "ok" for r in res)
    print(f"[sri24_input] construidos={nok} fallos={len(res)-nok} skip={len(ids)-len(todo)}")
    return 1 if nok < len(res) else 0

def _report(r, cmp):
    pid, st, _, m, dt = r
    if st != "ok": print(f"  FAIL {pid} ({dt:.0f}s): {st}"); return
    if cmp:
        for x in m:
            print(f"  {pid} {x['seq']:5s} mask={x['mask_tumor']} Dice={x['dice_brain']} ventr={x['dice_ventr']} "
                  f"MI={x['mi']} det={x['det']} ({x['reg_s']}s)")
    else:
        print(f"  {m['estado']} {pid} ({dt:.0f}s) Dice={m['dice_brain']} ventr={m['dice_ventr']} det={m['det']} "
              f"tumorFOV={m['tumor_fov_frac']} lat={m['lat_world_native']}/{m['lat_world_sri24']}/"
              f"{m['lat_index_sri24']} {m['errores'] or ''}")

if __name__ == "__main__":
    sys.exit(main())
