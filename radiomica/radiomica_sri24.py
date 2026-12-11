#!/usr/bin/env python3
import os, sys, json, time, hashlib, argparse, logging, resource, platform
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.signal import fftconvolve
from scipy.fft import fftn, fftshift
import radiomics
from radiomics import featureextractor, imageoperations, getFeatureClasses

radiomics.setVerbosity(logging.ERROR)
logging.getLogger("radiomics").setLevel(logging.ERROR)

def env(k, d=""): return os.environ.get(k, d)
GTR_DATA   = env("GTR_DATA", "/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort")
COH_ROOT   = env("COHORT_ROOT", GTR_DATA + "/hucalike")
DIR_IN     = env("DIR_SRI24_INPUT", COH_ROOT + "/derivatives/sri24_input")
MANIFEST   = env("SRI24_MANIFEST", COH_ROOT + "/tables/sri24_manifest.csv")
STACK_MATRIX = env("STACK_MATRIX", GTR_DATA + "/PROYECTO_GTR/modelado9/out/stack_matrix.csv")
DIR_CANON  = env("DIR_RADIOMICA", GTR_DATA + "/features7")
LIMIT_ROOT = env("RADIOMICA_LIMIT_ROOT", GTR_DATA + "/outputs/bloqueG/limit_root")
HERE       = os.path.dirname(os.path.abspath(__file__))
BW_FILE    = env("RADIOMICA_BINWIDTHS", os.path.join(HERE, "..", "config", "radiomica_sri24_binwidths.json"))
CANON_NAME = "radiomica_sri24_444"
N_COHORTE  = 444
SCHEMA     = 1

# parámetros PRE-REGISTRADOS — no se tocan aquí
MODS      = {"T1": "0000", "T1GD": "0001", "T2": "0002", "FLAIR": "0003"}
REF_MOD   = "T1GD"   # shape solo aquí
ROI_DEF   = {"ET": (4,), "TC": (1, 4), "WT": (1, 2, 4)}
MIN_VOX   = 64
SHAPE_EXP = (240, 240, 155)
BW_ORIG   = 0.15
BW_FIJOS  = ("original",)
BW_BINS_OBJ = 48
LBP_DISTINTOS_MIN = 48
LBP_PASO_DEC = 4
PAD       = 15   # padDistance
LOG_SIGMAS = [1.0, 2.0, 3.0, 4.0, 5.0]
WAVELET   = {"wavelet": "coif1", "level": 1, "start_level": 0}
LBP3D     = {"lbp3DLevels": 2, "lbp3DIcosphereRadius": 1, "lbp3DIcosphereSubdivision": 1}
GABOR     = {"sigma": 2.0, "frequencies": [0.1, 0.25], "angles_deg": [0, 45], "psi": 0.0}
FOURIER_CUBO = 160
TEXTURA   = ["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]
PYRAD_TIPOS = ["Original", "Wavelet", "LoG", "Gradient", "LBP3D"]
FIJAS     = ("square", "squareroot", "logarithm", "exponential")   # rev. 3: a mano
M_REF     = 10.0
SETTINGS  = {"normalize": False, "resampledPixelSpacing": None, "interpolator": None,
             "padDistance": PAD, "preCrop": True, "correctMask": True, "force2D": False,
             "resegmentRange": None, "removeOutliers": None, "label": 1,
             "binWidth": BW_ORIG, "voxelArrayShift": 0, "gradientUseSpacing": True,
             "minimumROIDimensions": 2, "minimumROISize": None}

def nombres_imagen():
    """Las 27 imágenes por (modalidad, ROI), con el nombre que da PyRadiomics."""
    w = [f"wavelet-{a}{b}{c}" for a in "LH" for b in "LH" for c in "LH"]
    lg = [f"log-sigma-{str(s).replace('.', '-')}-mm-3D" for s in LOG_SIGMAS]
    gb = [f"gabor-f{f}-th{t}" for f in GABOR["frequencies"] for t in GABOR["angles_deg"]]
    return (["original"] + w + lg + ["square", "squareroot", "logarithm", "exponential",
            "gradient", "lbp-3D-m1", "lbp-3D-m2", "lbp-3D-k"] + gb + ["fourier3D"])
IMAGENES = nombres_imagen()
assert len(IMAGENES) == 27

_FC = getFeatureClasses()
def feats_de(clase):
    return sorted(n for n, dep in _FC[clase].getFeatureNames().items() if not dep)
FEATS = {c: feats_de(c) for c in ["shape"] + TEXTURA}

def columnas_esperadas():
    cols = [f"{REF_MOD}_{r}_original_shape_{f}" for r in ROI_DEF for f in FEATS["shape"]]
    for m in MODS:
        for r in ROI_DEF:
            for im in IMAGENES:
                clases = ["firstorder"] if im == "fourier3D" else TEXTURA
                cols += [f"{m}_{r}_{im}_{c}_{f}" for c in clases for f in FEATS[c]]
    return cols

def sha256(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(bs), b""): h.update(b)
    return h.hexdigest()

def jhash(o): return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()

def sig2(x):
    """Redondeo a 2 cifras significativas."""
    return float(f"{x:.2g}")

def escribe_atomico(path, fn):
    tmp = path + ".tmp"
    fn(tmp); os.replace(tmp, path)

def ids_cohorte():
    m = pd.read_csv(MANIFEST)
    m = m[m["cls_ready"] == 1]
    return sorted(m["ID"].tolist())

def ids_piloto():
    return ids_cohorte()[::11]

def en_brazo_tabular():
    """Los 437 = los que tienen OOF de B3 en stack_matrix."""
    d = pd.read_csv(STACK_MATRIX)
    s = set(d.loc[d["base_vol_edad_lado"].notna(), "paciente_id"])
    assert len(s) == 437, f"intersección de B3 = {len(s)} (esperado 437)"
    return s

def entradas(pid):
    d = os.path.join(DIR_IN, pid)
    f = {m: os.path.join(d, f"{pid}_{c}.nii.gz") for m, c in MODS.items()}
    f["brainmask"] = os.path.join(d, "brainmask.nii.gz")
    f["tumor"] = os.path.join(d, "tumor.nii.gz")
    return f

def lee(pid):
    f = entradas(pid)
    img = {k: sitk.ReadImage(p) for k, p in f.items()}
    ref = img["tumor"]
    for k, im in img.items():
        assert im.GetSize() == SHAPE_EXP, f"{pid}/{k}: tamaño {im.GetSize()}"
        assert np.allclose(im.GetSpacing(), (1, 1, 1)), f"{pid}/{k}: spacing {im.GetSpacing()}"
        assert np.allclose(im.GetOrigin(), ref.GetOrigin()) and \
               np.allclose(im.GetDirection(), ref.GetDirection()), f"{pid}/{k}: geometría"
    return f, img

def zscore(im, cerebro):
    a = sitk.GetArrayFromImage(im).astype(np.float64)
    v = a[cerebro]
    z = np.zeros(a.shape, np.float32)
    z[cerebro] = ((v - v.mean()) / v.std()).astype(np.float32)
    o = sitk.GetImageFromArray(z); o.CopyInformation(im)
    return o, float(v.mean()), float(v.std())

def gabor_kernel(sigma, freq, theta):
    """Gabor 3D del tutor: envolvente gaussiana isótropa, portadora coseno a lo largo de"""
    r = int(np.ceil(2.5 * sigma))
    z, y, x = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].astype(np.float64)
    xp = x * np.cos(theta) + y * np.sin(theta)
    yp = -x * np.sin(theta) + y * np.cos(theta)
    k = np.exp(-0.5 * (xp ** 2 + yp ** 2 + z ** 2) / sigma ** 2) * \
        np.cos(2 * np.pi * freq * xp + GABOR["psi"])
    return k / np.abs(k).sum()

def a_sitk(arr, ref):
    o = sitk.GetImageFromArray(np.ascontiguousarray(arr, dtype=np.float32)); o.CopyInformation(ref)
    return o

def espectro(zarr, roi):
    idx = np.nonzero(roi)
    lo = [int(i.min()) for i in idx]; hi = [int(i.max()) + 1 for i in idx]
    caja = [h - l for l, h in zip(lo, hi)]
    if max(caja) > FOURIER_CUBO:
        raise ValueError(f"caja del ROI {caja} > {FOURIER_CUBO}³")
    sub = np.where(roi, zarr, 0)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    cubo = np.zeros((FOURIER_CUBO,) * 3, np.float64)
    off = [(FOURIER_CUBO - c) // 2 for c in caja]
    cubo[off[0]:off[0] + caja[0], off[1]:off[1] + caja[1], off[2]:off[2] + caja[2]] = sub
    s = np.log1p(np.abs(fftshift(fftn(cubo, workers=1)))).astype(np.float32)
    m = np.ones(s.shape, np.uint8)
    m[(FOURIER_CUBO // 2,) * 3] = 0   # DC tras fftshift (n par → índice n/2)
    return s, m, caja

def _img_sitk(arr, spacing=(1.0, 1.0, 1.0), dtype=np.float32):
    o = sitk.GetImageFromArray(arr.astype(dtype)); o.SetSpacing(spacing); return o

def transformada_fija(nombre, x, M=M_REF):
    """square/squareroot/logarithm/exponential de PyRadiomics 3.1.0"""
    x = x.astype(np.float64)
    if nombre == "square":
        return ((1 / np.sqrt(M)) * x) ** 2
    if nombre == "squareroot":   # sign·√(|x|·M)
        return np.sign(x) * np.sqrt(np.abs(x) * M)
    if nombre == "logarithm":
        return np.sign(x) * np.log1p(np.abs(x)) * (M / np.log1p(M))
    if nombre == "exponential":   # exp(x·ln M / M): M ↦ M
        return np.exp(x * (np.log(M) / M))
    raise ValueError(nombre)

def imagenes_filtradas(img_c, msk_c, settings):
    """Genera las 26 imágenes no-Fourier sobre el recorte (ROI + PAD): las funciones de"""
    args = dict(settings)
    gens = {"Original": {}, "Wavelet": WAVELET, "LoG": {"sigma": LOG_SIGMAS},
            "Gradient": {}, "LBP3D": LBP3D}
    for tipo in PYRAD_TIPOS:
        a = dict(args); a.update(gens[tipo])
        for im, nombre, _kw in getattr(imageoperations, f"get{tipo}Image")(img_c, msk_c, **a):
            yield nombre, im
    arr = sitk.GetArrayFromImage(img_c).astype(np.float64)
    for nombre in FIJAS:
        o = sitk.GetImageFromArray(transformada_fija(nombre, arr)); o.CopyInformation(img_c)
        yield nombre, o
    for f in GABOR["frequencies"]:
        for t in GABOR["angles_deg"]:
            k = gabor_kernel(GABOR["sigma"], f, np.deg2rad(t))
            yield f"gabor-f{f}-th{t}", a_sitk(fftconvolve(arr, k, mode="same"), img_c)

def _extractor(clases):
    e = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    e.disableAllFeatures(); e.disableAllImageTypes(); e.enableImageTypeByName("Original")
    for c in clases: e.enableFeatureClassByName(c)
    return e

class Extractores:
    def __init__(self):
        self.shape = _extractor(["shape"])
        self.tex = _extractor(TEXTURA)
        self.fo = _extractor(["firstorder"])

def bw_tipo(nombre, bw):
    return BW_ORIG if nombre in BW_FIJOS else bw[nombre]

def roi_masks(tumor_arr):
    return {r: np.isin(tumor_arr, labs) for r, labs in ROI_DEF.items()}

def recorte(img, msk, settings, pad):
    bb, corr = imageoperations.checkMask(img, msk, **settings)
    if bb is None: raise ValueError("checkMask falló")
    if corr is not None: msk = corr
    if pad is None:
        return img, msk
    return imageoperations.cropToTumorMask(img, msk, bb, padDistance=pad)

def features_roi(zimg, zarr, roi_arr, ext, bw, settings, pad=PAD):
    """Features de UNA (modalidad, ROI): 26 imágenes × 93 + Fourier FO (18)."""
    msk = a_sitk(roi_arr.astype(np.uint8), zimg); msk = sitk.Cast(msk, sitk.sitkUInt8)
    img_c, msk_c = recorte(zimg, msk, settings, pad)
    bb_c, _ = imageoperations.checkMask(img_c, msk_c, **settings)
    out, vistas = {}, []
    for nombre, im in imagenes_filtradas(img_c, msk_c, settings):
        im2, m2 = imageoperations.cropToTumorMask(im, msk_c, bb_c)
        kw = dict(settings); kw["binWidth"] = bw_tipo(nombre, bw)
        out.update(ext.tex.computeFeatures(im2, m2, nombre, **kw)); vistas.append(nombre)
    s, m, _ = espectro(zarr, roi_arr)
    kw = dict(settings); kw["binWidth"] = bw["fourier3D"]
    out.update(ext.fo.computeFeatures(_img_sitk(s), _img_sitk(m, dtype=np.uint8), "fourier3D", **kw))
    vistas.append("fourier3D")
    if sorted(vistas) != sorted(IMAGENES):
        raise RuntimeError(f"imágenes generadas ≠ esperadas: {sorted(set(IMAGENES) ^ set(vistas))}")
    return out

def extrae_paciente(pid, bw, pad=PAD):
    t0 = time.time()
    f, img = lee(pid)
    cerebro = sitk.GetArrayFromImage(img["brainmask"]) > 0
    tum = sitk.GetArrayFromImage(img["tumor"])
    labs = sorted(int(x) for x in np.unique(tum))
    assert set(labs) <= {0, 1, 2, 4}, f"{pid}: etiquetas {labs}"
    rois = roi_masks(tum)
    nvox = {r: int(a.sum()) for r, a in rois.items()}
    ext = Extractores(); settings = dict(SETTINGS)
    feats, zstats = {}, {}
    zimgs = {}
    for m in MODS:
        zimgs[m], mu, sd = zscore(img[m], cerebro); zstats[m] = (mu, sd)
    for r, roi in rois.items():
        if nvox[r] < MIN_VOX:
            continue
        msk = sitk.Cast(a_sitk(roi.astype(np.uint8), img["tumor"]), sitk.sitkUInt8)
        bb, _ = imageoperations.checkMask(zimgs[REF_MOD], msk, **settings)
        for k, v in ext.shape.computeShape(zimgs[REF_MOD], msk, bb, **settings).items():
            feats[f"{REF_MOD}_{r}_{k}"] = v
        for m in MODS:
            zarr = sitk.GetArrayFromImage(zimgs[m])
            for k, v in features_roi(zimgs[m], zarr, roi, ext, bw, settings, pad).items():
                feats[f"{m}_{r}_{k}"] = v
    feats = {k: float(v) for k, v in feats.items()}
    meta = {"id": pid, "nvox": nvox, "labels": labs,
            "roi_nan": [r for r in ROI_DEF if nvox[r] < MIN_VOX],
            "zscore_mu_sd": zstats, "segundos": round(time.time() - t0, 2),
            "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "sha256_insumos": {k: sha256(p) for k, p in f.items()}}
    return feats, meta

# parámetros congelados
def carga_bw():
    if not os.path.exists(BW_FILE):
        sys.exit(f"[radiomica] falta {BW_FILE}: corre --calibrar ANTES de extraer")
    d = json.load(open(BW_FILE))
    falta = [n for n in IMAGENES if n not in BW_FIJOS and n not in d["binwidth"]]
    if falta: sys.exit(f"[radiomica] {BW_FILE} incompleto: {falta}")
    return d["binwidth"], sha256(BW_FILE)

def parametros(bw, bw_sha):
    return {
        "schema": SCHEMA, "doc": "docs/22_bloque_G.md",
        "codigo_sha256": sha256(os.path.abspath(__file__)),
        "pyradiomics": {"version": radiomics.__version__,
                        "wheel": "pyradiomics-3.1.0-cp39-cp39-manylinux1_x86_64.whl",
                        "wheel_sha256": "2975209dbbed49e7fad241db0cfc15d1ba5fadb85b612410bee55ed3fefde2f1",
                        "cmatrices_sha256": sha256(os.path.join(os.path.dirname(radiomics.__file__),
                                                   [x for x in os.listdir(os.path.dirname(radiomics.__file__))
                                                    if x.startswith("_cmatrices")][0]))},
        "python": platform.python_version(), "numpy": np.__version__,
        "simpleitk": sitk.Version_VersionString(),
        "settings": SETTINGS, "modalidades": MODS, "ref_shape": REF_MOD,
        "rois": {k: list(v) for k, v in ROI_DEF.items()}, "min_vox": MIN_VOX,
        "imagenes": IMAGENES, "escala_fija": {"tipos": list(FIJAS), "M_REF": M_REF},
        "log_sigmas": LOG_SIGMAS, "wavelet": WAVELET, "lbp3d": LBP3D,
        "gabor": GABOR, "fourier_cubo": FOURIER_CUBO, "zscore": "brainmask, fuera=0",
        "binwidth": {n: bw_tipo(n, bw) for n in IMAGENES}, "binwidths_file_sha256": bw_sha,
        "n_columnas": len(columnas_esperadas()),
    }

# calibración de binWidth
def rangos_piloto(pid):
    """Rango (máx−mín) dentro del WT de cada imagen filtrada, por modalidad, con los"""
    f, img = lee(pid)
    cerebro = sitk.GetArrayFromImage(img["brainmask"]) > 0
    tum = sitk.GetArrayFromImage(img["tumor"])
    wt = np.isin(tum, ROI_DEF["WT"])
    settings = dict(SETTINGS); filas = []
    idx = np.nonzero(wt); caja = [int(i.max() - i.min() + 1) for i in idx]
    for m in MODS:
        zimg, _, _ = zscore(img[m], cerebro)
        msk = sitk.Cast(a_sitk(wt.astype(np.uint8), zimg), sitk.sitkUInt8)
        img_c, msk_c = recorte(zimg, msk, settings, PAD)
        mc = sitk.GetArrayFromImage(msk_c) > 0
        for nombre, im in imagenes_filtradas(img_c, msk_c, settings):
            v = sitk.GetArrayFromImage(im)[mc]
            u = np.unique(v.astype(np.float64))
            filas.append({"id": pid, "mod": m, "imagen": nombre, "min": float(v.min()),
                          "max": float(v.max()), "distintos": int(u.size),
                          "paso": float(np.diff(u).min()) if u.size > 1 else np.nan})
        s, sm, _ = espectro(sitk.GetArrayFromImage(zimg), wt)
        v = s[sm > 0]
        filas.append({"id": pid, "mod": m, "imagen": "fourier3D", "min": float(v.min()),
                      "max": float(v.max()), "distintos": int(np.unique(v).size)})
    return filas, caja

def nbins(lo, hi, bw):
    return int(np.floor(hi / bw) - np.floor(lo / bw) + 1)

def calibrar(nproc):
    from joblib import Parallel, delayed
    if os.path.exists(BW_FILE) and env("RADIOMICA_RECALIBRAR") != "1":
        sys.exit(f"[radiomica] {BW_FILE} ya existe y está CONGELADO. No se recalibra "
                 "(RADIOMICA_RECALIBRAR=1 solo antes de cualquier extracción real).")
    ids = ids_piloto(); assert len(ids) == 41, len(ids)
    t0 = time.time()
    res = Parallel(n_jobs=nproc, backend="loky")(delayed(rangos_piloto)(p) for p in ids)
    df = pd.DataFrame([r for fs, _ in res for r in fs]); cajas = [c for _, c in res]
    df["rango"] = df["max"] - df["min"]
    bw, resumen = {}, {}
    for nombre in IMAGENES:
        d = df[df.imagen == nombre]
        med = float(d.rango.median()); dist = float(d.distintos.median())
        if nombre in BW_FIJOS:
            b, regla = BW_ORIG, "fijo 0,15"
        elif nombre in ("lbp-3D-m1", "lbp-3D-m2") and dist < LBP_DISTINTOS_MIN:
            paso = d.paso.to_numpy()
            assert np.allclose(paso, paso[0], rtol=1e-9), f"{nombre}: paso entre códigos no constante"
            b = float(np.floor(paso[0] * 10 ** LBP_PASO_DEC) / 10 ** LBP_PASO_DEC)
            regla = (f"LBP: {dist:.0f} códigos < {LBP_DISTINTOS_MIN} → un bin por código "
                     f"(paso {paso[0]:.9f}, truncado a {LBP_PASO_DEC} decimales)")
        else:
            b, regla = sig2(med / BW_BINS_OBJ), "rango WT mediano / 48, 2 cifras"
        if nombre not in BW_FIJOS: bw[nombre] = b
        nb = np.array([nbins(lo, hi, b) for lo, hi in zip(d["min"], d["max"])])
        resumen[nombre] = {"binwidth": b, "regla": regla, "rango_WT_mediano": round(med, 6),
                           "valores_distintos_mediana": dist,
                           "bins_mediana": float(np.median(nb)), "bins_p5": float(np.percentile(nb, 5)),
                           "bins_p95": float(np.percentile(nb, 95)), "bins_min": int(nb.min()),
                           "bins_max": int(nb.max()), "frac_lt16": round(float((nb < 16).mean()), 4),
                           "frac_gt128": round(float((nb > 128).mean()), 4),
                           "frac_bins_igual_distintos": round(float((nb == d.distintos.to_numpy()).mean()), 4)}
    previas = []
    if os.path.exists(BW_FILE):
        old = json.load(open(BW_FILE))
        previas = old.get("revisiones_previas", []) + [{
            "sha256": sha256(BW_FILE), "congelado": old["congelado"], "binwidth": old["binwidth"],
            "cambios": {n: [old["binwidth"].get(n, BW_ORIG), bw.get(n, BW_ORIG)] for n in IMAGENES
                        if old["binwidth"].get(n, BW_ORIG) != bw.get(n, BW_ORIG)}}]
    out = {"congelado": time.strftime("%Y-%m-%dT%H:%M:%S"), "doc": "docs/22_bloque_G.md §3.3 + anexo A",
           "piloto": {"regla": "1 de cada 11 del sri24_manifest ordenado (cls_ready==1)",
                      "n": len(ids), "ids_sha256": jhash(ids), "ciego_a_etiqueta": True,
                      "filas": len(df), "caja_WT_max": [int(x) for x in np.max(cajas, axis=0)]},
           "pyradiomics": radiomics.__version__, "binwidth": bw, "resumen": resumen,
           "segundos": round(time.time() - t0, 1), "revisiones_previas": previas}
    os.makedirs(os.path.dirname(BW_FILE), exist_ok=True)
    escribe_atomico(BW_FILE, lambda p: json.dump(out, open(p, "w"), indent=1))
    print(f"[radiomica] binWidths CONGELADOS -> {BW_FILE} ({out['segundos']} s)")
    for n, r in resumen.items():
        print(f"  {n:24s} bw={r['binwidth']:<8g} rango_med={r['rango_WT_mediano']:<9.4g} "
              f"bins med {r['bins_mediana']:.0f} [p5 {r['bins_p5']:.0f}, p95 {r['bins_p95']:.0f}] "
              f"<16 {r['frac_lt16']:.3f}  ({r['regla']})")

def trabajo(pid, bw, root, phash, force):
    radiomics.setVerbosity(logging.ERROR); logging.getLogger("radiomics").setLevel(logging.ERROR)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    d = os.path.join(root, "por_paciente"); os.makedirs(d, exist_ok=True)
    fpq, fjs = os.path.join(d, f"{pid}.parquet"), os.path.join(d, f"{pid}.json")
    if not force and os.path.exists(fpq) and os.path.exists(fjs):
        try:
            if json.load(open(fjs)).get("params_hash") == phash:
                return pid, "skip", None
        except Exception:
            pass
    try:
        feats, meta = extrae_paciente(pid, bw)
    except Exception as e:
        return pid, "error", f"{type(e).__name__}: {e}"
    esperadas = columnas_esperadas()
    extra = set(feats) - set(esperadas)
    if extra:
        return pid, "error", f"columnas inesperadas ({len(extra)}): {sorted(extra)[:5]}"
    nan_roi = {r for r in meta["roi_nan"]}
    falta = [c for c in esperadas if c not in feats and c.split("_")[1] not in nan_roi]
    if falta:
        return pid, "error", f"faltan columnas de ROIs válidos ({len(falta)}): {falta[:5]}"
    fila = pd.DataFrame([[feats.get(c, np.nan) for c in esperadas]], columns=esperadas)
    fila.insert(0, "ID", pid)
    meta["params_hash"] = phash
    meta["n_features_no_nan"] = int(np.isfinite(fila[esperadas].to_numpy(float)).sum())
    escribe_atomico(fpq, lambda p: fila.to_parquet(p, index=False))
    escribe_atomico(fjs, lambda p: json.dump(meta, open(p, "w"), indent=1))
    return pid, "ok", meta["segundos"]

def ensambla(ids, root, params, canonico):
    esperadas = columnas_esperadas()
    filas, metas = [], {}
    for pid in ids:
        filas.append(pd.read_parquet(os.path.join(root, "por_paciente", f"{pid}.parquet")))
        metas[pid] = json.load(open(os.path.join(root, "por_paciente", f"{pid}.json")))
    df = pd.concat(filas, ignore_index=True)
    brazo = en_brazo_tabular()
    df.insert(1, "en_brazo_tabular", df["ID"].isin(brazo))
    assert list(df.columns) == ["ID", "en_brazo_tabular"] + esperadas, "columnas ≠ esperadas"
    wt = [c for c in esperadas if c.split("_")[1] == "WT"]
    vacios = df.loc[df[wt].isna().all(axis=1), "ID"].tolist()
    if vacios: raise RuntimeError(f"pacientes vacíos (WT todo NaN): {vacios}")
    p = dict(params)
    p["sha256_insumos"] = {pid: jhash(m["sha256_insumos"]) for pid, m in metas.items()}
    p["n_filas"] = len(df); p["roi_nan"] = {pid: m["roi_nan"] for pid, m in metas.items() if m["roi_nan"]}
    p["segundos_paciente"] = {pid: m["segundos"] for pid, m in metas.items()}
    nombre = CANON_NAME if canonico else "radiomica_sri24_limit"
    if canonico:
        if len(df) != N_COHORTE or df["en_brazo_tabular"].sum() != 437:
            raise RuntimeError(f"cardinalidad {len(df)} / brazo {df['en_brazo_tabular'].sum()}: sin .DONE")
    fpq = os.path.join(root, nombre + ".parquet")
    escribe_atomico(fpq, lambda q: df.to_parquet(q, index=False))
    p["parquet_sha256"] = sha256(fpq)
    escribe_atomico(os.path.join(root, nombre + "_params.json"),
                    lambda q: json.dump(p, open(q, "w"), indent=1))
    if canonico:
        open(os.path.join(root, nombre + ".parquet.DONE"), "w").write(p["parquet_sha256"] + "\n")
    print(f"[radiomica] {fpq}: {df.shape[0]} filas × {len(esperadas)} features "
          f"(+ID, en_brazo_tabular){'  .DONE' if canonico else '  (limit: NO canónico)'}")

def lee_ids(s):
    if os.path.isfile(s): return [l.strip() for l in open(s) if l.strip() and not l.startswith("#")]
    return [x if x.startswith("UPENN") else f"UPENN-GBM-{x}_11" for x in s.split(",") if x]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrar", action="store_true")
    ap.add_argument("--ids"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=int(env("RADIOMICA_NPROC", "32")))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root", help="solo con --ids/--limit: otro root no canónico")
    a = ap.parse_args()
    if a.calibrar: return calibrar(a.nproc)
    bw, bw_sha = carga_bw()
    params = parametros(bw, bw_sha); phash = jhash(params)
    todos = ids_cohorte()
    assert len(todos) == N_COHORTE, f"manifest con {len(todos)} pacientes cls_ready"
    canonico = not (a.ids or a.limit)
    if canonico:
        if a.root: sys.exit("--root solo con --ids/--limit")
        ids, root = todos, DIR_CANON
    else:
        ids = lee_ids(a.ids) if a.ids else todos[:a.limit]
        root = os.path.abspath(a.root or LIMIT_ROOT)
        if os.path.abspath(root) == os.path.abspath(DIR_CANON):
            sys.exit("--ids/--limit NUNCA escriben en el root canónico")
        assert set(ids) <= set(todos), f"IDs fuera de la cohorte: {set(ids) - set(todos)}"
    os.makedirs(root, exist_ok=True)
    from joblib import Parallel, delayed
    print(f"[radiomica] {len(ids)} pacientes · nproc {a.nproc} · root {root} · "
          f"{len(columnas_esperadas())} columnas · params {phash[:12]}", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=min(a.nproc, len(ids)), backend="loky", verbose=5)(
        delayed(trabajo)(p, bw, root, phash, a.force) for p in ids)
    err = [(p, m) for p, s, m in res if s == "error"]
    seg = [m for _, s, m in res if s == "ok"]
    print(f"[radiomica] ok {len(seg)} · skip {sum(s == 'skip' for _, s, _ in res)} · "
          f"error {len(err)} · {time.time() - t0:.0f} s de pared"
          + (f" · {np.median(seg):.0f} s/paciente (mediana)" if seg else ""))
    for p, m in err: print(f"  ERROR {p}: {m}")
    if err: sys.exit(1)
    ensambla(ids, root, params, canonico)

if __name__ == "__main__":
    main()
