"""BLOQUE 5 / FASE 2 — Segmentacion de tumor de los 444, en DOS ESPACIOS."""
import argparse, csv, json, os, signal, subprocess, sys, time
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bakeoff"))
from geom import remuestrea

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD = ["t1", "t1ce", "t2", "flair"]   # == _0000.._0003

ESPACIOS = {
    "nativo": {
        "canal":   lambda pid, k: f"{ROOT}/hucalike/derivatives/seg_input/{pid}/{pid}_{k:04d}.nii.gz",
        "shape":   None,   # nativa: distinta en cada paciente
        "axcodes": ("R", "A", "S"),
        "reorienta": True,
        "out":     f"{ROOT}/seg_native/output",
        "work":    f"{ROOT}/seg_native",
        "qc":      f"{ROOT}/seg_native/qc/qc_seg_native.csv",
        "logs":    f"{ROOT}/seg_native/logs",
    },
    "sri24": {
        "canal":   lambda pid, k: f"{ROOT}/{pid}/{MOD[k]}.nii.gz",
        "shape":   (240, 240, 155),
        "axcodes": ("L", "P", "S"),
        "reorienta": False,
        "out":     f"{ROOT}/seg_sri24/output_nnunet",
        "work":    f"{ROOT}/seg_sri24",
        "qc":      f"{ROOT}/seg_sri24/qc/qc_seg_sri24_nnunet.csv",
        "logs":    f"{ROOT}/seg_sri24/logs_nnunet",
    },
}
ESP = ESPACIOS["nativo"]   # lo fija main() con --space
OUT = ESP["out"]

def canal(pid, k):
    """Ruta del canal k (0=T1, 1=T1ce, 2=T2, 3=FLAIR) en el espacio activo."""
    return ESP["canal"](pid, k)

SCHEMA = 2

def log(*a):
    print(f"[{time.strftime('%F %T')}]", *a, flush=True)

def escribe_sentinela(pid, g, reorientado=None):
    d = {"schema": SCHEMA, "ts": time.strftime("%F %T"), "modelo": g["ganador"],
         "dsc_ET_A": g["dsc_ET_A"], "motivo": g["motivo"]}
    if reorientado:
        d["reorientado"] = f"{reorientado}->RAS->{reorientado} (volteo exacto, sin interpolar)"
    json.dump(d, open(f"{OUT}/{pid}/.DONE", "w"), indent=1)

def sentinela_valida(pid, g):
    d, m = f"{OUT}/{pid}/.DONE", f"{OUT}/{pid}/mask.nii.gz"
    if not (os.path.exists(d) and os.path.exists(m)):
        return False
    try:
        s = json.load(open(d))
    except Exception:
        return False
    return s.get("schema") == SCHEMA and s.get("modelo") == g["ganador"]

def guarda(img, dst):
    tmp = dst + ".tmp.nii.gz"
    nib.save(img, tmp); os.replace(tmp, dst)

COHORTE_CSV = f"{ROOT}/hucalike/tables/cohort_final.csv"

def cohorte():
    """La cohorte la define la TABLA, no el arbol de salida: contar directorios"""
    with open(COHORTE_CSV) as f:
        ids = [r["ID"] for r in csv.DictReader(f)]
    assert len(ids) == len(set(ids)), "IDs duplicados en cohort_final.csv"
    return sorted(ids)

def assert_entrada(pid):
    """ASSERT no negociable: 4 canales, misma geometria, y DISTINTOS entre si"""
    import hashlib
    ref, hs = None, []
    for k in range(4):
        p = canal(pid, k)
        if not os.path.exists(p):
            return f"falta canal _{k:04d} ({os.path.basename(p)})"
        im = nib.load(p)
        if ref is None:
            ref = im
        elif im.shape != ref.shape or not np.allclose(im.affine, ref.affine, atol=1e-4):
            return f"GEOM_MISMATCH canal _{k:04d}"
        hs.append(hashlib.md5(open(p, "rb").read()).hexdigest())
    if len(set(hs)) != 4:
        return "CANALES_DUPLICADOS (orden no verificable)"
    esperada = ESP["axcodes"]
    if nib.aff2axcodes(ref.affine) != esperada and not ESP["reorienta"]:
        return f"ORIENTACION {nib.aff2axcodes(ref.affine)} != {''.join(esperada)}"
    if ESP["shape"] is not None and ref.shape != ESP["shape"]:
        return f"REJILLA {ref.shape} != {ESP['shape']}"
    return None

def reorienta_si_hace_falta(pid):
    """None si el paciente ya esta en la orientacion del espacio. Si no, escribe"""
    ref = nib.load(canal(pid, 0))
    orig = nib.aff2axcodes(ref.affine)
    if orig == ESP["axcodes"]:
        return None
    assert ESP["reorienta"], f"{pid}: orientacion {orig} en un espacio sin reorientacion"
    d = f"{ESP['work']}/_ras_in/{pid}"; os.makedirs(d, exist_ok=True)
    for k in range(4):
        im = nib.as_closest_canonical(nib.load(canal(pid, k)))
        assert nib.aff2axcodes(im.affine) == ESP["axcodes"], f"{pid}_{k}: {nib.aff2axcodes(im.affine)}"
        guarda(im, f"{d}/{pid}_{k:04d}.nii.gz")
    log(f"  REORIENTA {pid}: {''.join(orig)} -> {''.join(ESP['axcodes'])} (volteo exacto; vuelve a {''.join(orig)} al guardar)")
    return "".join(orig)

def devuelve_a_nativo(pid, pred):
    """Deshace el volteo: la mascara sale en la rejilla EXACTA del canal 0."""
    ref = nib.load(canal(pid, 0))
    t = nib.orientations.ornt_transform(nib.orientations.io_orientation(pred.affine),
                                        nib.orientations.io_orientation(ref.affine))
    back = pred.as_reoriented(t)
    assert back.shape == ref.shape and np.allclose(back.affine, ref.affine, atol=1e-3), (
        f"{pid}: la vuelta a nativo no reproduce la rejilla de la T1 "
        f"({back.shape} vs {ref.shape})")
    return nib.Nifti1Image(np.asanyarray(back.dataobj), ref.affine, back.header)

# camino nnU-Net
def corre_nnunet(ids, folds, timeout, G):
    plano = f"{ESP['work']}/_nnunet_in"; os.makedirs(plano, exist_ok=True)
    raw = f"{ESP['work']}/_nnunet_out"; os.makedirs(raw, exist_ok=True)
    quiero = {f"{pid}_{k:04d}.nii.gz" for pid in ids for k in range(4)}
    for f in os.listdir(plano):
        t = f"{plano}/{f}"
        if f in quiero:
            continue
        if not os.path.islink(t):
            sys.exit(f"{t} no es un enlace: no se borra; revisa {plano} a mano")
        os.unlink(t)
    reorientados = {}
    for pid in ids:
        o = reorienta_si_hace_falta(pid)
        if o:
            reorientados[pid] = o
        for k in range(4):
            s = f"{ESP['work']}/_ras_in/{pid}/{pid}_{k:04d}.nii.gz" if o else canal(pid, k)
            t = f"{plano}/{pid}_{k:04d}.nii.gz"
            if os.path.islink(t) and os.readlink(t) != s:
                os.unlink(t)   # enlace viejo al original no reorientado
            if not os.path.exists(t):
                os.symlink(s, t)
    args = (f"-i {plano} -o {raw} -d 2 -c 3d_fullres -f {folds} -tr nnUNetTrainer "
            f"-p nnUNetPlans --continue_prediction")
    dev = os.environ.get("NNUNET_DEVICE", "cuda")
    if dev == "cuda":
        pred = f"nnUNetv2_predict {args}"
    else:
        n = int(os.environ.get("NNUNET_CPU_THREADS", "24"))
        shim = ("import multiprocessing as m, sys; m.cpu_count = lambda: %d; "
                "from nnunetv2.inference.predict_from_raw_data import predict_entry_point as p; "
                "sys.argv[0] = 'nnUNetv2_predict'; p()") % n
        pred = f"{sys.executable} -c \"{shim}\" {args} -device {dev}"
    cmd = f"source {ROOT}/nnunet/nnunet_env.sh && {pred}"
    lim = timeout * max(1, len(ids))
    log(f"nnUNetv2_predict folds: {folds} | {len(ids)} casos | timeout {lim}s")
    pr = subprocess.Popen(cmd, shell=True, executable="/bin/bash", start_new_session=True)
    try:
        rc = pr.wait(timeout=lim)
    except subprocess.TimeoutExpired:
        log(f" nnU-Net agoto {lim}s: se mata su grupo de procesos y se vuelca lo predicho")
        os.killpg(pr.pid, signal.SIGTERM)
        try:
            pr.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(pr.pid, signal.SIGKILL); pr.wait()
        rc = 124
    if rc != 0:
        log(f" nnUNetv2_predict rc={rc}: se vuelca igualmente lo que haya predicho")
    ok = 0
    for pid in ids:
        src = f"{raw}/{pid}.nii.gz"
        if not os.path.exists(src):
            continue
        try:
            img = nib.load(src); img.get_fdata()
        except Exception as e:
            log(f"  {pid}: prediccion ilegible ({type(e).__name__}); se borra para rehacerla")
            os.remove(src); continue
        if pid in reorientados:
            img = devuelve_a_nativo(pid, img)
        os.makedirs(f"{OUT}/{pid}", exist_ok=True)
        guarda(img, f"{OUT}/{pid}/mask.nii.gz")
        escribe_sentinela(pid, G, reorientado=reorientados.get(pid))
        ok += 1
    log(f"volcadas {ok}/{len(ids)} mascaras a {OUT}")
    if rc != 0:
        raise SystemExit(rc)

# camino MONAI
def corre_monai(modelo, ids, timeout, G):
    if ESP is not ESPACIOS["nativo"]:
        sys.exit(f"--space sri24 solo admite --model nnunet (pedido '{modelo}'). "
                 f"El brazo SRI24 del contraste de anatomia DEBE usar el mismo "
                 f"segmentador que el nativo; si no, el contraste cambia modelo y "
                 f"espacio a la vez.")
    import torch
    sys.path.insert(0, f"{ROOT}/bakeoff")
    from infer_monai import build, a_etiquetas, ORDEN
    from monai.inferers import sliding_window_inference
    dev = torch.device("cuda")
    net, roi, ov = build(modelo, dev)
    for pid in ids:
        ref = nib.load(canal(pid, 0))
        # rejilla LPS 1mm iso que cubre el mismo campo
        zoom = np.array(ref.header.get_zooms()[:3], float)
        shp = tuple(int(np.ceil(s * z)) for s, z in zip(ref.shape, zoom))
        aff = np.diag([-1.0, -1.0, 1.0, 1.0])   # LPS 1mm
        centro = ref.affine @ np.array(list(np.array(ref.shape) / 2) + [1.0])
        aff[:3, 3] = centro[:3] - aff[:3, :3] @ (np.array(shp) / 2)
        assert nib.aff2axcodes(aff) == ("L", "P", "S"), f"ORIENTACION destino {nib.aff2axcodes(aff)}"
        vols = []
        for m in ORDEN[modelo]:   # orden del MODELO
            k = MOD.index(m)
            v = remuestrea(nib.load(f"{SEG_IN}/{pid}/{pid}_{k:04d}.nii.gz"), aff, shp, 1)
            nz = v > 0
            vols.append((v - v[nz].mean()) / (v[nz].std() + 1e-8) * nz)
        x = torch.from_numpy(np.stack(vols)[None].astype(np.float32))
        with torch.no_grad(), torch.autocast("cuda", enabled=True):
            p = sliding_window_inference(x.to(dev), roi, 1, net, overlap=ov)
        seg3 = (torch.sigmoid(p.float())[0] > 0.5).cpu().numpy().astype(np.uint8)
        lab = nib.Nifti1Image(a_etiquetas(seg3), aff)
        back = np.rint(remuestrea(lab, ref.affine, ref.shape, 0)).astype(np.uint8)   # -> nativo
        os.makedirs(f"{OUT}/{pid}", exist_ok=True)
        guarda(nib.Nifti1Image(back, ref.affine, ref.header), f"{OUT}/{pid}/mask.nii.gz")
        escribe_sentinela(pid, G)
        log(f"  {pid} ok")

def qc(ids):
    filas = []
    for pid in ids:
        p = f"{OUT}/{pid}/mask.nii.gz"
        if not os.path.exists(p):
            continue
        im = nib.load(p); m = np.rint(im.get_fdata()).astype(np.uint8)
        vox = float(np.prod(im.header.get_zooms()[:3]))
        ref = nib.load(canal(pid, 0))
        filas.append({"ID": pid,
                      "rejilla_ok": im.shape == ref.shape and np.allclose(im.affine, ref.affine, atol=1e-4),
                      "vox_NCR": int((m == 1).sum()), "vox_ED": int((m == 2).sum()),
                      "vox_ET": int((m == 4).sum()),
                      "vol_WT_ml": round((m > 0).sum() * vox / 1000, 2),
                      "et_presente": bool((m == 4).sum() > 0)})
    if filas:
        f = ESP["qc"]
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)
        log(f"QC -> {f} ({len(filas)} filas, rejilla_ok={sum(x['rejilla_ok'] for x in filas)}/{len(filas)})")

def cierra_etapa(cohorte_ids, g):
    """SENTINELA DE ETAPA: solo se escribe si la CARDINALIDAD cuadra con la cohorte"""
    hechos = [p for p in cohorte_ids if sentinela_valida(p, g)]
    falta = [p for p in cohorte_ids if p not in set(hechos)]
    d = ESP["logs"]
    os.makedirs(d, exist_ok=True)
    open(f"{d}/missing_ids.txt", "w").write("\n".join(falta) + ("\n" if falta else ""))
    if len(hechos) == len(cohorte_ids):
        json.dump({"ts": time.strftime("%F %T"), "n": len(hechos),
                   "modelo": g["ganador"], "schema": SCHEMA}, open(f"{d}/DONE", "w"), indent=1)
        log(f"ETAPA COMPLETA: {len(hechos)}/{len(cohorte_ids)} -> sentinela de etapa escrita")
    else:
        if os.path.exists(f"{d}/DONE"):
            os.remove(f"{d}/DONE")
        log(f"etapa INCOMPLETA: {len(hechos)}/{len(cohorte_ids)} "
            f"(faltan {len(falta)}, ver logs/missing_ids.txt) — NO se marca DONE")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--timeout", type=int, default=600, help="s por paciente")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default="", choices=["", "nnunet", "swinunetr", "segresnet"],
                    help="fuerza el modelo en vez de leerlo de bakeoff/ganador.json")
    ap.add_argument("--out", default="", help="raiz de salida (por defecto la del espacio)")
    ap.add_argument("--space", default="nativo", choices=list(ESPACIOS),
                    help="espacio de la inferencia (nativo | sri24)")
    a = ap.parse_args()

    ESP = ESPACIOS[a.space]
    OUT = ESP["out"]
    log(f"espacio = {a.space}  (entrada {os.path.relpath(ESP['canal']('<ID>', 0), ROOT)})")
    if a.space == "sri24":
        if a.model and a.model != "nnunet":
            sys.exit(f"--space sri24 exige --model nnunet (pedido '{a.model}'): el "
                     f"contraste de anatomia no puede cambiar modelo y espacio a la "
                     f"vez.")
        if not a.model:
            log("--space sri24 sin --model: se fija 'nnunet' (decision de produccion "
                "2026-09-11). ganador.json NO se modifica.")
            a.model = "nnunet"

    g = json.load(open(f"{ROOT}/bakeoff/ganador.json"))
    if not g.get("ganador"):
        sys.exit(f"PARADA de la FASE 1c: {g.get('motivo')}. No hay ganador: no se segmenta nada.")

    if a.model and a.model != g["ganador"]:
        log(f"OVERRIDE de modelo: ganador.json dice '{g['ganador']}', se usa '{a.model}'")
        g = dict(g)
        g["ganador"] = a.model
        g["dsc_ET_A"] = g.get("ranking", {}).get(a.model, g["dsc_ET_A"])
        g["motivo"] = (f"override de produccion: {a.model} por trazabilidad de pesos "
                       f"(bake-off: {json.load(open(f'{ROOT}/bakeoff/ganador.json'))['ganador']})")

    if a.out:
        OUT = a.out.rstrip("/")
        log(f"OVERRIDE de salida: {OUT}")
    os.makedirs(OUT, exist_ok=True)

    modelo = g["ganador"]
    log(f"modelo = {modelo} (DSC ET vs experta en pierna A = {g['dsc_ET_A']:.4f}; "
        f"techo humano {g['techo_humano']})")
    log(f"salida = {OUT}")

    COH = cohorte()
    ids = [l.strip() for l in open(a.ids) if l.strip()] if a.ids else list(COH)
    desconocidos = [p for p in ids if p not in set(COH)]
    assert not desconocidos, f"IDs fuera de la cohorte: {desconocidos[:5]}"
    if not a.force:
        ids = [p for p in ids if not sentinela_valida(p, g)]
    if a.limit:
        ids = ids[:a.limit]
    log(f"a procesar: {len(ids)}")

    malos = [(p, e) for p in ids for e in [assert_entrada(p)] if e]
    if malos:
        for p, e in malos: log(f"  ABORTA ITEM {p}: {e}")
        ids = [p for p in ids if p not in {x[0] for x in malos}]

    if not ids:
        log("nada que hacer"); qc(COH); cierra_etapa(COH, g); sys.exit(0)
    t0 = time.time()
    if modelo == "nnunet":
        folds = str(g.get("mejor_fold", {}).get("fold", "0 1 2 3 4")) if g.get("mejor_fold") else "0 1 2 3 4"
        corre_nnunet(ids, folds, a.timeout, g)
    else:
        corre_monai(modelo, ids, a.timeout, g)
    log(f"{len(ids)} pacientes en {time.time()-t0:.0f}s")
    qc(COH)
    cierra_etapa(COH, g)
