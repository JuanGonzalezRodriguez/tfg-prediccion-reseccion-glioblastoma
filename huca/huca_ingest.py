#!/usr/bin/env python3
import argparse, csv, glob, json, os, sys, tempfile
from collections import defaultdict
import numpy as np

def env(k, d=""): return os.environ.get(k, d)
if env("COHORT_NAME") != "huca":
    sys.exit("huca_ingest.py exige huca.env cargado (COHORT_NAME=huca)")
ROOT_DCM = env("HUCA_DICOM"); CLIN = env("HUCA_CLINICAL"); PREF = env("HUCA_ID_PREFIX", "HUCA-")
COH = env("COHORT_ROOT"); TABLES = env("DIR_TABLES"); RAWDATA = env("DIR_RAWDATA")
STATE = env("STATE_DIR"); IDS_FILE = env("COHORT_IDS_FILE"); SPLITS = env("SPLITS")
TE_T1_MAX = float(env("TE_T1_MAX_MS", 30)); TE_LONG = float(env("TE_LONG_MS", 80))
TR_T2_MIN = float(env("TR_T2_MIN_MS", 2000))
TI_FL_MIN = float(env("TI_FLAIR_MIN_MS", 1800)); TI_FL_MAX = float(env("TI_FLAIR_MAX_MS", 2800))
MIN_SLICES = int(float(env("MIN_SLICES", 20)))
CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
CONFIRMADO = {"11": dict(T1=9, T1ce=21, T2=7, FLAIR=5), "16": dict(T1=9, T1ce=15, T2=7, FLAIR=5),
              "18": dict(T1=9, T1ce=15, T2=7, FLAIR=5), "23": dict(T1=9, T1ce=22, T2=7, FLAIR=5),
              "24": dict(T1=9, T1ce=15, T2=7, FLAIR=5), "36": dict(T1=8, T1ce=25, T2=7, FLAIR=5),
              "39": dict(T1=9, T1ce=22, T2=7, FLAIR=5)}


def pid_de(cid): return f"{PREF}{int(cid):03d}"


def lee_series(cid):
    import pydicom
    ser = defaultdict(lambda: {"files": []})
    for f in sorted(glob.glob(os.path.join(ROOT_DCM, "images", cid, "DICOM", "**", "*"), recursive=True)):
        if not os.path.isfile(f): continue
        d = pydicom.dcmread(f, stop_before_pixels=True)
        uid = d.get("SeriesInstanceUID")
        if uid is None: continue
        s = ser[uid]; s["files"].append(f)
        if len(s["files"]) > 1: continue
        g = lambda k: d.get(k, None)
        o = g("ImageOrientationPatient")
        n = np.cross(np.array(o[:3], float), np.array(o[3:], float)) if o else None
        s.update(cid=cid, SeriesNumber=int(g("SeriesNumber") or -1),
                 SequenceName=str(g("SequenceName") or ""), MRAcq=str(g("MRAcquisitionType") or ""),
                 TR=float(g("RepetitionTime")) if g("RepetitionTime") is not None else None,
                 TE=float(g("EchoTime")) if g("EchoTime") is not None else None,
                 TI=float(g("InversionTime")) if g("InversionTime") is not None else None,
                 ImageType="\\".join(g("ImageType") or []), SOP=str(getattr(g("SOPClassUID"), "name", g("SOPClassUID"))),
                 agente=int("ContrastBolusAgent" in d), Manufacturer=str(g("Manufacturer") or ""),
                 Model=str(g("ManufacturerModelName") or ""), Field=float(g("MagneticFieldStrength") or 0),
                 SliceThickness=float(g("SliceThickness") or 0),
                 plano=(None if n is None else {0: "sag", 1: "cor", 2: "axi"}[int(np.argmax(np.abs(n)))]))
    return list(ser.values())


def descarte(s):
    it = s["ImageType"].upper()
    if "DERIVED" in it or "SECONDARY" in it: return "ImageType DERIVED/SECONDARY"
    for k in ("DIFFUSION", "PERFUSION", "FMRI", "SWI", "MNIP"):
        if k in it: return f"ImageType {k}"
    if s["SOP"] != "MR Image Storage": return f"SOP {s['SOP']}"
    if len(s["files"]) < MIN_SLICES: return f"<{MIN_SLICES} cortes"
    if "swi" in s["SequenceName"].lower(): return "SWI"
    if s["TE"] is None or s["TR"] is None: return "sin TR/TE"
    return None


def canal_de(s):
    te, tr, ti, ag = s["TE"], s["TR"], s["TI"], s["agente"]
    if te <= TE_T1_MAX and s["MRAcq"] == "3D" and ti is not None and 800 <= ti <= 1300 and ag:
        return "T1ce"
    if te <= TE_T1_MAX and ti is not None and ti < TI_FL_MIN and not ag:
        return "T1"
    if te >= TE_LONG and ti is not None and TI_FL_MIN <= ti <= TI_FL_MAX and not ag:
        return "FLAIR"
    if te >= TE_LONG and tr >= TR_T2_MIN and ti is None and not ag:
        return "T2"
    return None


def cmd_identify(_):
    clin = {r["id"]: r for r in csv.DictReader(open(CLIN))}
    assert set(clin) == set(CONFIRMADO), f"clinical_data ≠ mapeo confirmado: {set(clin) ^ set(CONFIRMADO)}"
    os.makedirs(TABLES, exist_ok=True)
    inv, asig, malos = [], [], []
    for cid in sorted(clin, key=int):
        series = lee_series(cid)
        cand = defaultdict(list)
        for s in series:
            s["descarte"] = descarte(s) or ""
            s["canal"] = "" if s["descarte"] else (canal_de(s) or "")
            inv.append({k: v for k, v in s.items() if k != "files"} | {"n": len(s["files"])})
            if s["canal"]: cand[s["canal"]].append(s)
        for canal, _ in CH:
            c = cand.get(canal, [])
            if canal in ("T1", "T2") and len(c) > 1:
                c = [s for s in c if s["plano"] == "axi"]
            if len(c) != 1:
                malos.append(f"{cid} {canal}: {len(c)} candidatas {[s['SeriesNumber'] for s in c]}"); continue
            s = c[0]
            ok = s["SeriesNumber"] == CONFIRMADO[cid][canal]
            if not ok:
                malos.append(f"{cid} {canal}: regla→s{s['SeriesNumber']} ≠ confirmado s{CONFIRMADO[cid][canal]}")
            if s["Manufacturer"].upper() != "SIEMENS" or s["Field"] < float(env("FIELD_MIN", 2.85)):
                malos.append(f"{cid} {canal}: {s['Manufacturer']} {s['Field']} T fuera de criterio")
            asig.append(dict(ID=pid_de(cid), id_clinico=cid, canal=canal, SeriesNumber=s["SeriesNumber"],
                             SequenceName=s["SequenceName"], MRAcq=s["MRAcq"], plano=s["plano"],
                             TR=s["TR"], TE=s["TE"], TI=s["TI"] if s["TI"] is not None else "",
                             agente_contraste=s["agente"], SliceThickness=s["SliceThickness"],
                             n_ficheros=len(s["files"]), confirmado_usuario=int(ok),
                             ficheros=json.dumps(sorted(s["files"]))))
    if malos:
        for m in malos: print("", m)
        sys.exit("identificación HUCA: discrepancias o cuarentena; no se escribe nada")
    escribe(os.path.join(TABLES, "dicom_inventario.csv"), inv)
    escribe(os.path.join(TABLES, "sequence_assignment.csv"), asig)
    cohorte = []
    for cid in sorted(clin, key=int):
        r = clin[cid]
        g = {"yes": ("Y", 1), "no": ("N", 0)}[r["gtr_gt_90"].strip().lower()]
        sx = {"female": "F", "male": "M"}[r["sex"].strip().lower()]
        cohorte.append(dict(ID=pid_de(cid), id_clinico=cid, GTR_over90percent=g[0], gtr_binary=g[1],
                            Age_at_scan_years=float(r["age"]), Gender=sx, scanner=r["scanner"],
                            resection_details=r["resection_details"], seq_confidence="CONFIRMADA_USUARIO"))
    escribe(os.path.join(TABLES, "cohort_final.csv"), cohorte)
    ids = [r["ID"] for r in cohorte]
    open(IDS_FILE, "w").write("\n".join(ids) + "\n")
    json.dump({"nota": "HUCA: validación externa, sin CV; fold -1 = test externo",
               "folds": {"fold_-1": {"test": ids}}}, open(SPLITS, "w"), indent=1)
    print(f"[identify] {len(ids)} pacientes, 4 canales cada uno, 28/28 = mapeo confirmado")
    for r in cohorte:
        print(f"  {r['ID']} (id {r['id_clinico']}): GTR={r['GTR_over90percent']} edad={r['Age_at_scan_years']:.0f} sexo={r['Gender']}")


def escribe(path, filas):
    cols = list(dict.fromkeys(k for f in filas for k in f))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(filas)
    os.replace(tmp, path)


def copia_normalizada(ficheros, td):
    """Copias TEMPORALES de los cortes de UNA serie con StudyDate/StudyTime/SeriesTime"""
    import pydicom
    ds = [pydicom.dcmread(f) for f in ficheros]
    fechas = sorted({str(d.get("StudyDate", "")) for d in ds})
    horas = sorted(str(d.get("StudyTime", "")) for d in ds)
    for i, d in enumerate(ds):
        d.StudyDate = fechas[0]; d.StudyTime = horas[0]; d.SeriesTime = horas[0]
        d.save_as(os.path.join(td, f"{i:05d}.dcm"))
    return f"Study/SeriesTime {len(set(horas))} valores→1 ({horas[0]}..{horas[-1]})"


def cmd_convert(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import preproc as P   # la MISMA conversión que UPENN
    asig = list(csv.DictReader(open(os.path.join(TABLES, "sequence_assignment.csv"))))
    por = defaultdict(dict)
    for r in asig: por[r["ID"]][r["canal"]] = r
    fallos = 0
    for pid in [l.strip() for l in open(IDS_FILE) if l.strip()]:
        out = os.path.join(RAWDATA, pid); sent = os.path.join(STATE, "convert", f"{pid}.DONE")
        hechos = [os.path.exists(os.path.join(out, f"{pid}_{c}.nii.gz")) for _, c in CH]
        if all(hechos) and os.path.exists(sent) and not a.force:
            print(f"  [convert] {pid}: ya hecho"); continue
        avisos, reparados, errores = [], [], []
        for canal, c in CH:
            r = por[pid][canal]; dst = os.path.join(out, f"{pid}_{c}.nii.gz")
            if os.path.exists(dst) and not a.force: continue
            with tempfile.TemporaryDirectory() as td:   # SOLO la serie elegida
                normalizadas = copia_normalizada(json.loads(r["ficheros"]), td)
                avisos.append(f"{canal}:horas normalizadas {normalizadas}")
                try:
                    w = P._dcm2niix_series(td, r["SeriesNumber"], dst)
                    avisos += [f"{canal}:{x}" for x in w]
                    if any(("not equidistant" in x) or ("Interslice distance varies" in x)
                           or ("Missing images" in x) for x in w):
                        n_gap, nz0, nz1 = P._fix_slice_gaps(dst, td, r["SeriesNumber"])
                        if n_gap: reparados.append(f"{canal}:{n_gap}cortes_interpolados({nz0}->{nz1})")
                except Exception as e:
                    errores.append(f"{canal}: {e}")
        P.upsert_qc("qc_convert", dict(ID=pid, convert_warn="; ".join(avisos)[:500],
                                        convert_gapfix="; ".join(reparados)[:200],
                                        convert_err="; ".join(errores)[:500]))
        import nibabel as nib
        for canal, c in CH:
            f = os.path.join(out, f"{pid}_{c}.nii.gz")
            if not os.path.exists(f): continue
            n_esp = int(por[pid][canal]["n_ficheros"]); sh = nib.load(f).shape
            if len(sh) != 3 or n_esp not in sh:
                errores.append(f"{canal}: shape {sh} no apila los {n_esp} cortes de la serie")
                os.remove(f)
        if errores or not all(os.path.exists(os.path.join(out, f"{pid}_{c}.nii.gz")) for _, c in CH):
            fallos += 1; print(f"  [convert] FAIL {pid}: {errores}"); continue
        os.makedirs(os.path.dirname(sent), exist_ok=True)
        open(sent, "w").write("4 canales convertidos\n")
        print(f"  [convert] DONE {pid}" + (f" avisos={avisos}" if avisos else ""))
    return fallos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["identify", "convert"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit({"identify": cmd_identify, "convert": cmd_convert}[a.cmd](a) or 0)
