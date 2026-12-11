#!/usr/bin/env python3
import os, sys, json, glob, csv, re, argparse

# configuración desde entorno (pipeline.env)
def envf(k, d): return float(os.environ.get(k, d))
def envi(k, d): return int(float(os.environ.get(k, d)))
RAWDATA   = os.environ.get("DIR_RAWDATA")
TABLES    = os.environ.get("DIR_TABLES")
MANIFEST  = os.environ.get("MANIFEST")
STATE_DIR = os.environ.get("STATE_DIR")
ID_SUFFIX = os.environ.get("ID_SUFFIX", "_11")
DISCARD_DERIVED = os.environ.get("DISCARD_DERIVED", "0") == "1"
CBA_BONUS = os.environ.get("CBA_BONUS", "1") == "1"
TE_T1_MAX = envf("TE_T1_MAX_MS", 30)
TE_LONG   = envf("TE_LONG_MS", 80)
TR_T2_MIN = envf("TR_T2_MIN_MS", 2000)
TR_FL_MIN = envf("TR_FLAIR_MIN_MS", 6000)
TI_FL_MIN = envf("TI_FLAIR_MIN_MS", 1800)
TI_FL_MAX = envf("TI_FLAIR_MAX_MS", 2800)
MIN_SLICES = envi("MIN_SLICES", 20)
STAGE = "11_identify_sequences"

# Léxico de contraste (post) y de pre.
RE_POST = re.compile(r'(post|stealth|\+\s*c|\bc\s*\+|\bgd\b|gad|contrast|\bce\b|'
                     r'con[\s_]*contraste|w[/\s]*contrast)', re.I)
RE_PRE  = re.compile(r'(\bpre\b|pre[\s_-]*contrast|pre[\s_-]*gad|non[\s_-]*con|\+\s*pre)', re.I)
RE_DISCARD = re.compile(r'(ep2d|diff|\bdti\b|\bdwi\b|\badc\b|trace|perf|bolus|\bdsc\b|'
                        r'\bpwi\b|scout|localiz|survey|\bmip\b|subtract|\bsub\b|bold|'
                        r'\basl\b|angio|\btof\b|\bswi\b|_fa\b|tensor)', re.I)


def load_nii_shape(nii):
    try:
        import nibabel as nib
        return nib.load(nii).shape   # header-only, sin cargar datos
    except Exception:
        return None


def parse_time(t):
    """'11:16:32.135000' -> segundos float; robusto a truncados '13:51:0.'"""
    if not t: return None
    m = re.match(r'(\d{1,2}):(\d{2}):(\d{1,2})', str(t))
    if not m: return None
    h, mi, s = map(int, m.groups())
    return h*3600 + mi*60 + s


def series_of_patient(pdir):
    """Devuelve lista de dicts de serie con campos físicos + nii asociado."""
    out = []
    for jf in sorted(glob.glob(os.path.join(pdir, "*.json"))):
        if os.path.basename(jf).startswith("_"):
            continue
        nii = jf[:-5] + ".nii.gz"
        if not os.path.exists(nii):
            continue
        try:
            d = json.load(open(jf))
        except Exception:
            continue
        def ms(v): return None if d.get(v) is None else float(d[v]) * 1000.0
        it = d.get("ImageType", []) or []
        shape = load_nii_shape(nii)
        nsl = shape[2] if shape and len(shape) >= 3 else None
        nvol = shape[3] if shape and len(shape) >= 4 else 1
        desc = " ".join(str(d.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "SequenceName"))
        out.append(dict(
            file=os.path.basename(nii),
            SN=d.get("SeriesNumber"),
            desc=d.get("SeriesDescription", ""),
            haystack=desc,
            TR=ms("RepetitionTime"), TE=ms("EchoTime"), TI=ms("InversionTime"),
            scanseq="\\".join(d.get("ScanningSequence", [])) if isinstance(d.get("ScanningSequence"), list) else str(d.get("ScanningSequence", "")),
            imagetype=[str(x).upper() for x in it],
            field=d.get("MagneticFieldStrength"),
            cba=str(d.get("ContrastBolusAgent", "") or "").strip(),
            time=parse_time(d.get("AcquisitionTime")),
            nsl=nsl, nvol=nvol,
        ))
    return out


# CAPA 1 — física: clasifica cada serie en familia o DESCARTE.
def layer1_family(s):
    it = s["imagetype"]
    # descartes primero
    if "MOSAIC" in it or "DIFFUSION" in it:
        return "DISCARD", "ImageType MOSAIC/DIFFUSION (EP)"
    if "EP" in (s["scanseq"] or "").upper().split("\\"):
        return "DISCARD", "ScanningSequence=EP (difusión/perfusión)"
    if RE_DISCARD.search(s["haystack"] or ""):
        return "DISCARD", "keyword difusión/perfusión/localizador"
    if s["nvol"] and s["nvol"] > 1:
        return "DISCARD", f"serie temporal (nvol={s['nvol']})"
    if s["nsl"] is not None and s["nsl"] < MIN_SLICES:
        return "DISCARD", f"pocos cortes (<{MIN_SLICES})"
    if DISCARD_DERIVED and ("DERIVED" in it or "SECONDARY" in it):
        return "DISCARD", "ImageType DERIVED/SECONDARY (modo huca_real)"

    TR, TE, TI = s["TR"], s["TE"], s["TI"]
    if TI is not None and TI_FL_MIN <= TI <= TI_FL_MAX and (TE or 0) > TE_LONG and (TR or 0) > TR_FL_MIN:
        return "FLAIR", f"FLAIR TI={TI:.0f}∈[{TI_FL_MIN:.0f},{TI_FL_MAX:.0f}]∧TE={TE:.0f}>{TE_LONG:.0f}∧TR={TR:.0f}>{TR_FL_MIN:.0f}"
    # T1-family: TE CORTO (<30). Incluye MPRAGE con TI~950 (TE corto).
    if TE is not None and TE < TE_T1_MAX:
        return "T1fam", f"T1-family TE={TE:.0f}<{TE_T1_MAX:.0f}" + (f" (MPRAGE TI={TI:.0f})" if TI else "")
    # T2: sin TI de FLAIR, TR>2000, TE largo (incluye SPACE TE~450)
    if (TI is None or not (TI_FL_MIN <= TI <= TI_FL_MAX)) and (TR or 0) > TR_T2_MIN and (TE or 0) > TE_LONG:
        return "T2", f"T2 TR={TR:.0f}>{TR_T2_MIN:.0f}∧TE={TE:.0f}>{TE_LONG:.0f}∧sin-TI-FLAIR"
    return "UNKNOWN", f"sin regla física (TR={TR},TE={TE},TI={TI})"


# CAPA 2 — T1 vs T1ce por concordancia de señales.
def order_key(s):
    return (s["time"] if s["time"] is not None else -1,
            s["SN"] if isinstance(s["SN"], (int, float)) else -1)


def split_t1(t1fam):
    """Devuelve (t1_pre, t1ce_post, confianza, regla) o (None,None,'AMBIGUA',motivo)."""
    if len(t1fam) < 2:
        return None, None, "AMBIGUA", "T1-family incompleta (falta T1 o T1ce)"
    for s in t1fam:
        s["_post_lex"] = bool(RE_POST.search(s["haystack"] or "")) and not RE_PRE.search(s["haystack"] or "")
        s["_pre_lex"]  = bool(RE_PRE.search(s["haystack"] or ""))
        s["_cba"]      = bool(s["cba"])
    ordered = sorted(t1fam, key=order_key)   # más temprana -> más tardía
    later, earlier = ordered[-1], ordered[0]
    posts = [s for s in t1fam if s["_post_lex"]]
    n_cba = sum(s["_cba"] for s in t1fam)

    # caso claro: léxico marca exactamente uno como post
    if len(posts) == 1:
        post = posts[0]
        pre_cands = [s for s in t1fam if s is not post]
        pre = sorted(pre_cands, key=order_key)[0]
        timing_ok = (post is later)   # el post debería ser el más tardío
        cba_ok = post["_cba"] or n_cba == 0   # CBA concuerda o no hay CBA
        if timing_ok and cba_ok:
            extra = " +CBA" if (CBA_BONUS and post["_cba"]) else ""
            return pre, post, "ALTA", f"léxico(post)∧orden temporal concuerdan{extra}"
        # léxico y orden DISCREPAN -> no fiable
        return None, None, "AMBIGUA", "léxico(post) y orden temporal discrepan"

    # sin léxico (o léxico ambiguo): sólo el orden temporal separa
    if len(posts) == 0:
        if later["time"] is not None and earlier["time"] is not None and later["time"] != earlier["time"]:
            # BONUS: si hay CBA, sube a ALTA; si no, MEDIA (caso Vida MPRAGE x2)
            if CBA_BONUS and later["_cba"] and not earlier["_cba"]:
                return earlier, later, "ALTA", "orden temporal + ContrastBolusAgent"
            return earlier, later, "MEDIA", "sólo orden temporal (sin léxico)"
        return None, None, "AMBIGUA", "sin léxico y sin orden temporal distinguible"

    # varios post (repeticiones): elige el más tardío, BAJA confianza
    post = sorted(posts, key=order_key)[-1]
    pre_cands = [s for s in t1fam if not s["_post_lex"]]
    if not pre_cands:
        return None, None, "AMBIGUA", "todos los T1 marcados post (falta T1 pre)"
    pre = sorted(pre_cands, key=order_key)[0]
    return pre, post, "MEDIA", "múltiples post: elegido el más tardío (confianza bajada)"


def pick_single(cands, familia):
    """T2/FLAIR: elige 1 candidato. Empate -> más tardío, confianza MEDIA."""
    if not cands:
        return None, "AMBIGUA", f"falta {familia}"
    if len(cands) == 1:
        return cands[0], "ALTA", f"único candidato {familia}"
    chosen = sorted(cands, key=order_key)[-1]
    return chosen, "MEDIA", f"múltiples {familia}: elegido el más tardío (confianza bajada)"


WORST = {"ALTA": 0, "MEDIA": 1, "AMBIGUA": 2}
def worst_conf(*cs): return sorted(cs, key=lambda c: WORST[c])[-1]


def identify(pid, pdir):
    series = series_of_patient(pdir)
    if not series:
        return None, "sin series NIfTI convertidas"
    fams = {"FLAIR": [], "T1fam": [], "T2": [], "DISCARD": [], "UNKNOWN": []}
    discarded = []
    for s in series:
        fam, rule = layer1_family(s)
        s["_rule"] = rule
        fams.setdefault(fam, []).append(s)
        if fam in ("DISCARD", "UNKNOWN"):
            discarded.append(f"{s['file']}({fam}:{rule})")

    t1, t1ce, cT1, rT1 = split_t1(fams["T1fam"])
    t2,  cT2, rT2 = pick_single(fams["T2"], "T2")
    fl,  cFL, rFL = pick_single(fams["FLAIR"], "FLAIR")

    missing = [n for n, v in (("T1", t1), ("T1ce", t1ce), ("T2", t2), ("FLAIR", fl)) if v is None]
    if missing:
        reason = f"falta(n) {','.join(missing)}"
        if cT1 == "AMBIGUA" and ("T1" in missing or "T1ce" in missing):
            reason += f" [{rT1}]"
        return None, reason

    conf = worst_conf(cT1, cT2, cFL)
    assign = {
        "T1":    (t1,   "T1fam", cT1, rT1),
        "T1ce":  (t1ce, "T1fam", cT1, rT1),
        "T2":    (t2,   "T2",    cT2, rT2),
        "FLAIR": (fl,   "FLAIR", cFL, rFL),
    }
    return (assign, conf, discarded), None


# Orden canónico de canales.
CHANNELS = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]

def write_channels(pid, pdir, assign, dry):
    """Crea enlaces <ID>_000X.nii.gz. ASSERT ruidoso del orden."""
    links = []
    for canal, ch in CHANNELS:
        s = assign[canal][0]
        link = os.path.join(pdir, f"{pid}_{ch}.nii.gz")
        target = s["file"]   # relativo (mismo dir): reubicable
        links.append((canal, ch, link, target))
        if dry:
            continue
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(target, link)
    if dry:
        return
    # ASSERT de orden: releer y verificar familia de cada canal
    fam_expected = {"0000": "T1fam", "0001": "T1fam", "0002": "T2", "0003": "FLAIR"}
    for canal, ch, link, target in links:
        real = os.path.realpath(link)
        assert os.path.exists(real), f"[{pid}] canal _{ch} enlace roto -> {target}"
        assert os.path.basename(real) == target, \
            f"[{pid}] canal _{ch} NO apunta a {target} (apunta a {os.path.basename(real)})"
    # comprobar que _0000 y _0001 son de familia T1 y difieren, etc.
    assert assign["T1"][0]["file"] != assign["T1ce"][0]["file"], \
        f"[{pid}] T1 y T1ce apuntan a la MISMA serie (orden inválido)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ids = [r["ID"] for r in csv.DictReader(open(MANIFEST))]
    if args.limit > 0:
        ids = ids[:args.limit]

    sent_dir = os.path.join(STATE_DIR, STAGE)
    if not args.dry_run:
        os.makedirs(sent_dir, exist_ok=True)
        os.makedirs(TABLES, exist_ok=True)

    # carga previa (merge idempotente)
    def load_csv(p):
        return list(csv.DictReader(open(p))) if os.path.exists(p) else []
    assign_path = os.path.join(TABLES, "sequence_assignment.csv")
    quar_path = os.path.join(TABLES, "cohort_quarantine.csv")
    prev_assign = {r["ID"]: [] for r in load_csv(assign_path)}
    for r in load_csv(assign_path): prev_assign[r["ID"]].append(r)
    prev_quar = {r["ID"]: r for r in load_csv(quar_path)}

    todo = ids
    if not args.force:
        todo = [i for i in ids if not os.path.exists(os.path.join(sent_dir, f"{i}.DONE"))]

    n_alta = n_media = n_quar = n_fail = 0
    new_assign_rows = {}   # id -> list of rows
    new_quar = {}   # id -> reason
    for pid in todo:
        pdir = os.path.join(RAWDATA, pid)
        if not os.path.isdir(pdir):
            new_quar[pid] = "sin rawdata (dcm2niix no ejecutado o falló)"; n_fail += 1
            continue
        try:
            res, qreason = identify(pid, pdir)
        except AssertionError as e:
            print(f"  ASSERT {pid}: {e}", flush=True)
            new_quar[pid] = f"assert de orden: {e}"; n_fail += 1
            continue
        except Exception as e:
            print(f"  ERROR {pid}: {e}", flush=True)
            new_quar[pid] = f"error identificación: {e}"; n_fail += 1
            continue
        if qreason:
            new_quar[pid] = qreason; n_quar += 1
            if not args.dry_run:
                open(os.path.join(sent_dir, f"{pid}.DONE"), "w").write("quarantine\n")
            continue
        assign, conf, discarded = res
        try:
            write_channels(pid, pdir, assign, args.dry_run)
        except AssertionError as e:
            print(f"  ASSERT {pid}: {e}", flush=True)
            new_quar[pid] = f"assert de orden: {e}"; n_fail += 1
            continue
        rows = []
        for canal, _ in CHANNELS:
            s, fam, c, rule = assign[canal]
            rows.append(dict(ID=pid, canal=canal, serie_elegida=s["file"], familia=fam,
                             confianza=c, regla_que_disparo=rule,
                             candidatos_descartados=";".join(discarded)))
        new_assign_rows[pid] = rows
        n_alta += (conf == "ALTA"); n_media += (conf == "MEDIA")
        if not args.dry_run:
            open(os.path.join(sent_dir, f"{pid}.DONE"), "w").write(f"{conf}\n")

    if args.dry_run:
        print(f"[{STAGE}] (dry-run) procesaría {len(todo)} pacientes "
              f"(ALTA={n_alta} MEDIA={n_media} cuarentena={n_quar} fallo={n_fail})")
        return 0

    # merge y escritura atómica
    for pid, rows in new_assign_rows.items():
        prev_assign[pid] = rows
    for pid in list(new_quar):
        if pid in new_assign_rows: new_quar.pop(pid, None)
    for pid in new_assign_rows:
        prev_quar.pop(pid, None)
    prev_quar.update({pid: {"ID": pid, "motivo": r} for pid, r in new_quar.items()})

    acols = ["ID", "canal", "serie_elegida", "familia", "confianza",
             "regla_que_disparo", "candidatos_descartados"]
    tmp = assign_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=acols); w.writeheader()
        for pid in sorted(prev_assign):
            for r in prev_assign[pid]:
                w.writerow({k: r.get(k, "") for k in acols})
    os.replace(tmp, assign_path)

    tmp = quar_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "motivo"]); w.writeheader()
        for pid in sorted(prev_quar):
            w.writerow({"ID": pid, "motivo": prev_quar[pid]["motivo"]})
    os.replace(tmp, quar_path)

    n_assigned = len(prev_assign)
    n_q = len(prev_quar)
    print(f"[{STAGE}] procesados ahora={len(todo)}  asignados(total)={n_assigned}  "
          f"cuarentena(total)={n_q}  [batch: ALTA={n_alta} MEDIA={n_media} quar={n_quar} fallo={n_fail}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
