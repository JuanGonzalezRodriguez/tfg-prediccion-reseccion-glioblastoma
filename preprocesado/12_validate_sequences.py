#!/usr/bin/env python3
import os, sys, json, csv, argparse, collections

RAWDATA   = os.environ.get("DIR_RAWDATA")
TABLES    = os.environ.get("DIR_TABLES")
MANIFEST  = os.environ.get("MANIFEST")
STATE_DIR = os.environ.get("STATE_DIR")
VALIDATE_SAMPLE = int(float(os.environ.get("VALIDATE_SAMPLE", 40)))
STAGE = "12_validate_sequences"
CH = [("T1", "0000"), ("T1ce", "0001"), ("T2", "0002"), ("FLAIR", "0003")]
REF_COL = {"T1": "t1_path", "T1ce": "t1ce_path", "T2": "t2_path", "FLAIR": "flair_path"}


def nmi(a, b, bins=32):
    """Información mutua normalizada entre dos volúmenes ya en el mismo grid."""
    import numpy as np
    from sklearn.metrics import normalized_mutual_info_score
    a = np.asarray(a).ravel(); b = np.asarray(b).ravel()
    m = (a > 0) | (b > 0)
    a, b = a[m], b[m]
    if a.size < 100:
        return 0.0
    # submuestreo para velocidad
    if a.size > 200000:
        idx = np.random.RandomState(0).choice(a.size, 200000, replace=False)
        a, b = a[idx], b[idx]
    da = np.clip((a / (a.max() + 1e-9) * (bins - 1)).astype(int), 0, bins - 1)
    db = np.clip((b / (b.max() + 1e-9) * (bins - 1)).astype(int), 0, bins - 1)
    return float(normalized_mutual_info_score(da, db))


def register_and_resample(old_t1, new_paths):
    """Registra new T1 -> old T1 (rígido) y remuestrea las 4 nuevas al grid antiguo."""
    import SimpleITK as sitk
    fixed = sitk.ReadImage(old_t1, sitk.sitkFloat32)
    moving = sitk.ReadImage(new_paths["T1"], sitk.sitkFloat32)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.10, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 200)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2])   # resolución reducida (rápido)
    R.SetSmoothingSigmasPerLevel([2, 1])
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R.SetInitialTransform(init, inPlace=False)
    T = R.Execute(fixed, moving)
    out = {}
    for canal, _ in CH:
        mv = sitk.ReadImage(new_paths[canal], sitk.sitkFloat32)
        res = sitk.Resample(mv, fixed, T, sitk.sitkLinear, 0.0)
        out[canal] = sitk.GetArrayFromImage(res)
    return out, fixed


def load_old(paths):
    import SimpleITK as sitk
    return {c: sitk.GetArrayFromImage(sitk.ReadImage(p, sitk.sitkFloat32)) for c, p in paths.items()}


def validate_patient(pid, ref_paths):
    """Devuelve dict con matriz NMI, diagonal_domina, per-canal correcto."""
    new_paths = {c: os.path.join(RAWDATA, pid, f"{pid}_{ch}.nii.gz") for c, ch in CH}
    for c in new_paths:
        if not os.path.exists(new_paths[c]):
            return None, f"falta canal nuevo {c}"
    for c in ref_paths:
        if not os.path.exists(ref_paths[c]):
            return None, f"falta referencia {c}"
    new_res, _ = register_and_resample(ref_paths["T1"], new_paths)
    old = load_old(ref_paths)
    canales = [c for c, _ in CH]
    M = [[nmi(new_res[cn], old[co]) for co in canales] for cn in canales]   # fila=nueva, col=antigua
    per_ok = {}
    for i, cn in enumerate(canales):
        j = max(range(4), key=lambda k: M[i][k])
        per_ok[cn] = (j == i)
    diag_domina = all(per_ok.values())
    BLOCK = {"T1": [0, 1], "T1ce": [0, 1], "T2": [2], "FLAIR": [3]}
    family_ok = {}
    for i, cn in enumerate(canales):
        j = max(range(4), key=lambda k: M[i][k])
        family_ok[cn] = j in BLOCK[cn]
    family_domina = all(family_ok.values())
    EPS = 0.01
    resolvable = (abs(M[0][0] - M[0][1]) > EPS) or (abs(M[1][0] - M[1][1]) > EPS)
    if not resolvable:
        t1_order = "indeterminado (ref T1≈T1ce: empate NMI)"
    elif per_ok["T1"] and per_ok["T1ce"]:
        t1_order = "correcto"
    else:
        t1_order = "DISCREPANTE"
    return dict(matrix=M, canales=canales, diagonal_domina=diag_domina,
                family_domina=family_domina, per_ok=per_ok, family_ok=family_ok,
                t1_order=t1_order), None


def stratified_sample(rows_by_id, conf_of, manu_of, n):
    """Muestra ~n IDs estratificada por (confianza, fabricante), round-robin."""
    strata = collections.defaultdict(list)
    for pid in rows_by_id:
        strata[(conf_of.get(pid, "?"), manu_of.get(pid, "?"))].append(pid)
    for k in strata: strata[k].sort()
    picked, keys = [], sorted(strata)
    i = 0
    while len(picked) < n and any(strata[k] for k in keys):
        k = keys[i % len(keys)]
        if strata[k]:
            picked.append(strata[k].pop(0))
        i += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    man = {r["ID"]: r for r in csv.DictReader(open(MANIFEST))}
    assign_path = os.path.join(TABLES, "sequence_assignment.csv")
    if not os.path.exists(assign_path):
        print(f"[{STAGE}] falta {assign_path} (ejecuta 11 primero)"); return 0
    arows = list(csv.DictReader(open(assign_path)))
    conf_of = {r["ID"]: r["confianza"] for r in arows}   # una confianza/paciente
    assigned = sorted(conf_of)   # sólo NO-cuarentena

    # fabricante del T1 elegido (de acquisition_metadata.csv)
    manu_of = {}
    ameta = os.path.join(TABLES, "acquisition_metadata.csv")
    if os.path.exists(ameta):
        chosen_t1 = {r["ID"]: r["serie_elegida"] for r in arows if r["canal"] == "T1"}
        by = {(r["ID"], r["series_file"]): r.get("ManufacturersModelName", "") for r in csv.DictReader(open(ameta))}
        for pid, sf in chosen_t1.items():
            manu_of[pid] = by.get((pid, sf), "?")

    if args.full:
        sel = assigned
    elif args.limit > 0:
        sel = assigned[:args.limit]
    else:
        sel = stratified_sample({i: 1 for i in assigned}, conf_of, manu_of, VALIDATE_SAMPLE)

    sent_dir = os.path.join(STATE_DIR, STAGE)
    if not args.dry_run:
        os.makedirs(sent_dir, exist_ok=True); os.makedirs(TABLES, exist_ok=True)
    if not args.force:
        sel = [i for i in sel if not os.path.exists(os.path.join(sent_dir, f"{i}.DONE"))]

    if args.dry_run:
        print(f"[{STAGE}] (dry-run) validaría {len(sel)} pacientes "
              f"(muestra={'FULL' if args.full else (args.limit or VALIDATE_SAMPLE)}); "
              f"registro rígido SimpleITK + matriz NMI 4x4")
        return 0

    val_path = os.path.join(TABLES, "sequence_validation.csv")
    prev = {r["ID"]: r for r in csv.DictReader(open(val_path))} if os.path.exists(val_path) else {}

    results = []
    for k, pid in enumerate(sel, 1):
        ref = {c: os.path.join(os.path.dirname(MANIFEST), man[pid][REF_COL[c]])
               if not os.path.isabs(man[pid][REF_COL[c]]) else man[pid][REF_COL[c]] for c in REF_COL}
        try:
            res, err = validate_patient(pid, ref)
        except Exception as e:
            res, err = None, f"error registro/NMI: {e}"
        if err:
            print(f"  [{k}/{len(sel)}] {pid}: FALLO ({err})", flush=True)
            prev[pid] = dict(ID=pid, confianza_asignada=conf_of.get(pid, "?"),
                             fabricante=manu_of.get(pid, "?"), family_domina="ERROR",
                             diagonal_domina="ERROR", t1_order="", per_canal_ok="",
                             nmi_matrix="", nota=err)
            open(os.path.join(sent_dir, f"{pid}.DONE"), "w").write("error\n")
            continue
        fam, ok = res["family_domina"], res["diagonal_domina"]
        print(f"  [{k}/{len(sel)}] {pid}: familia_ok={fam}  orden_T1/T1ce={res['t1_order']}  "
              f"(diag_estricta={ok})", flush=True)
        prev[pid] = dict(ID=pid, confianza_asignada=conf_of.get(pid, "?"),
                         fabricante=manu_of.get(pid, "?"),
                         family_domina=str(fam), diagonal_domina=str(ok),
                         t1_order=res["t1_order"],
                         per_canal_ok=";".join(f"{c}={res['family_ok'][c]}" for c in res["canales"]),
                         nmi_matrix=json.dumps([[round(x, 4) for x in row] for row in res["matrix"]]),
                         nota="")
        results.append((pid, fam))
        open(os.path.join(sent_dir, f"{pid}.DONE"), "w").write(f"family={fam};strict={ok}\n")

    # escritura atómica
    cols = ["ID", "confianza_asignada", "fabricante", "family_domina",
            "diagonal_domina", "t1_order", "per_canal_ok", "nmi_matrix", "nota"]
    tmp = val_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for pid in sorted(prev):
            w.writerow({k: prev[pid].get(k, "") for k in cols})
    os.replace(tmp, val_path)

    # RESUMEN (por pantalla y en RESULTS)
    allrows = list(prev.values())
    done = [r for r in allrows if r.get("family_domina") in ("True", "False")]
    fam_ok = [r for r in done if r["family_domina"] == "True"]
    strict_ok = [r for r in done if r["diagonal_domina"] == "True"]
    print(f"\n[{STAGE}] ===== RESUMEN VALIDACIÓN =====")
    print(f"  validados: {len(done)}")
    print(f"  PRIMARIO  — acierto de FAMILIA (T1fam/T2/FLAIR bien colocados): "
          f"{len(fam_ok)}/{len(done)} ({100*len(fam_ok)/max(1,len(done)):.1f}%)")
    print(f"  secundario— diagonal ESTRICTA (incl. orden pre/post): "
          f"{len(strict_ok)}/{len(done)} ({100*len(strict_ok)/max(1,len(done)):.1f}%)")
    # orden T1/T1ce: cuántos resolubles por NMI
    ind = [r for r in done if str(r.get("t1_order", "")).startswith("indeterminado")]
    disc_ord = [r for r in done if r.get("t1_order") == "DISCREPANTE"]
    print(f"  orden T1/T1ce: indeterminable por NMI (ref T1≈T1ce) en {len(ind)}/{len(done)}; "
          f"DISCREPANTE en {len(disc_ord)} -> {[r['ID'] for r in disc_ord]}")
    print("  NOTA: T1 y T1ce (MPRAGE pre/post) son casi idénticas -> el NMI global no")
    print("        separa el orden; el acierto de FAMILIA es la métrica de identidad.")
    byc = collections.defaultdict(lambda: [0, 0])
    for r in done:
        byc[r["confianza_asignada"]][0] += (r["family_domina"] == "True"); byc[r["confianza_asignada"]][1] += 1
    print("  por CONFIANZA (familia; fija la política final):")
    for c in sorted(byc): print(f"    {c:8s}: {byc[c][0]}/{byc[c][1]}")
    # por fabricante
    bym = collections.defaultdict(lambda: [0, 0])
    for r in done:
        bym[r["fabricante"]][0] += (r["family_domina"] == "True"); bym[r["fabricante"]][1] += 1
    print("  por FABRICANTE (estima transferencia a HUCA):")
    for m in sorted(bym): print(f"    {m:16s}: {bym[m][0]}/{bym[m][1]}")
    print("  cohorte ~monofabricante (Siemens): el desglose por fabricante NO")
    print("     valida transferencia a un HUCA multi-vendor (GE/Philips).")
    disc = [r["ID"] for r in done if r["family_domina"] == "False"]
    print(f"  discrepancias de FAMILIA ({len(disc)}): {disc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
