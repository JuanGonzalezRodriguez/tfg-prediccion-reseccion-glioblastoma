import csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anat_lib as A

ROOT, ET, MASK = A.ROOT, 4, "nnunet"
OUT = f"{ROOT}/features6/out/clinicas_{MASK}_n444.csv"

ids = sorted(r["ID"] for r in csv.DictReader(open(f"{ROOT}/hucalike/tables/cohort_final.csv")))
assert len(ids) == 444, len(ids)
filas, t0 = [], time.time()
for i, pid in enumerate(ids, 1):
    m, im = A.carga(A.ruta_mascara(pid, MASK))
    z = im.header.get_zooms()[:3]
    et = m == ET
    lado, mf = A.lado_del_tumor(et, im)
    filas.append({"ID": pid, "mask_source": MASK, "et_present": bool(et.any()),
                  "vol_ET_ml": round(A.vol_ml(et, z), 3), "vol_WT_ml": round(A.vol_ml(m > 0, z), 3),
                  "tumor_side": lado, "minor_fraction": round(mf, 4) if mf == mf else float("nan")})
    if i % 50 == 0 or i == len(ids):
        print(f"  [{i}/{len(ids)}] {time.time()-t0:.0f}s", flush=True)
tmp = OUT + ".tmp"
with open(tmp, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
os.replace(tmp, OUT)
json.dump({"ts": time.strftime("%F %T"), "n": len(filas), "mask_source": MASK,
           "con_ET": sum(f["et_present"] for f in filas)}, open(OUT + ".DONE", "w"), indent=1)
print(f"-> {OUT} ({len(filas)} filas, {sum(f['et_present'] for f in filas)} con ET)")
