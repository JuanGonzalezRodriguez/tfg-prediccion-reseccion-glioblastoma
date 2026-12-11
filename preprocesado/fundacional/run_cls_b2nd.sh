#!/usr/bin/env bash
set -u
GTR_DATA=${GTR_DATA:?define GTR_DATA}
GTR_ROOT=${GTR_ROOT:-$GTR_DATA/PROYECTO_GTR}
FM="$GTR_ROOT/02_foundation_model/preprocessing"
IMG=${FM_IMG:-petermcgor/nnssl-classification}
MANIFEST="$GTR_DATA/hucalike/tables/cls_manifest.csv"
OUT=""; IDS=""
MODS="t1ce flair t1 t2"; CROP="160 192 160"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift ;;
    --ids) IDS="$2"; shift ;;
    --manifest) MANIFEST="$2"; shift ;;
    *) echo "[run_cls_b2nd] argumento desconocido: $1"; exit 2 ;;
  esac; shift
done
[ -n "$OUT" ] || { echo "[run_cls_b2nd] falta --out"; exit 2; }
mkdir -p "$OUT/nnUNetResEncUNetLPlans_3d_fullres" "$OUT/masks160" "$OUT/identidad"

SUB="$OUT/.manifest_lote_$$.csv"
python3 - "$MANIFEST" "$IDS" "$SUB" <<'PY' || exit 2
import csv, sys
man, ids, out = sys.argv[1:4]
want = {l.strip() for l in open(ids) if l.strip()} if ids else None
rows = [r for r in csv.DictReader(open(man))
        if r["cls_ready"] == "1" and (want is None or r["ID"] in want)]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["ID"])
    w.writeheader(); w.writerows(rows)
print(f"[run_cls_b2nd] lote: {len(rows)} pacientes con cls_input verificado"
      + (f" (de {len(want)} pedidos)" if want is not None else ""))
PY
N=$(( $(wc -l < "$SUB") - 1 ))
if [ "$N" -le 0 ]; then rm -f "$SUB"; echo "[run_cls_b2nd] nada que hacer"; exit 0; fi

tail -n +2 "$SUB" | cut -d, -f1 | while read -r id; do
  rm -f "$OUT/nnUNetResEncUNetLPlans_3d_fullres/$id.b2nd" "$OUT/masks160/$id.npz" "$OUT/identidad/$id.ok"
done

docker run --rm -v "$GTR_DATA":"$GTR_DATA" -v "$GTR_ROOT":"$GTR_ROOT" -v "$OUT":"$OUT" \
  -e PYTHONPATH=/opt/SSL3D_classification -w /opt/SSL3D_classification "$IMG" bash -c "
  set -e
  python3 $FM/preprocess_driver.py --manifest $SUB --preproc-mode onemmiso --crop-center grid --zscore masked \
      --modalities $MODS --target-shape $CROP --out-root $OUT
  python3 $FM/make_mask160.py --cohort $SUB --out $OUT/masks160 --crop $CROP --crop-center grid
  python3 $FM/check_cls_identity.py --manifest $SUB --root $OUT --modalities $MODS --zscore masked \
      --out $OUT/identidad/identidad_lote.csv --marks $OUT/identidad
"
rc=$?
rm -f "$SUB"
exit $rc
