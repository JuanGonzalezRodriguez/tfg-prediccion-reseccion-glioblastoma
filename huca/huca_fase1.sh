#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config/huca.env"
export NNUNET_DEVICE=cpu
export NNUNET_CPU_THREADS="${NNUNET_CPU_THREADS:-$HUCA_CPU_THREADS}"
CORES="${HUCA_CORES:-40-63}"   # 24 núcleos para nnU-Net
L="$COHORT_ROOT/logs/fase1"; mkdir -p "$L"
ESTADO="$L/ESTADO"
st(){ echo "[$(date '+%F %T')] $*" | tee -a "$L/fase1.log" > "$ESTADO.tmp"; mv "$ESTADO.tmp" "$ESTADO"; }
paso(){ local n="$1"; shift; st "EN CURSO: $n"; local t=$SECONDS
        "$@" >> "$L/$n.log" 2>&1; local rc=$?
        echo "[$(date '+%F %T')] $n rc=$rc $((SECONDS-t))s" >> "$L/fase1.log"; return $rc; }
para(){ st "PARADA: $*"; exit 1; }
rm -f "$L/DONE"
st "INICIO (device=$NNUNET_DEVICE hilos=$NNUNET_CPU_THREADS núcleos=$CORES ref=$REF_CHANNEL reg=$SRI24_REG_SEQ)"

paso 1_seg_nativo taskset -c "$CORES" "$NNUNET_PY" "$HERE/tools/huca_seg.py" --space nativo \
  || para "nnU-Net nativo no completó los 7 (ver $L/1_seg_nativo.log)"

paso 2_sri24_input env SRI24_NPROC=7 "$PREPROC_PY" "$HERE/stages/sri24_input.py" --nproc 7 --png
rc2=$?
paso 2b_qc "$NNUNET_PY" "$HERE/tools/huca_qc.py" cobertura
paso 2c_qc "$NNUNET_PY" "$HERE/tools/huca_qc.py" sri24
"$NNUNET_PY" - "$COHORT_ROOT/results/qc/qc_sri24.csv" <<'PY' >> "$L/2c_qc.log" 2>&1 || para "QC del afín a SRI24 (ver results/qc/qc_sri24.csv)"
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
malos = [f"{x['ID']}={x['estado']} ({x.get('errores', '')})" for x in r if x["estado"] not in ("PASA", "REVISAR")]
print("estados:", {x["ID"]: (x["estado"], x.get("dice_brain")) for x in r})
if len(r) != 7 or malos:
    print("FALLA:", malos); sys.exit(1)
PY
(( rc2 == 0 )) || para "sri24_input rc=$rc2 (ver $L/2_sri24_input.log)"

paso 3_seg_sri24 taskset -c "$CORES" "$NNUNET_PY" "$HERE/tools/huca_seg.py" --space sri24 \
  || para "nnU-Net SRI24 no completó los 7 (ver $L/3_seg_sri24.log)"
paso 4_qc_seg "$NNUNET_PY" "$HERE/tools/huca_qc.py" seg || para "QC de segmentación"

TAB_PY="${TAB_PY:-$GTR_DATA/.venv_tabpfn/bin/python}"
SHIM="$L/shim_nibabel"; mkdir -p "$SHIM"
ln -sfn "$("$NNUNET_PY" -c 'import nibabel,os;print(os.path.dirname(nibabel.__file__))')" "$SHIM/nibabel"
paso 5_features_atlas env CUDA_VISIBLE_DEVICES="" PYTHONPATH="$SHIM" \
  taskset -c "$CORES" "$TAB_PY" "$HERE/tools/huca_features_atlas.py" \
  || para "features atlas / verificación de columnas (ver $L/5_features_atlas.log)"

date '+%F %T' > "$L/DONE"
st "FASE 1 COMPLETA: seg nativo+SRI24, sri24_input, QC y features atlas (huca/features/)"
