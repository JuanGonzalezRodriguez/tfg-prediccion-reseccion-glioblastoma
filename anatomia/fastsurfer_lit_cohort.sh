#!/usr/bin/env bash
set -uo pipefail
ROOT=${GTR_DATA:?define GTR_DATA}
BASE="$ROOT/fastsurfer_lit"
IDS_ARG=""; CIERRE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ids)  IDS_ARG="$2"; shift 2 ;;
    --cierre) CIERRE=1; shift ;;
    --raiz) BASE="$2"; shift 2 ;;
    *) echo "opcion desconocida: $1"; exit 2 ;;
  esac
done
IMG=deepmi/fastsurfer:latest
OUT="$BASE/output"; MASKS="$BASE/mascaras"; LOGDIR="$BASE/logs"; PESOS="$ROOT/fastsurfer_lit/pesos_lit"
INPUT_ROOT="$ROOT/hucalike/derivatives/fastsurfer_input"
SEG_REL="mri/aparc.DKTatlas+aseg.deep.withCC.mgz"
PY="${LIT_PY:-$ROOT/.venv_nnunet/bin/python}"
DUSER="${LIT_DOCKER_USER:-0:0}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TIMEOUT_S="${FS_TIMEOUT_S:-5400}"
DISK_MIN_GB=100
EXCLUIDOS="${FS_LIT_EXCLUIDOS:-$ROOT/features6/excluidos_fastsurfer_lit.txt}"
[[ -f "$EXCLUIDOS" ]] || { echo "falta $EXCLUIDOS (excluidos declarados del brazo LIT)"; exit 2; }
mkdir -p "$OUT" "$MASKS" "$LOGDIR" "$PESOS"
RUN_LOG="$LOGDIR/cohort_run.log"
log(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"; }
es_excluido(){ grep -vE '^\s*(#|$)' "$EXCLUIDOS" | grep -qxF "$1"; }

if [[ -n "$IDS_ARG" ]]; then IFS=',' read -r -a IDS <<< "$IDS_ARG"
else mapfile -t IDS < <(tail -n +2 "$ROOT/hucalike/tables/cohort_final.csv" | cut -d, -f1); fi
TOTAL=${#IDS[@]}; n=0; hechos=0; fallos=0; saltados=0; excluidos=0

CNAME=""
limpia(){ [[ -n "$CNAME" ]] && docker kill "$CNAME" >/dev/null 2>&1; exit 143; }
trap limpia TERM INT HUP

for ID in "${IDS[@]}"; do
  n=$((n+1)); seg="$OUT/$ID/$SEG_REL"; sello="$OUT/$ID/.DONE"
  if es_excluido "$ID"; then excluidos=$((excluidos+1)); log "[$n/$TOTAL] EXCL $ID"; continue; fi
  if [[ -f "$sello" && -f "$seg" ]]; then saltados=$((saltados+1)); log "[$n/$TOTAL] SKIP $ID"; continue; fi
  if (( CIERRE )); then fallos=$((fallos+1)); log "[$n/$TOTAL] FALTA $ID (ni producto ni exclusión)"; continue; fi
  avail=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc '0-9')
  if (( avail < DISK_MIN_GB )); then log "ABORT: quedan ${avail}GB"; break; fi

  mask="$MASKS/$ID.nii.gz"
  if ! "$PY" "$REPO/00_pipeline/tools/lit_prepara_mascara.py" \
        "$ROOT/hucalike/seg/$ID/mask.nii.gz" "$INPUT_ROOT/$ID/T1_n4.nii.gz" "$mask" >>"$RUN_LOG" 2>&1; then
    fallos=$((fallos+1)); log "[$n/$TOTAL] FALLO máscara $ID"; continue
  fi
  log "[$n/$TOTAL] START $ID"
  docker run --rm --user "$DUSER" -v "$OUT":/o alpine:latest rm -rf "/o/$ID" >/dev/null 2>&1
  t0=$(date +%s); CNAME="fslit_${ID}_$$"
  docker run --rm --name "$CNAME" --gpus all --user "$DUSER" \
      -v "$INPUT_ROOT/$ID":/input:ro -v "$mask":/lesion.nii.gz:ro \
      -v "$OUT":/output -v "$PESOS":/xdg/LIT/weights -e XDG_DATA_HOME=/xdg \
      "$IMG" --t1 /input/T1_n4.nii.gz --lesion_mask /lesion.nii.gz --sid "$ID" --sd /output \
      --seg_only --keepgeom --device cuda --no_cereb --no_hypothal --allow_root \
      >>"$LOGDIR/docker_$ID.log" 2>&1 &
  dpid=$!
  ( sleep "$TIMEOUT_S"; docker kill "$CNAME" >/dev/null 2>&1 ) & wpid=$!
  wait "$dpid"; rc=$?
  if kill -0 "$wpid" 2>/dev/null; then pkill -P "$wpid" 2>/dev/null; kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  else rc=124; fi
  CNAME=""; dt=$(( $(date +%s) - t0 ))
  if [[ $rc -eq 0 && -f "$seg" ]] && "$PY" - "$seg" <<'PY'
import sys, nibabel as nib, numpy as np
sys.exit(0 if {251, 252, 253, 254, 255} <= set(np.unique(np.asarray(nib.load(sys.argv[1]).dataobj)).astype(int).tolist()) else 1)
PY
  then
    docker run --rm --user "$DUSER" -v "$OUT":/o alpine:latest sh -c "echo 'rc=0 s=$dt' > /o/$ID/.DONE" >/dev/null 2>&1
    hechos=$((hechos+1)); log "[$n/$TOTAL] DONE $ID ${dt}s"
  else
    fallos=$((fallos+1)); log "[$n/$TOTAL] FALLO $ID rc=$rc ${dt}s (ver $LOGDIR/docker_$ID.log)"
  fi
done
log "RESUMEN hechos=$hechos saltados=$saltados excluidos=$excluidos fallos=$fallos de $TOTAL"
if [[ -z "$IDS_ARG" && $fallos -eq 0 && $((hechos+saltados+excluidos)) -eq $TOTAL ]]; then
  date '+%F %T' > "$LOGDIR/DONE"
fi
[[ $fallos -eq 0 ]]
