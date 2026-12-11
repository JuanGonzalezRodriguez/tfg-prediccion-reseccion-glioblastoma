#!/bin/bash
set -uo pipefail
ROOT=/media/ignis/GBM/Images/UPENN-GBM/gtr_cohort
LOG=$ROOT/seg_native/logs/seg_$(date +%Y%m%d_%H%M%S).log
mkdir -p "$ROOT/seg_native/logs"
[ -f "$ROOT/bakeoff/ganador.json" ] || { echo "falta bakeoff/ganador.json (FASE 1c)"; exit 2; }
GAN=$(python3 -c "import json;print(json.load(open('$ROOT/bakeoff/ganador.json')).get('ganador'))")
[ "$GAN" = "None" ] && { echo "PARADA de la FASE 1c: sin ganador, no se segmenta"; exit 3; }

EFF="$GAN"
prev=""
for arg in "$@"; do
  [ "$prev" = "--model" ] && EFF="$arg"
  case "$arg" in --model=*) EFF="${arg#--model=}" ;; esac
  prev="$arg"
done

PY=$ROOT/.venv_monai/bin/python
[ "$EFF" = "nnunet" ] && PY=$ROOT/.venv_nnunet/bin/python
if [ "$EFF" != "nnunet" ] && ! find "$ROOT" -path "$ROOT/.venv*" -prune -o \
     -iname "*${EFF}*" \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' \) -print 2>/dev/null | grep -q .; then
  echo "[$(date '+%F %T')] modelo '$EFF' sin pesos en disco. Pasa --model nnunet" | tee -a "$LOG"
  exit 4
fi
echo "[$(date '+%F %T')] bake-off=$GAN  efectivo=$EFF  python=$PY" | tee -a "$LOG"
"$PY" "$ROOT/seg_native/seg_native.py" "$@" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
TOT=$(( $(wc -l < "$ROOT/hucalike/tables/cohort_final.csv") - 1 ))
FALTAN=$(wc -l < "$ROOT/seg_native/logs/missing_ids.txt" 2>/dev/null || echo "$TOT")
echo "[$(date '+%F %T')] rc=$rc  completados=$(( TOT - FALTAN ))/$TOT  etapa_DONE=$([ -f "$ROOT/seg_native/logs/DONE" ] && echo si || echo no)" | tee -a "$LOG"
exit $rc
