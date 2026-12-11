#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/config/huca.env"
CORES="${HUCA_CORES:-40-63}"; L="$COHORT_ROOT/logs/fase2"; mkdir -p "$L"
TAB_PY="${TAB_PY:-$GTR_DATA/.venv_tabpfn/bin/python}"; RAD_PY="${RAD_PY:-$GTR_DATA/.venv_radiomics/bin/python}"
SHIM="$L/shim_nibabel"; mkdir -p "$SHIM"
ln -sfn "$("$NNUNET_PY" -c 'import nibabel,os;print(os.path.dirname(nibabel.__file__))')" "$SHIM/nibabel"
export CUDA_VISIBLE_DEVICES="" COHORT_ROOT GTR_DATA
taskset -c "$CORES" "$RAD_PY" "$HERE/tools/huca_radiomica.py" --repro --nproc 7 > "$L/radiomica.log" 2>&1 \
  || { echo "radiómica (ver $L/radiomica.log)"; exit 1; }
PYTHONPATH="$SHIM" taskset -c "$CORES" "$TAB_PY" "$HERE/tools/huca_clinicas.py" > "$L/clinicas.log" 2>&1 \
  || { echo "baseline (ver $L/clinicas.log)"; exit 1; }
date '+%F %T' > "$L/DONE"; echo "FASE 2 COMPLETA"
