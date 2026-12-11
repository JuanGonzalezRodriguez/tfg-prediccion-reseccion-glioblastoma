#!/usr/bin/env bash
set -u
GTR_DATA=${GTR_DATA:?define GTR_DATA}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY="$GTR_DATA/.venv_tabpfn/bin/python"
LOGS="$GTR_DATA/vuelco/logs"; mkdir -p "$LOGS"
PARALELO=${PARALELO:-4}
export GTR_DATA CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

corre() {
  "$PY" "$REPO/modelado9/bohb_tabular.py" --combo "$1" --n-jobs 4 > "$LOGS/tab_$1.log" 2>&1
  echo "$1 rc=$?"
}
export -f corre; export PY REPO LOGS
if (( $# )); then printf '%s\n' "$@"; else "$PY" "$REPO/modelado9/bohb_tabular.py" --listar; fi \
  | xargs -P "$PARALELO" -I{} bash -c 'corre {}'
echo "== matriz tabular terminada $(date '+%F %T')"
grep -h "producto completo" "$LOGS"/tab_*.log
"$PY" "$REPO/modelado9/informe_vuelco.py" > "$LOGS/informe_vuelco.log" 2>&1 && echo "== informe en $GTR_DATA/vuelco/informe_vuelco.md"
