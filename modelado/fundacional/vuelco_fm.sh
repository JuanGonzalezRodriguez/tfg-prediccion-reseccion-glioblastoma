#!/usr/bin/env bash
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export GTR_DATA=${GTR_DATA:-$HOME/GBM/gtr_data}
PY=${PY_OPTUNA:-$HOME/GBM/.venv_optuna/bin/python}
IMAGEN=petermcgor/nnssl-classification
ID_ESPERADO=sha256:8f231c95dd63
LOGS="$GTR_DATA/vuelco/logs"; mkdir -p "$LOGS"
MODS=("$@"); (( ${#MODS[@]} )) || MODS=(t1ce flair ambas)

id=$(docker image inspect "$IMAGEN" --format '{{.Id}}' 2>/dev/null || true)
if [[ "$id" != "$ID_ESPERADO"* ]]; then
  echo "imagen $IMAGEN ausente o distinta (id='${id:-ninguna}', esperado $ID_ESPERADO…)."
  echo "   Restaurar: docker pull $IMAGEN@<digest> && docker tag … $IMAGEN:latest (ver memoria epimeteo-disco-docker)."
  echo "   / libre: $(df -h / | awk 'NR==2{print $4}')"
  exit 2
fi
echo "== imagen OK ($id), repo $(git -C "$REPO" rev-parse --short HEAD), GTR_DATA=$GTR_DATA"
FUSION_NPZ=${FUSION_NPZ:-$GTR_DATA/vuelco/fusion/tabular_crudas_atlas_vuelco.npz}
for spec in "${MODS[@]}"; do
  IFS=: read -r m fus <<< "$spec"
  extra=(); tag=fm
  if [ "${fus:-}" = fus ]; then extra=(--fusion "$FUSION_NPZ"); tag=fusion_fm; fi
  echo "== inicio $tag $m $(date '+%F %T')"
  "$PY" "$REPO/02_foundation_model/training/bohb_fm.py" --modalidad "$m" "${extra[@]}" \
      > "$LOGS/${tag}_$m.log" 2>&1
  rc=$?
  echo "== fin $tag $m rc=$rc $(date '+%F %T')"
  grep -h "producto completo" "$LOGS/${tag}_$m.log" | tail -3
  (( rc == 0 )) || { echo "$tag $m falló: paro la serie (reanudable)"; exit $rc; }
done
