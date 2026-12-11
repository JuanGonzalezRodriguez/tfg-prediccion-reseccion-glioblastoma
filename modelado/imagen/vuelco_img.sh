#!/usr/bin/env bash
set -u
GTR_DATA=${GTR_DATA:?define GTR_DATA}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY="$GTR_DATA/.venv_nnunet/bin/python"
PY_INFORME="$GTR_DATA/.venv_tabpfn/bin/python"
LOGS="$GTR_DATA/vuelco/logs"; mkdir -p "$LOGS"
export GTR_DATA
COMBOS=("$@")
(( ${#COMBOS[@]} )) || COMBOS=(cnn:t1ce cnn:flair cnn:ambas vit:t1ce vit:flair vit:ambas)

FUSION_NPZ=${FUSION_NPZ:-$GTR_DATA/vuelco/fusion/tabular_crudas_atlas_vuelco.npz}
RESUMEN="$LOGS/vuelco_img_resumen.tsv"
[ -f "$RESUMEN" ] || printf 'fecha\tcombinacion\trc\testado\n' > "$RESUMEN"
malas=()
for c in "${COMBOS[@]}"; do
  IFS=: read -r f m fus <<< "$c"
  extra=(); tag="$f"
  if [ "${fus:-}" = fus ]; then extra=(--fusion "$FUSION_NPZ"); tag="fusion_$f"; fi
  echo "== inicio $tag $m $(date '+%F %T')"
  "$PY" "$REPO/01_custom_models/scripts/bohb_img.py" --frente "$f" --modalidad "$m" "${extra[@]}" \
      > "$LOGS/img_${tag}_${m}.log" 2>&1
  rc=$?
  echo "== fin $tag $m rc=$rc $(date '+%F %T')"
  grep -h "producto completo\|sd(y_prob)" "$LOGS/img_${tag}_${m}.log"
  if [ -f "$GTR_DATA/validacion_externa/${tag}_$m/COLAPSO" ]; then
    estado=COLAPSO
  elif (( rc == 0 )); then
    estado=OK
  else
    estado=FALLO
  fi
  printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "${tag}_$m" "$rc" "$estado" >> "$RESUMEN"
  if [ "$estado" != OK ]; then
    malas+=("${tag}_$m=$estado")
    echo "$tag $m: $estado (rc=$rc), registrado en $RESUMEN; SIGO con la siguiente"
  fi
done
"$PY_INFORME" "$REPO/modelado9/informe_vuelco.py" > "$LOGS/informe_vuelco.log" 2>&1 \
  && echo "== informe en $GTR_DATA/vuelco/informe_vuelco.md"
if (( ${#malas[@]} )); then
  echo "serie terminada con ${#malas[@]} combinación(es) no OK: ${malas[*]}"
  exit 1
fi
echo "== serie terminada: todas OK"
