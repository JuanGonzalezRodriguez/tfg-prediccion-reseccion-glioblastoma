#!/usr/bin/env bash
set -euo pipefail
G=$HOME/GBM/gtr_data; R=$HOME/GBM/GBM-GTR-Prediction-MRI; C=$R/02_foundation_model; S=/opt/SSL3D_classification; W=$G/huca_fase3; D=$W/cam
for sp in fm_t1ce:gtr_sri24_c1 fusion_fm_ambas:gtr_sri24_c3; do n=${sp%%:*}; c=${sp##*:}
  l=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); echo "$n VRAM libre $l MiB"; (( l >= 22000 )) || { echo "no cabe: PARO"; exit 3; }
  X=(); [[ $n == fusion* ]] && X=(-v $C/models/resenc_fusion.py:$S/models/resenc_fusion.py:ro -v $C/datasets/gtr_fusion.py:$S/datasets/gtr_fusion.py:ro -v $C/datasets/_emb_tabular.py:$S/datasets/_emb_tabular.py:ro)
  docker run --rm --pull never --gpus all --shm-size=4g --name cam_$n -v $G:$G:ro -v $R:$R:ro -v $D:$D -v $C/models/resenc_maskedavg.py:$S/models/resenc.py:ro \
   -v $C/datasets/gtr_t1ce.py:$S/datasets/gtr_t1ce.py:ro -v $C/datasets/gtr_multimodal.py:$S/datasets/gtr_multimodal.py:ro -v $C/datasets/_mask_mixin.py:$S/datasets/_mask_mixin.py:ro \
   -v $C/sitecustomize.py:$S/sitecustomize.py:ro -v $C/framework/base_model.py:$S/base_model.py:ro "${X[@]}" -e HOME=/tmp -e WANDB_MODE=offline -e GTR_SEED=42 -e GTR_DATA=$G \
   -e PYTHONPATH=$S:$C/evaluation -e PYTHONDONTWRITEBYTECODE=1 -w $S --entrypoint sh petermcgor/nnssl-classification -c \
   "python3 $D/cam_fm.py $W/$n/upenn $c $D/cam_$n.npz $1 $W/$n/huca/runs/$c/checkpoints/final/config.yaml; rc=\$?; chmod a+rw $D/*.npz; exit \$rc" 2>&1 | grep -E "IG|CAM|pico|Error|error|Trace|File" || true
done
