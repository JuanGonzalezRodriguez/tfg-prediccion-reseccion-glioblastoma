#!/usr/bin/env bash
set -euo pipefail
GTR_DATA=${GTR_DATA:?}; HOST=${EPI_HOST:-epimeteo}; VRAM_MIN=${VRAM_MIN:-12000}
H="$GTR_DATA/huca"; O="$H/fase3"; SRC="$H/derivatives/sri24_b2nd"; mkdir -p "$O/fm" "$O/pred"
python3 - "$H" "$SRC" <<'P'
import csv, json, sys
h, o = sys.argv[1:]
r = list(csv.DictReader(open(f"{h}/tables/cohort_final.csv"))); assert len(r) == 7
json.dump({x["ID"]: [x["ID"], int(x["gtr_binary"])] for x in r}, open(f"{o}/labelsTr.json", "w"))
json.dump([{"test": [x["ID"] for x in r]}], open(f"{o}/heldout_test.json", "w"))
P
cp "$O/tabular_crudas_atlas_huca.npz" "$SRC/"
( cd "$SRC" && find nnUNet* masks160 labelsTr.json heldout_test.json tabular_crudas_atlas_huca.npz -type f -print0 \
    | sort -z | xargs -0 sha256sum > SHA256SUMS )
ssh "$HOST" 'mkdir -p ~/GBM/gtr_data/huca_fase3/datos'
rsync -a --exclude identidad "$SRC/" "$HOST:GBM/gtr_data/huca_fase3/datos/"
ssh "$HOST" "VRAM_MIN=$VRAM_MIN bash -s" <<'REMOTO'
set -euo pipefail
G=$HOME/GBM/gtr_data; R=$HOME/GBM/GBM-GTR-Prediction-MRI; C=$R/02_foundation_model; S=/opt/SSL3D_classification
W=$G/huca_fase3; IMG=petermcgor/nnssl-classification
( cd $W/datos && sha256sum -c --quiet SHA256SUMS ) && echo "datos HUCA: sha OK"
[[ "$(docker image inspect $IMG --format '{{.Id}}')" == sha256:8f231c95dd63* ]] || { echo "imagen nnssl ausente"; exit 2; }
for t in fm fusion_fm; do for m in t1ce flair ambas; do
  case $m in t1ce) c=gtr_sri24_c1;; flair) c=gtr_sri24_flair;; ambas) c=gtr_sri24_c3;; esac
  n=${t}_$m; V=$G/validacion_externa/$n
  ( cd $V && sha256sum -c --quiet SHA256SUMS )
  for donde in upenn huca; do
    D=$W/$n/$donde; K=$D/runs/$c/checkpoints/final; mkdir -p $K/0
    cp $V/hydra/config.yaml $K/config.yaml; ln -sfn $V/modelo.ckpt $K/0/best-final.ckpt
    if [ $donde = huca ]; then
      sed -i -E "s#^( *data_root_dir:).*#\1 $W/datos#; s#^( *fusion_emb:).*#\1 $W/datos/tabular_crudas_atlas_huca.npz#" $K/config.yaml
      grep -q "data_root_dir: $W/datos" $K/config.yaml
    fi
    libre=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    (( libre >= VRAM_MIN )) || { echo "VRAM libre $libre MiB < $VRAM_MIN: PARO sin tocar nada ($n/$donde)"; exit 3; }
    X=(); [ $t = fusion_fm ] && X=(-v $C/models/resenc_fusion.py:$S/models/resenc_fusion.py:ro -v $C/datasets/gtr_fusion.py:$S/datasets/gtr_fusion.py:ro -v $C/datasets/_emb_tabular.py:$S/datasets/_emb_tabular.py:ro)
    docker run --rm --pull never --gpus all --shm-size=4g --name hucaf3_${n}_$donde \
      -v $G:$G:ro -v $R:$R:ro -v $D:$D -v $C/models/resenc_maskedavg.py:$S/models/resenc.py:ro \
      -v $C/datasets/gtr_t1ce.py:$S/datasets/gtr_t1ce.py:ro -v $C/datasets/gtr_multimodal.py:$S/datasets/gtr_multimodal.py:ro \
      -v $C/datasets/_mask_mixin.py:$S/datasets/_mask_mixin.py:ro -v $C/sitecustomize.py:$S/sitecustomize.py:ro \
      -v $C/framework/base_model.py:$S/base_model.py:ro "${X[@]}" -e HOME=/tmp -e WANDB_MODE=offline -e GTR_SEED=42 \
      -e GTR_DATA=$G -e PYTHONPATH=$S -e PYTHONDONTWRITEBYTECODE=1 -w $S --entrypoint sh $IMG -c \
      "python3 $C/evaluation/eval_heldout.py --run-id final --root $D --runs-subdir $c --folds 0 --out $D/out > $D/eval.log 2>&1; rc=\$?; chmod -R a+rwX $D; exit \$rc" &
    pid=$!; pico=0
    while kill -0 $pid 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); (( libre-u > pico )) && pico=$((libre-u)); sleep 1; done
    wait $pid || { echo "$n/$donde falló"; tail -5 $D/eval.log; exit 1; }
    echo "$n/$donde rc=0 VRAM libre antes $libre MiB, pico aprox. $pico MiB"
    if [ $donde = upenn ]; then
      python3 - $D/out/predictions.csv $V/oof_${n}_sri24.csv $D/verif.json $V/SHA256SUMS <<'P'
import csv, json, sys
p = {r['id']: float(r['prob']) for r in csv.DictReader(open(sys.argv[1]))}
o = {r['paciente_id']: float(r['y_prob']) for r in csv.DictReader(open(sys.argv[2]))}
assert set(p) == set(o) and len(o) == 86
dm = max(abs(1 - p[i] - o[i]) for i in o)
ck = [l.split()[0] for l in open(sys.argv[4]) if l.strip().endswith('modelo.ckpt')][0]
json.dump({"sha256_modelo": ck, "sha_ok": True, "n_test": 86, "dmax_oof": dm, "ok": dm < 1e-4}, open(sys.argv[3], "w"))
print("  OOF 86:", "OK" if dm < 1e-4 else "MAL", dm)
sys.exit(dm >= 1e-4)
P
    fi
  done
done; done
REMOTO
rsync -a --exclude datos --include '*/' --include 'predictions.csv' --include 'verif.json' --include 'config.yaml' --include 'eval.log' --exclude '*' "$HOST:GBM/gtr_data/huca_fase3/" "$O/fm/"
python3 - "$O" <<'P'
import csv, glob, json, os, sys
o = sys.argv[1]; ver = {}
for d in sorted(glob.glob(f"{o}/fm/*fm_*")):
    n = os.path.basename(d); ver[n] = json.load(open(f"{d}/upenn/verif.json"))
    f = list(csv.DictReader(open(f"{d}/huca/out/predictions.csv"))); assert len(f) == 7 and ver[n]["ok"]
    with open(f"{o}/pred/{n}.csv", "w") as s:
        s.write("ID,p_no_gtr\n")
        for x in sorted(f, key=lambda x: x["id"]): s.write(f"{x['id']},{1 - float(x['prob'])!r}\n")
json.dump(ver, open(f"{o}/verif_fm.json", "w"), indent=1); print(f"FM: {len(ver)}/6 en {o}/pred")
P
