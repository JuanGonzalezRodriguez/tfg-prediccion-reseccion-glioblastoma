#!/usr/bin/env bash
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$H/config/pipeline.env"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 OMP_NUM_THREADS=1
NPROC="${NPROC:-8}"
PY="$PREPROC_PY"; STG="$H/stages/preproc.py"
mkdir -p "$LOG_DIR" "$H/state"
RUN_LOG="$LOG_DIR/preproc_full_$(date +%Y%m%d_%H%M%S).log"
DONE="$H/state/preproc_full.DONE"; rm -f "$DONE"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$RUN_LOG"; }

say "=== CORRIDA COMPLETA PREPROCESO — NPROC=$NPROC (host: $(nproc) núcleos; ITK/OMP=1/worker) ==="
say "log: $RUN_LOG"

say "FASE 1 convert (nproc=$NPROC) [444 4-canales + oportunistas T1]"
"$PY" "$STG" convert --nproc "$NPROC" >>"$RUN_LOG" 2>&1
say "  convert done"

say "CALIBRACIÓN: N4 sobre 20 pacientes @ nproc=$NPROC"
t0=$(date +%s); "$PY" "$STG" n4 --limit 20 --nproc "$NPROC" >>"$RUN_LOG" 2>&1; t1=$(date +%s)
dt=$((t1-t0)); per=$(python3 -c "print(f'{$dt/20:.1f}')")
proj=$(python3 -c "print(f'{$dt/20*444/60:.0f}')")
say "  20 pac en ${dt}s => ${per}s/paciente efectivos; proyección N4 444 ≈ ${proj} min"
say "  (64 núcleos, nproc=$NPROC => 8/64 ocupados, SIN sobresuscripción; se mantiene NPROC=$NPROC. Margen para subirlo.)"

say "FASE 2 N4 (nproc=$NPROC)"
"$PY" "$STG" n4 --nproc "$NPROC" >>"$RUN_LOG" 2>&1
say "  N4 done"

say "FASE 3 coreg rígido a T1 (nproc=$NPROC)"
"$PY" "$STG" coreg --nproc "$NPROC" >>"$RUN_LOG" 2>&1
say "  coreg done"

say "FASE 4 qc-enhance T1 vs T1ce (nproc=$NPROC)"
"$PY" "$STG" qc-enhance --nproc "$NPROC" >>"$RUN_LOG" 2>&1
say "  qc-enhance done"

say "FASE 5 brainmask HD-BET (GPU serial, lotes de $HDBET_BATCH) — al final para no competir por GPU"
"$PY" "$STG" brainmask >>"$RUN_LOG" 2>&1
say "  brainmask done"

say "qc consolidado"
"$PY" "$STG" qc >>"$RUN_LOG" 2>&1
say "INFORME a-e:"
"$PY" "$STG" report 2>&1 | tee -a "$RUN_LOG"

say "VERIFY: completitud de la cohorte (condición para escribir preproc_full.DONE)"
"$PY" "$STG" verify 2>&1 | tee -a "$RUN_LOG"
VERIFY_RC="${PIPESTATUS[0]}"

if [[ "$VERIFY_RC" -eq 0 ]]; then
  say "=== CORRIDA COMPLETA TERMINADA (cohorte COMPLETA) ==="
  touch "$DONE"
else
  say "=== CORRIDA TERMINADA pero la cohorte está INCOMPLETA (verify rc=$VERIFY_RC) ==="
  say "    NO se escribe $DONE. Relanza este script: es reanudable."
fi
exit "$VERIFY_RC"
