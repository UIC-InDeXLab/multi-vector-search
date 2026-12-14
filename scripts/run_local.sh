#!/usr/bin/env bash
# Run the whole pipeline for ONE dataset on this machine (one NVIDIA GPU), stage by stage:
#   1. HNSW index over all document vectors            (src/pq_check.py hnsw; checkpointed)
#   2. stage 1: threshold algorithm on HNSW lists     (src/hnsw_ta.py run, setting 1m1024)  -> approximate
#   3. stage 2: PQ copies + exact PQ check, K=10/100/1000 (src/pq_check.py build / run)      -> exact
#   4. stage 3: saved TA state (K=10) + PQ baseline   (src/ta_state.py ta / merge / check)
#              IVF copies and groups + exact check    (src/ivf_check.py build / run)        -> exact, cheapest
#
# Usage: scripts/run_local.sh EMB_DIR WORK_DIR [N_QUERIES]
#   EMB_DIR   embedding folder written by src/prep/encode.py (e.g. data/emb/lotte_lifestyle_dev)
#   WORK_DIR  where indexes, copies, logs and results go (large: ~20-35 GB index + copies for a full dataset)
#   N_QUERIES only the first N queries (default: all)
# Optional environment: STAGES="hnsw hnsw_ta pq ta ivf" (subset to run), IVF_CS (coarse sizes, log2; default
#   14,16,18,20; use e.g. 8,10 for a small test subset), PY (python; default .venv/bin/python of the repo).
# Resumable: a finished step leaves a .done file and is skipped next time; the long steps resume per query.
# Progress: WORK_DIR/logs/pipeline.log (one line per step) and one log per step with done/total and ETA.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
EMB=$(realpath "$1"); W=$(realpath -m "$2"); NQ=${3:-0}
PY=${PY:-$REPO/.venv/bin/python}; SRC=$REPO/src
STAGES=${STAGES:-"hnsw hnsw_ta pq ta ivf"}; CS=${IVF_CS:-14,16,18,20}
mkdir -p "$W/logs" "$W/results"
L=$W/logs; R=$W/results; IDX=$W/hnsw.faiss
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$L/pipeline.log"; }
step(){  # step NAME MARKER command...   (skip when MARKER exists, else run and create it)
  local name=$1 mark=$2; shift 2
  if [ -f "$mark" ]; then log "skip $name (done)"; return; fi
  log "STEP $name"; local t0=$(date +%s)
  "$@" > "$L/$name.out" 2>&1 || { log "FAILED $name (see $L/$name.out)"; exit 1; }
  touch "$mark"; log "done $name in $(( $(date +%s) - t0 ))s"
}
has(){ [[ " $STAGES " == *" $1 "* ]]; }
log "pipeline | emb $EMB | work $W | queries ${NQ/#0/all} | stages: $STAGES"

has hnsw && step hnsw_build "$IDX.done" \
  "$PY" "$SRC/pq_check.py" hnsw --emb "$EMB" --codes "$W/codes" --index "$IDX" --log "$L/hnsw_build.log"
has hnsw_ta && step hnsw_ta "$R/hnsw_ta/.done" \
  "$PY" "$SRC/hnsw_ta.py" run --emb "$EMB" --index "$IDX" --out "$R/hnsw_ta" --log "$L/hnsw_ta.log" --f 1m1024 --n_queries "$NQ"
if has pq; then
  step pq_build "$W/codes/.done" "$PY" "$SRC/pq_check.py" build --emb "$EMB" --codes "$W/codes" --log "$L/pq_build.log"
  step pq_check "$R/pq_check/.done" "$PY" "$SRC/pq_check.py" run --emb "$EMB" --index "$IDX" --codes "$W/codes" \
    --out "$R/pq_check" --log "$L/pq_check.log" --n_queries "$NQ"
fi
if has ta; then
  step ta_state "$W/ta/.done_ta" "$PY" "$SRC/ta_state.py" ta --emb "$EMB" --index "$IDX" --out "$W/ta" --log "$L/ta_state.log" --n_queries "$NQ"
  step ta_merge "$W/ta/.done_merge" "$PY" "$SRC/ta_state.py" merge --emb "$EMB" --out "$W/ta"
  step pq_baseline "$R/ta_state/.done" "$PY" "$SRC/ta_state.py" check --emb "$EMB" --codes "$W/codes" \
    --state "$W/ta/ta_state.npz" --out "$R/ta_state" --log "$L/pq_baseline.log"
fi
if has ivf; then
  step ivf_build "$W/ivf_build/.done" "$PY" "$SRC/ivf_check.py" build --emb "$EMB" --out "$W/ivf_build" --cs "$CS" --log "$L/ivf_build.log"
  step ivf_check "$R/ivf_check/.done" "$PY" "$SRC/ivf_check.py" run --emb "$EMB" --build "$W/ivf_build" \
    --state "$W/ta/ta_state.npz" --out "$R/ivf_check" --log "$L/ivf_check.log"
fi
log "ALL DONE | results in $R"
