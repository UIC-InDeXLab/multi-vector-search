#!/bin/bash
# Full-417 same-node benchmark: exact Chamfer flat scan vs the int8 IVF-PQ lbsort arm (finali).
# Edit ROOT (data/index root), ACCOUNT (SLURM account), and BIN/CTRL if you build elsewhere.
#SBATCH --account=<your-account>
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:45:00
#SBATCH --job-name=exact_chamfer_int8_lbsort
#SBATCH --output=%x-%j.out
set -uo pipefail

ROOT=/path/to/data/root          # contains hnsw/ bench/ ivf_raw/ and the built int8 index
ACCOUNT=<your-account>
BIN=./emission_finali
QIDS=$(seq -s, 0 416)
METHODS=flat_scan,ta_ivfpq_int8c_lbsort_m0_doc__b18d4e8e12k3
COMMON=(--directory "$ROOT" --ivf-dir "$ROOT/ivf_raw" --int8-dir "$ROOT/out_int8_dir" \
        --k 10 --ivfpq-tight-bound \
        --lbsort-target 500000 --lbsort-sample-stride 512 --lbsort-extension-factor 4.0 \
        --ta-row-batch 64 --methods "$METHODS" --query-ids "$QIDS" --warmup-queries 1)

echo "=== job ${SLURM_JOB_ID} host $(hostname) start $(date -Is) ==="

run() {
  local T=$1 dump=${2:-0}
  local out="run_t${T}.tsv"
  if [ "$dump" = 1 ]; then
    KERN_DUMP=1 OMP_NUM_THREADS=$T OMP_PROC_BIND=spread OMP_PLACES=cores OMP_WAIT_POLICY=active \
      "$BIN" "${COMMON[@]}" --output "$out" > "run_t${T}.out" 2> "run_t${T}.dump"
  else
    OMP_NUM_THREADS=$T OMP_PROC_BIND=spread OMP_PLACES=cores OMP_WAIT_POLICY=active \
      "$BIN" "${COMMON[@]}" --output "$out" > "run_t${T}.out" 2>&1
  fi
  echo "=== T=$T rc=$? rows=$(($(wc -l < "$out") - 1)) ==="
}

for T in 8 32 64 96; do
  dump=0; [ "$T" = 8 ] && dump=1
  run "$T" "$dump"
done
echo "=== done $(date -Is) ==="
