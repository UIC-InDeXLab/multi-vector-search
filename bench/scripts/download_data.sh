#!/bin/bash
# Download the benchmark datasets into BEIR layout from pinned sources, check counts, write DATA/SHA256SUMS.
#
#   scripts/download_data.sh [--datasets name,name,...] DATA
#
# Default: all six datasets. Fails if DATA/<name> already exists. Needs `hf` (or the older
# `huggingface-cli`) from huggingface_hub, and mvrbench installed in the active Python environment.
# Verify a copy with: cd <copy> && sha256sum -c SHA256SUMS
set -euo pipefail

# Hugging Face revisions: the last commit of each repo that still has the original jsonl.gz files
# (later commits convert the corpus/queries repos to Parquet).
declare -A REV=(
  [msmarco]=a3fa9dd86468c73c653a486b39ad9d22076b8aa5
  [msmarco-qrels]=253fbf8a3f8d4a0932b63882b5162bedc84779f5
  [hotpotqa]=d01a1664af564332aeb82454911d50f83a8a05ee
  [hotpotqa-qrels]=b15429e9244c8ec966985d7778427c3b1543b314
  [nq]=ed7edb11ab8c173ff4394c30ff266c7297904b24
  [nq-qrels]=519acd4e48bb3e5da22b2b888ce36c614f4f2bc9
  [quora]=24b7ce5e3e999c56c6a30b5dd285e7af5f02dca5
  [quora-qrels]=7906857d63e4b4d41fd16c954c929c3ff3c580d9
  [arguana]=900330faa8ca2828a468dfe795f9d3c3887c8cfc
  [arguana-qrels]=ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7
)
LOTTE_URL=https://downloads.cs.stanford.edu/nlp/data/colbert/colbertv2/lotte.tar.gz
LOTTE_SHA256=37c0f39af23a6e3464f63395a4d04a22b91fe59c1aa64ea1773a8aff113c7ab5

# Published counts: dataset folder -> "eval_split corpus_docs eval_queries".
declare -A EXPECT=(
  [msmarco]="dev 8841823 6980"
  [lotte-pooled]="dev 2428854 2931"
  [hotpotqa]="test 5233329 7405"
  [nq]="test 2681468 3452"
  [quora]="test 522931 10000"
  [arguana]="test 8674 1406"
)
ALL=msmarco,lotte-pooled,hotpotqa,nq,quora,arguana

datasets=$ALL
if [[ "${1:-}" == --datasets ]]; then datasets=$2; shift 2; fi
[[ $# -eq 1 ]] || { echo "usage: $0 [--datasets name,name,...] DATA   (names: $ALL)" >&2; exit 2; }
DATA=$(realpath -m "$1")
IFS=, read -r -a datasets <<< "$datasets"

for name in "${datasets[@]}"; do
  [[ -n "${EXPECT[$name]:-}" ]] || { echo "unknown dataset: $name (names: $ALL)" >&2; exit 2; }
  [[ ! -e "$DATA/$name" ]] || { echo "$DATA/$name already exists" >&2; exit 1; }
done

HF=$(command -v hf || command -v huggingface-cli) || { echo "need hf or huggingface-cli (pip install huggingface_hub)" >&2; exit 1; }
TMP=$DATA/.download_tmp
export HF_HOME=$DATA/.hf_home
mkdir -p "$DATA"
trap 'rm -rf "$TMP" "$HF_HOME"' EXIT
log() { echo "[$(date '+%F %T')] $*"; }

download_beir() {  # name
  local name=$1 out=$DATA/$1
  log "$name: BeIR/$name @ ${REV[$name]}"
  "$HF" download "BeIR/$name" corpus.jsonl.gz queries.jsonl.gz --repo-type dataset \
    --revision "${REV[$name]}" --local-dir "$TMP/$name"
  log "$name: BeIR/$name-qrels @ ${REV[$name-qrels]}"
  "$HF" download "BeIR/$name-qrels" --include "*.tsv" --repo-type dataset \
    --revision "${REV[$name-qrels]}" --local-dir "$TMP/$name-qrels"
  log "$name: decompressing"
  mkdir -p "$out/qrels"
  gunzip -c "$TMP/$name/corpus.jsonl.gz" > "$out/corpus.jsonl"
  gunzip -c "$TMP/$name/queries.jsonl.gz" > "$out/queries.jsonl"
  cp "$TMP/$name-qrels/"*.tsv "$out/qrels/"
}

download_lotte() {
  mkdir -p "$TMP/lotte"
  log "lotte-pooled: downloading $LOTTE_URL"
  curl -sSfL -o "$TMP/lotte/lotte.tar.gz" "$LOTTE_URL"
  echo "$LOTTE_SHA256  $TMP/lotte/lotte.tar.gz" | sha256sum -c -
  log "lotte-pooled: extracting lotte/pooled/dev"
  tar -xzf "$TMP/lotte/lotte.tar.gz" -C "$TMP/lotte" lotte/pooled/dev
  rm "$TMP/lotte/lotte.tar.gz"
  python -m mvrbench.data lotte "$TMP/lotte/lotte/pooled/dev" "$DATA/lotte-pooled"
}

check_counts() {  # name eval_split want_docs want_queries
  python -c '
import glob, os, sys
from mvrbench.data import count_dataset, read_queries
d, split, want = sys.argv[1], sys.argv[2], (int(sys.argv[3]), int(sys.argv[4]))
got = count_dataset(d, split)
print(f"{os.path.basename(d)}: {got[0]} docs, {got[1]} {split} queries (expected {want[0]}, {want[1]})")
for qrels in sorted(glob.glob(os.path.join(d, "qrels", "*.tsv"))):
    other = os.path.basename(qrels)[:-len(".tsv")]
    if other != split:
        n = len(read_queries(os.path.join(d, "queries.jsonl"), qrels)[0])
        print(f"{os.path.basename(d)}: {n} {other} queries (not checked)")
sys.exit(0 if got == want else "count mismatch")
' "$DATA/$1" "$2" "$3" "$4"
}

for name in "${datasets[@]}"; do
  if [[ $name == lotte-pooled ]]; then download_lotte; else download_beir "$name"; fi
  rm -rf "$TMP" "$HF_HOME"
  log "$name: counting"
  check_counts "$name" ${EXPECT[$name]}
  log "$name: checksums"
  [[ -e "$DATA/SHA256SUMS" ]] || echo "# lotte.tar.gz (source of lotte-pooled) sha256: $LOTTE_SHA256" > "$DATA/SHA256SUMS"
  (cd "$DATA" && find "$name" -type f | LC_ALL=C sort | xargs -d '\n' sha256sum >> SHA256SUMS)
  log "$name: done"
done
