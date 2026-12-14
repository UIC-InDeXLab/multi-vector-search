#!/usr/bin/env bash
# Encode the two benchmark subsets with ColBERTv2 (one GPU; ~10 min for LoTTE, ~25 min for MS MARCO on an A40).
#   lotte   -> DATA_DIR/emb/lotte_lifestyle_dev  LoTTE lifestyle dev: all 268,893 passages, 417 search queries
#   msmarco -> DATA_DIR/emb/msmarco_1M           MS MARCO: random 1,000,000 passages and 1,000 dev.small queries (seed 0)
# Usage: scripts/data/encode.sh lotte|msmarco [DATA_DIR]      (needs scripts/data/download.sh first)
# Progress: DATA_DIR/emb/encode_<name>.log
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); D=${2:-$REPO/data}; PY=${PY:-$REPO/.venv/bin/python}
mkdir -p "$D/emb"
case "${1:-}" in
  lotte) "$PY" "$REPO/src/prep/encode.py" --collection "$D/raw/lotte/lotte/lifestyle/dev/collection.tsv" \
           --queries "$D/raw/lotte/lotte/lifestyle/dev/questions.search.tsv" \
           --out "$D/emb/lotte_lifestyle_dev" --log "$D/emb/encode_lotte.log" --doc_maxlen 300 ;;
  msmarco) "$PY" "$REPO/src/prep/encode.py" --collection "$D/raw/msmarco/collection.tsv" \
           --queries "$D/raw/msmarco/queries.dev.small.tsv" \
           --out "$D/emb/msmarco_1M" --log "$D/emb/encode_msmarco.log" --doc_maxlen 180 \
           --n_docs 1000000 --n_queries 1000 --seed 0 ;;
  *) echo "usage: scripts/data/encode.sh lotte|msmarco [DATA_DIR]"; exit 1 ;;
esac
