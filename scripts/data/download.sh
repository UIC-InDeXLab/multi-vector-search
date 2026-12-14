#!/usr/bin/env bash
# Download the raw collections and queries (about 4 GB compressed) into DATA_DIR/raw (default: data/raw).
# Usage: scripts/data/download.sh [DATA_DIR]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); D=${1:-$REPO/data}/raw
mkdir -p "$D/msmarco" "$D/lotte"
log(){ echo "[$(date '+%F %T')] $*"; }
log "MS MARCO passage v1 -> $D/msmarco"
curl -L --fail -o "$D/msmarco/collectionandqueries.tar.gz" \
  https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz
tar -xzf "$D/msmarco/collectionandqueries.tar.gz" -C "$D/msmarco"      # collection.tsv, queries.dev.small.tsv, ...
log "LoTTE -> $D/lotte"
curl -L --fail -o "$D/lotte/lotte.tar.gz" https://downloads.cs.stanford.edu/nlp/data/colbert/colbertv2/lotte.tar.gz
tar -xzf "$D/lotte/lotte.tar.gz" -C "$D/lotte"                         # lotte/<topic>/{dev,test}/...
log "done"
