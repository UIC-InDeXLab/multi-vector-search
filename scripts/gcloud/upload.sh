#!/usr/bin/env bash
# Upload the code and the embeddings of $DATASETS to $BUCKET (the VM downloads them from there).
# Usage: scripts/gcloud/upload.sh [--code-only]
set -euo pipefail
source "$(dirname "$0")/common.sh"
G storage rsync -r --delete-unmatched-destination-objects -x '.*__pycache__.*|.*config\.sh$' "$REPO/src" "$BUCKET/code/src"
G storage rsync -r -x '.*config\.sh$' "$REPO/scripts" "$BUCKET/code/scripts"
echo "[$(date '+%F %T')] code uploaded"
[ "${1:-}" = --code-only ] && exit 0
for DS in $DATASETS; do
  if G storage ls "$BUCKET/emb/$DS/.done" > /dev/null 2>&1; then echo "$DS already uploaded"; continue; fi
  echo "[$(date '+%F %T')] uploading $DS ($(du -sh "$REPO/data/emb/$DS" | cut -f1))"
  G storage cp -r "$REPO/data/emb/$DS" "$BUCKET/emb/"
  echo ok | G storage cp - "$BUCKET/emb/$DS/.done"
  echo "[$(date '+%F %T')] $DS uploaded"
done
