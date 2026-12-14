#!/usr/bin/env bash
# Runs ON THE VM (started by startup.sh). Downloads code and embeddings from the bucket, then runs
# scripts/run_local.sh for every dataset. Resumable: run_local.sh skips finished steps. Every 60 s it copies the
# logs and the small result files to BUCKET/out/<dataset>/ (mirror.sh brings them to the repo).
# Usage: vm_chain.sh BUCKET "DATASETS" N_QUERIES
set -u
B=$1; DSS=$2; NQ=${3:-0}
W=/opt/landmark; mkdir -p $W/emb $W/work $W/logs
CH=$W/logs/chain.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $CH; }
sync_out(){
  gcloud storage rsync -r $W/logs $B/out/logs > /dev/null 2>&1
  for DS in $DSS; do
    [ -d $W/work/$DS/logs ] && gcloud storage rsync -r $W/work/$DS/logs $B/out/$DS/logs > /dev/null 2>&1
    [ -d $W/work/$DS/results ] && gcloud storage rsync -r $W/work/$DS/results $B/out/$DS/results > /dev/null 2>&1
  done; }
[ -f $W/DONE ] && { log "chain already DONE"; sync_out; exit 0; }
( while true; do sync_out; sleep 60; done ) &
PY=$(command -v python3); [ -x /opt/conda/bin/python ] && PY=/opt/conda/bin/python
log "STEP setup | boot $(cut -c1-8 /proc/sys/kernel/random/boot_id) | python $PY | $(nproc) vCPUs"
until nvidia-smi > /dev/null 2>&1; do log "waiting for the GPU driver"; sleep 20; done
$PY -c "import faiss, pandas" 2>/dev/null || $PY -m pip install -q faiss-cpu==1.15.1 pandas >> $CH 2>&1
rm -rf $W/code && mkdir -p $W/code && gcloud storage cp -r $B/code/src $B/code/scripts $W/code/ >> $CH 2>&1
for DS in $DSS; do
  if [ ! -f $W/emb/$DS/.ok ]; then
    log "STEP download embeddings $DS"
    gcloud storage cp -r $B/emb/$DS $W/emb/ >> $CH 2>&1 && touch $W/emb/$DS/.ok || { log "download $DS FAILED"; sync_out; exit 1; }
  fi
done
for DS in $DSS; do
  log "STEP pipeline $DS"
  PY=$PY bash $W/code/scripts/run_local.sh $W/emb/$DS $W/work/$DS $NQ >> $CH 2>&1 || { log "pipeline $DS FAILED"; sync_out; exit 1; }
  log "pipeline $DS done"
done
touch $W/DONE; log "ALL DONE"; sync_out
