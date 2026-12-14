#!/usr/bin/env bash
# Runs LOCALLY while the VM works: every $INTERVAL s copies the run's logs to logs/gcloud/ and its results to
# results/<stage>/<dataset>/, writes logs/gcloud/STATUS.md, restarts the spot VM if Google stopped it, and stops the
# VM (and itself) when the run is done.
# Usage: nohup scripts/gcloud/mirror.sh > /dev/null 2>&1 &
source "$(dirname "$0")/common.sh"
INTERVAL=${INTERVAL:-60}; L=$REPO/logs/gcloud
mkdir -p "$L"; echo $$ > "$L/.mirror.pid"
while true; do
  now=$(date '+%F %T')
  G storage rsync -r "$BUCKET/out/logs" "$L" > /dev/null 2>&1
  for DS in $DATASETS; do
    G storage rsync -r "$BUCKET/out/$DS/logs" "$L/$DS" > /dev/null 2>&1
    for ST in hnsw_ta pq_check ta_state ivf_check; do
      G storage ls "$BUCKET/out/$DS/results/$ST" > /dev/null 2>&1 && mkdir -p "$REPO/results/$ST/$DS" && \
        G storage rsync -r "$BUCKET/out/$DS/results/$ST" "$REPO/results/$ST/$DS" > /dev/null 2>&1
    done
  done
  st=$(G compute instances describe "$VM" --zone="$ZONE" --format="value(status)" 2>/dev/null || echo GONE)
  note=""
  if grep -q "ALL DONE" "$L/chain.log" 2>/dev/null; then
    [ "$st" = RUNNING ] && G compute instances stop "$VM" --zone="$ZONE" --quiet > /dev/null 2>&1 && note="run finished -> VM stopped"
  elif [ "$st" = TERMINATED ] || [ "$st" = STOPPED ]; then
    G compute instances start "$VM" --zone="$ZONE" > /dev/null 2>&1
    note="VM was stopped (spot preemption) -> restart requested"; echo "[$now] $note" >> "$L/preemptions.log"
  fi
  { echo "# gcloud run status (updated every ${INTERVAL}s by scripts/gcloud/mirror.sh)"; echo
    echo "- Last sync: $now"; echo "- VM \`$VM\` ($ZONE): **$st** $note"
    echo "- Preemption restarts: $(cat "$L/preemptions.log" 2>/dev/null | wc -l)"; echo
    echo "## Steps"; echo '```'; grep -hE "STEP|done|DONE|FAILED|skip" "$L/chain.log" 2>/dev/null | tail -12; echo '```'
    echo "## Latest line of each log"; echo '```'
    for f in $(ls -t "$L"/*/*.log 2>/dev/null); do printf '%-40s %s\n' "${f#$L/}" "$(tail -1 "$f" | cut -c1-200)"; done
    echo '```'; } > "$L/STATUS.md"
  if grep -q "ALL DONE" "$L/chain.log" 2>/dev/null && [ "$st" != RUNNING ]; then echo "- Mirror exited: run finished." >> "$L/STATUS.md"; exit 0; fi
  sleep "$INTERVAL"
done
