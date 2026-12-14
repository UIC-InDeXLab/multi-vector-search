#!/usr/bin/env bash
# Create the spot GPU VM. On every boot it runs startup.sh, which (re)starts vm_chain.sh until the run is done.
# Run upload.sh first. Then start scripts/gcloud/mirror.sh to follow progress and restart the VM after preemptions.
set -euo pipefail
source "$(dirname "$0")/common.sh"
G compute instances create "$VM" --zone="$ZONE" --machine-type="$MACHINE" \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE --no-restart-on-failure \
  --boot-disk-size="${DISK_GB}GB" --boot-disk-type=pd-balanced --image="$IMAGE" --image-project="$IMAGE_PROJECT" \
  --scopes=cloud-platform \
  --metadata=install-nvidia-driver=True,bucket="$BUCKET",datasets="$DATASETS",n_queries="$N_QUERIES" \
  --metadata-from-file=startup-script="$REPO/scripts/gcloud/startup.sh"
echo "VM $VM created. Follow it with: nohup scripts/gcloud/mirror.sh > /dev/null 2>&1 &"
