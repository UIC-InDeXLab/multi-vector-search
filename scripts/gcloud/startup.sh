#!/usr/bin/env bash
# VM startup script (root, every boot): (re)start the resumable chain unless it has finished.
md(){ curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
W=/opt/landmark
[ -f $W/DONE ] && exit 0
pgrep -f vm_chain.sh > /dev/null && exit 0
mkdir -p $W && chmod 777 $W
gcloud storage cp "$(md bucket)/code/scripts/gcloud/vm_chain.sh" $W/vm_chain.sh
nohup bash $W/vm_chain.sh "$(md bucket)" "$(md datasets)" "$(md n_queries)" > $W/startup.out 2>&1 &
