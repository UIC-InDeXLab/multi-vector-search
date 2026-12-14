# Sourced by the local gcloud scripts: loads config.sh and defines G (gcloud with account/project flags).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CFG=$REPO/scripts/gcloud/config.sh
[ -f "$CFG" ] || { echo "missing $CFG: copy scripts/gcloud/config.example.sh to config.sh and fill it in"; exit 1; }
source "$CFG"
G(){ gcloud "$@" --project="$PROJECT" ${ACCOUNT:+--account=$ACCOUNT}; }
