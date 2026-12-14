# Google Cloud settings for scripts/gcloud/*.sh. Copy to config.sh (ignored by git) and fill in.
# Never commit config.sh: it names your account, project and bucket.
PROJECT=my-project-id                 # gcloud project
ACCOUNT=                              # gcloud account (empty = gcloud's active account)
ZONE=us-central1-a
BUCKET=gs://my-bucket-name            # holds code, embeddings, and the run's logs/results (out/)
VM=landmark-run                       # VM name
MACHINE=a2-highgpu-1g                 # 1 x A100 40 GB (the IVF stage needs about 40 GB of GPU memory on the full datasets)
DISK_GB=250                           # boot disk: embeddings 26 GB + per dataset HNSW index 20-35 GB, copies, IVF build
IMAGE=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261208   # a Deep Learning VM image (torch + CUDA preinstalled)
IMAGE_PROJECT=deeplearning-platform-release
DATASETS="lotte_lifestyle_dev msmarco_1M"                   # folders under data/emb/
N_QUERIES=0                           # 0 = all queries
