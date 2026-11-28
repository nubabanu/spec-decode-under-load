#!/usr/bin/env bash
# Set up the GPU machine. Run it on the VM, inside the repository folder:
#     bash run/setup.sh
# It arms the budget guard first, then checks the GPU, installs vLLM, downloads
# the models and the data, and checks every vLLM flag the benchmark uses.
# Safe to run again: finished steps are quick the second time.
set -euo pipefail
cd "$(dirname "$0")/.."

RESULTS=${RESULTS:-results/h100}
BUDGET_MINUTES=${BUDGET_MINUTES:-300}
GATED=${GATED:-0}
VLLM_VERSION=0.33.0
START=$(date +%s)
mkdir -p "$RESULTS"

step() {
  echo
  echo "=== $(date '+%H:%M:%S') $1 (about $2 min; $((($(date +%s) - START) / 60)) min of setup so far)"
}

# shellcheck source=run/guard.sh
. run/guard.sh

step "Arming the budget guard" 0.1
arm_guard "$BUDGET_MINUTES"

step "Checking the GPU and the driver" 0.1
if ! nvidia-smi; then
  echo "nvidia-smi failed: no NVIDIA driver. Create the VM with the image ubuntu24.04-cuda13.0."
  exit 1
fi
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${DRIVER%%.*}" -lt 580 ]; then
  echo "Driver $DRIVER is too old. vLLM $VLLM_VERSION is built for CUDA 13.0, which needs driver 580 or newer."
  echo "Delete this VM and create it again with the image ubuntu24.04-cuda13.0."
  exit 1
fi
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU" in
  *H100*) echo "GPU: $GPU, driver $DRIVER" ;;
  *) echo "warning: the GPU is $GPU, not an H100. The estimates assume an H100." ;;
esac
FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
if [ "$FREE_GB" -lt 80 ]; then
  echo "Only $FREE_GB GB free on disk; the models and vLLM need about 60 GB. Use a boot disk of 150 GiB."
  exit 1
fi

step "Installing system packages" 1
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip tmux jq sqlite3 >/dev/null

step "Installing vLLM $VLLM_VERSION" 4
if [ ! -x .venv-gpu/bin/python ]; then
  python3 -m venv .venv-gpu
fi
# shellcheck disable=SC1091
. .venv-gpu/bin/activate
pip install -q --upgrade pip uv
uv pip install "vllm==$VLLM_VERSION" --torch-backend=auto
# Ready-made FlashInfer kernels, so they are not compiled at the first server start.
vllm download-kernels || echo "vllm download-kernels did not run; FlashInfer may compile kernels at the first start"

step "Downloading the models" 4
if [ "$GATED" = 1 ]; then
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "GATED=1 needs HF_TOKEN from a Hugging Face account that accepted the Llama 3.1 licence"
    exit 1
  fi
  python -m sdload.fetch models --gated
else
  python -m sdload.fetch models
fi

step "Downloading Spider and MT-Bench" 1
python -m sdload.fetch data

step "Recording the machine and checking every vLLM flag" 2
python -m sdload.envinfo "$RESULTS/env.json"

step "Building the workloads with the real tokenizers" 1
TIERS=core,extra
[ "$GATED" = 1 ] && TIERS=core,extra,gated
python -m sdload.runner --engine vllm --results "$RESULTS" --data data --tiers "$TIERS" --prepare-only

echo
echo "=== setup done in $((($(date +%s) - START) / 60)) min. Next: bash run/run_all.sh"
