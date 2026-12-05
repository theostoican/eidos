#!/bin/bash
# Runs on the vast.ai instance (vastai/pytorch:cuda-13.0.3-auto; its own Python is not used): installs the pinned stack, clones the repo,
# overlays the patched files from /workspace/patch, downloads ViRL39K, checks the rewards, then starts tier1.sh in tmux.
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1
cd /workspace
if [ ! -f .bootstrapped ]; then
  apt-get update -qq && apt-get install -y -qq git unzip tmux curl build-essential > /dev/null
  [ -d eidos ] || git clone --depth 1 https://github.com/theostoican/eidos.git
  command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.12 /workspace/venv; . venv/bin/activate
  uv pip install -r eidos/collision_rl/requirements.txt "huggingface_hub[cli,hf_transfer]"
  touch .bootstrapped
fi
. venv/bin/activate
cd eidos/collision_rl
cp /workspace/patch/{train.py,evaluate.py,tier1.sh} . && chmod +x tier1.sh serve.sh
if [ ! -d data/virl39k/images ]; then
  hf download TIGER-Lab/ViRL39K --repo-type dataset --local-dir data/virl39k
  (cd data/virl39k && unzip -q images.zip && rm -f images.zip)
fi
python test_rewards.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
tmux new -d -s tier1 "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier1.sh 2>&1 | tee -a logs/tier1.log'"
echo "tier1 started"
