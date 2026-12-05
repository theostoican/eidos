#!/bin/bash
# Runs on the vast.ai instance (vastai/pytorch:cuda-13.0.3-auto; its own Python is not used) for the 4k series:
# installs the pinned stack, unpacks this machine's code from /workspace/patch/code.tgz (no git clone, so the instance
# runs exactly the local code and starts with an empty results/), downloads ViRL39K, checks the rewards and the chunked
# log-prob against a plain log_softmax on the GPU, then starts tier4k.sh in tmux.
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1
cd /workspace
if [ ! -f .bootstrapped ]; then
  apt-get update -qq && apt-get install -y -qq unzip tmux curl rsync build-essential > /dev/null
  command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"
  mkdir -p eidos/collision_rl && tar -xzf patch/code.tgz -C eidos/collision_rl
  uv venv --python 3.12 /workspace/venv; . venv/bin/activate
  uv pip install -r eidos/collision_rl/requirements.txt "huggingface_hub[cli,hf_transfer]"
  touch .bootstrapped
fi
. venv/bin/activate
cd eidos/collision_rl; chmod +x serve.sh tier4k.sh
if [ ! -d data/virl39k/images ]; then
  hf download TIGER-Lab/ViRL39K --repo-type dataset --local-dir data/virl39k
  (cd data/virl39k && unzip -q images.zip && rm -f images.zip)
fi
python test_rewards.py
python - <<'EOF'
import torch
from common import token_logprobs
torch.manual_seed(0); V = 151936
for n in (1, 511, 512, 1300, 4096):
    lg = torch.randn(n, V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, V, (n,), device="cuda"); w = torch.randn(n, device="cuda")
    a = torch.log_softmax(lg.float(), -1).gather(-1, ids[:, None]).squeeze(-1); ga, = torch.autograd.grad((a * w).sum(), lg)
    b = token_logprobs(lg, ids); gb, = torch.autograd.grad((b * w).sum(), lg)
    da, dg = (a - b).abs().max().item(), (ga.float() - gb.float()).abs().max().item()
    print(f"n={n}: max |diff| value {da:.2e}, gradient {dg:.2e}")
    assert da < 1e-5 and dg < 1e-6, (n, da, dg)
    del lg, ga, gb
print("token_logprobs matches log_softmax")
EOF
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
tmux new -d -s tier4k "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier4k.sh 2>&1 | tee -a logs/tier4k.log'"
echo "tier4k started"
