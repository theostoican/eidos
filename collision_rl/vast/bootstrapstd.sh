#!/bin/bash
# Runs on the vast.ai instance (vastai/pytorch:cuda-13.0.3-auto; its own Python is not used) for the standard-recipe rerun (2026-11-28; copy of bootstrap150.sh). Usage: bootstrapstd.sh grpo|collision|dfuser.
# installs the pinned stack and unpacks this machine's code from /workspace/patch/code.tgz (no git clone, so the instance
# runs exactly the local code and starts with an empty results/). While the GPU checks run, it rebuilds the MMMU pool
# from logs/pool_mmmu.jsonl and downloads the model in the background, so the GPU waits as little as possible.
# Then checks the rewards and the chunked log-prob against a plain log_softmax on the GPU (now up to 16,384 tokens),
# and starts tierstd.sh in tmux. No ViRL39K download: this run does not use it.
set -eo pipefail
ARM=${1:?usage: bootstrapstd.sh grpo|collision|dfuser}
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
cd eidos/collision_rl; chmod +x serve.sh tierstd.sh; mkdir -p logs   # logs/ must exist before tee opens tierstd.log
P=data/mmmu_train
[ -f $P/pool.jsonl ] || { python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P > logs/data_mmmu16k.log 2>&1 & POOLPID=$!; }
hf download Qwen/Qwen3-VL-2B-Instruct > logs/model_download.log 2>&1 &
MODELPID=$!
python test_rewards.py
python - <<'EOF'
import torch
from common import token_logprobs
torch.manual_seed(0); V = 151936
for n in (1, 511, 512, 1300, 4096, 16384):
    lg = torch.randn(n, V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, V, (n,), device="cuda"); w = torch.randn(n, device="cuda")
    a = torch.log_softmax(lg.float(), -1).gather(-1, ids[:, None]).squeeze(-1); ga, = torch.autograd.grad((a * w).sum(), lg)
    b = token_logprobs(lg, ids); gb, = torch.autograd.grad((b * w).sum(), lg)
    da, dg = (a - b).abs().max().item(), (ga.float() - gb.float()).abs().max().item()
    print(f"n={n}: max |diff| value {da:.2e}, gradient {dg:.2e}")
    assert da < 1e-5 and dg < 1e-6, (n, da, dg)
    del lg, ga, gb, a, b
    torch.cuda.empty_cache()
print("token_logprobs matches log_softmax")
EOF
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
wait $MODELPID; [ -z "$POOLPID" ] || wait $POOLPID; tail -2 logs/data_mmmu16k.log 2>/dev/null || true
tmux new -d -s tierstd "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tierstd.sh $ARM 2>&1 | tee -a logs/tierstd.log'"
echo "tierstd started"
