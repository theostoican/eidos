#!/bin/bash
# Runs on the vast.ai instance (vastai/pytorch:cuda-13.0.3-auto; its own Python is not used) for the verl rerun
# (2026-12-05). Usage: bootstrapverl.sh grpo|edas
# 1. unpacks this machine's code from /workspace/patch/code.tgz; 2. builds the evaluation venv from requirements.txt
# (the pinned stack every MMMU-Pro number in the paper was scored with); 3. clones verl v0.10.0 and installs it from its
# own uv.lock (vllm + fsdp extras); meanwhile rebuilds the MMMU pool and downloads the model; 4. a smoke test of the
# EDAS path (SMOKE=1 ./tierverl.sh edas: patch, unit checks, 2 tiny training steps, adapter export, 16-question eval);
# if it fails, writes logs/tierverl.SMOKEFAIL (the watcher then stops the machine for debugging instead of retrying);
# 5. starts the real run (./tierverl.sh $ARM) in tmux.
set -eo pipefail
ARM=${1:?usage: bootstrapverl.sh grpo|edas|majvote}; SA=$ARM; [ $SA = grpo ] && SA=edas   # smoke-test the custom estimator
export DEBIAN_FRONTEND=noninteractive HF_HUB_ENABLE_HF_TRANSFER=1 PATH="$HOME/.local/bin:$PATH" UV_PYTHON=3.12  # verl's uv.lock needs Python 3.12; the image's default is 3.11
cd /workspace
if [ ! -f .bootstrapped ]; then
  apt-get update -qq && apt-get install -y -qq unzip tmux curl rsync git build-essential > /dev/null
  command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  mkdir -p eidos/collision_rl && tar -xzf patch/code.tgz -C eidos/collision_rl
  uv venv --python 3.12 /workspace/venv; . venv/bin/activate
  uv pip install -r eidos/collision_rl/requirements.txt "huggingface_hub[cli,hf_transfer]"
  deactivate
  [ -d verl ] || git clone -q --depth 1 --branch v0.10.0 https://github.com/verl-project/verl.git verl
  [ "$(git -C verl rev-parse --short=7 HEAD)" = 769b3e6 ] || { echo "verl is not v0.10.0 (769b3e6)"; exit 1; }
  touch .bootstrapped
fi
cd eidos/collision_rl; chmod +x serve.sh tierverl.sh; mkdir -p logs
. /workspace/venv/bin/activate
P=data/mmmu_train
[ -f $P/pool.jsonl ] || { python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P > logs/data_mmmu.log 2>&1 & POOLPID=$!; }
hf download Qwen/Qwen3-VL-2B-Instruct > logs/model_download.log 2>&1 & MODELPID=$!
(cd /workspace/verl && uv sync --frozen --all-packages --extra vllm --extra fsdp) > logs/verl_install.log 2>&1
tail -3 logs/verl_install.log
(cd /workspace/verl && uv run --frozen --all-packages --extra vllm --extra fsdp python3 -c \
  "import verl, vllm, torch, transformers, peft, flash_attn; print('verl', verl.__version__, 'vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'flash_attn', flash_attn.__version__)") \
  | tee logs/verl_versions.log
python test_rewards.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
wait $MODELPID; [ -z "$POOLPID" ] || wait $POOLPID; tail -2 logs/data_mmmu.log 2>/dev/null || true
if [ ! -f logs/smoke.ok ]; then
  if SMOKE=1 ./tierverl.sh $SA > logs/smoke.log 2>&1 && [ -f logs/tierverl_smoke.DONE ] \
     && [ -s runs/${SA}Verl_s0_smoke/final/adapter_config.json ] \
     && python -c "import json,sys; m=[json.loads(l) for l in open('runs/${SA}Verl_s0_smoke/edas_metrics.jsonl')]; sys.exit(0 if m and sum(x.get('groups_total', x.get('groups', 0)) for x in m) > 0 else 1)"; then
    rm -rf runs/${SA}Verl_s0_smoke/ckpt; mkdir -p logs/smoke
    mv runs/${SA}Verl_s0_smoke results/mmmu/${SA}Verl_s0_smoke.jsonl logs/smoke/ 2>/dev/null || true
    touch logs/smoke.ok; echo "smoke test passed"
  else
    tail -40 logs/smoke.log; touch logs/tierverl.SMOKEFAIL; echo "smoke test FAILED"; exit 1
  fi
fi
tmux new -d -s tierverl "bash -lc 'export PATH=\$HOME/.local/bin:\$PATH UV_PYTHON=3.12; . /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tierverl.sh $ARM 2>&1 | tee -a logs/tierverl.log'"
echo "tierverl started"
