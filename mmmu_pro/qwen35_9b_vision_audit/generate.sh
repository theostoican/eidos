#!/bin/bash
# Qwen3.5-9B on ALL of MMMU-Pro vision (1,730 questions), the model-card arm of the standard-setting run
# (chain_arms.txt "qwen-recommended 1.0 0.95 baseline_card", run_chain.sh) with --setting vision as the only change:
# official cot.vision prompt, the screenshot as the only image, thinking on, T=1.0, top_p 0.95, top_k 20,
# presence penalty 1.5, 40,960 new tokens, fp8 KV cache, no per-request seed.
#
#   ./generate.sh NGPU [NSAMPLES [extra cot_gen_stream args]]      NSAMPLES defaults to 16
#   planned run, in two passes so a complete 8-sample set (the comparison with the standard run) exists early:
#     ./generate.sh 2 8 && ./generate.sh 2 16          (the second call adds samples 8-15 to every question)
#   smoke test on one small GPU: ENV_FILE=serve_gpu0_4090.env OUT=smoke_vision ./generate.sh 1 16 --limit 6 --max-tokens 4096
#
# One engine per GPU (gen/serve.sh, settings from gen/serve_gpu<i>.env; serve_gpu0/1.env are the
# H100 settings of the standard run). Resume is always on: re-running continues where it stopped. Output:
# gen/outputs/vision_card.jsonl (+ gen/logs/vision_card_metrics.jsonl). The generator in gen/ is the repo's
# qwen35_9b_cot_diversity/cot_gen*.py with --setting vision added; everything else about it is unchanged.
set -euo pipefail
NGPU=${1:?usage: generate.sh NGPU [NSAMPLES [extra args]]}; NS=${2:-16}; shift; [ $# -gt 0 ] && shift
OUT=${OUT:-vision_card}          # output stem: outputs/$OUT.jsonl
cd "$(dirname "$0")/gen"
mkdir -p logs outputs
[ -f /venv/vllm/bin/activate ] && source /venv/vllm/bin/activate
export HF_HOME=${HF_HOME:-/workspace/.hf_home}
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
VLLM_V=$(python -c 'import vllm; print(vllm.__version__)')
servers=(); envs=(); cfgs=(); pids=()
for ((i = 0; i < NGPU; i++)); do
  envf=${ENV_FILE:-serve_gpu$i.env}; [ -f "$envf" ] || envf=serve_gpu0.env
  # setsid + exec: the recorded PID leads the engine's own process group, so stop() can kill the whole engine
  setsid bash -c "set -a; . ./$envf; set +a; exec ./serve.sh $i $((8100 + i))" > "logs/vision_serve_gpu$i.log" 2>&1 < /dev/null &
  pids+=($!); servers+=("http://127.0.0.1:$((8100 + i))"); envs+=("$envf")
  cfgs+=("$( set -a; . "./$envf"; GPU_NAME="$GPU_NAME" VLLM_V="$VLLM_V" python -c 'import json, os; s = os.environ.get("SPEC") or None
print(json.dumps({"vllm": os.environ["VLLM_V"], "gpu": os.environ["GPU_NAME"], "tp": 1, "prefix_caching": False,
                  "kv_cache_dtype": os.environ["KV_DTYPE"], "spec_decode": json.loads(s) if s else None}))' )")
done
stop() { for p in "${pids[@]}"; do kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null || true; done; }
trap stop EXIT
for s in "${servers[@]}"; do                                  # wait for every engine (up to 30 min for the first download)
  for t in $(seq 1 360); do curl -sf "$s/v1/models" > /dev/null && break; sleep 5; done
  curl -sf "$s/v1/models" > /dev/null || { echo "engine $s did not come up; see logs/vision_serve_gpu*.log"; exit 1; }
done
echo "[generate] ${#servers[@]} engine(s) up on $GPU_NAME, vLLM $VLLM_V; $NS samples per question"
python -u cot_gen_stream.py --setting vision \
  --servers "$(IFS=,; echo "${servers[*]}")" --engine-cfg "[$(IFS=,; echo "${cfgs[*]}")]" --engine-env "$(IFS=,; echo "${envs[*]}")" \
  --sampling-profile qwen-recommended --temperature 1.0 --top-ps 0.95 --n-samples "$NS" --sample-frac 1.0 \
  --kv-cache-dtype fp8 --no-request-seed --inflight 256 --step 8 --kv-high 0.95 --preempt-tol 2 \
  --out "outputs/$OUT.jsonl" --questions-out "outputs/${OUT}_q.json" --metrics-out "logs/${OUT}_metrics.jsonl" "$@"
echo "[generate] done $(date -u)"
