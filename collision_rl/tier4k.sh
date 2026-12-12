#!/bin/bash
# 4k-token training series on one 24 GB GPU (Qwen3-VL-2B), added 2026-11-15. Does the reward still matter when the
# 1,024-token budget no longer binds? GRPO, collision (as reported: unparsed = 0) and D-FUSEr, seeds 0-2, each trained
# and evaluated with a 4,096-token output budget.
# Everything else as in batch B: 60 steps, G = 8, 16 questions per step, lr 2e-5, LoRA r16, temperature 0.7, and the
# loss normaliser stays 1,024 tokens per group, so a response under 1,024 tokens gets exactly the update it got before.
# --mb 1 (one rollout per forward pass) and the chunked log-prob in common.py only save memory; the loss is the same.
# Ordered by seed, so each finished seed gives a full paired comparison. Resumable: finished training runs and
# evaluated questions are skipped. Writes logs/tier4k.DONE on success, logs/tier4k.FAILED on error.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tier4k.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tier4k.FAILED
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm> <seed>
  local out=$1 arm=$2 seed=$3
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train; rm -rf "runs/$out"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --max-tokens 4096 --mb 1 2>&1 | tee "logs/train_$out.log"
}
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge "$3" ]; }
evalq() {  # evalq <tag> <adapter dir>
  local tag=$1 ad=$2
  for s in mmmu:1591 mmstar:1500; do
    set_=${s%%:*}; n=${s##*:}
    done_eval "$tag" "$set_" "$n" && continue
    serve eval
    python evaluate.py run --tag "$tag" --set "$set_" --adapter "$ad" --max-tokens 4096 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done
}
for k in 0 1 2; do
  for arm in grpo collision dfuser; do train ${arm}4k_s$k $arm $k; done
  for arm in grpo collision dfuser; do evalq ${arm}4k_s$k "runs/${arm}4k_s$k/final"; done
done
./serve.sh stop; touch logs/tier4k.DONE; echo "tier4k done"
