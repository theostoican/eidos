#!/bin/bash
# Training-data control on one 24 GB GPU (Qwen3-VL-2B), added 2026-11-21. Does the result change when training uses
# college-level questions from MMMU-Pro's own source instead of mostly grade-school ViRL39K? GRPO, collision (as
# reported: unparsed = 0) and D-FUSEr, seed 0, trained on the MMMU test questions that are not in MMMU-Pro (data_mmmu.py:
# multiple choice, one image, near-duplicates of MMMU-Pro and MMStar removed). Everything else as batch B: 60 steps,
# G = 8, 16 questions per step, lr 2e-5, LoRA r16, 1,024 tokens, temperature 0.7; evaluated on MMMU-Pro and MMStar at
# 1,024 tokens, so the base-model and ViRL39K-trained results are directly comparable.
# First builds the pool on the CPU (~15 min); the image-level contamination check of the ViRL39K pool runs on the CPU
# alongside the first training run. Resumable: finished steps are skipped. Writes logs/tiermmmu.DONE or .FAILED.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tiermmmu.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tiermmmu.FAILED
P=data/mmmu_train
[ -f $P/pool.jsonl ] || python data_mmmu.py --out $P 2>&1 | tee logs/data_mmmu.log
cp $P/pool.jsonl logs/pool_mmmu.jsonl; cp $P/dedup.json logs/dedup_mmmu.json
[ -s logs/contamination_image.md ] || { python analysis/contamination_image.py > logs/contamination_image.md 2> logs/contamination_image.err & }
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm> <seed>
  local out=$1 arm=$2 seed=$3
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train; rm -rf "runs/$out"
  python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --pool $P/pool.jsonl --data-root $P 2>&1 | tee "logs/train_$out.log"
}
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge "$3" ]; }
evalq() {  # evalq <tag> <adapter dir>
  local tag=$1 ad=$2
  for s in mmmu:1591 mmstar:1500; do
    set_=${s%%:*}; n=${s##*:}
    done_eval "$tag" "$set_" "$n" && continue
    serve eval
    python evaluate.py run --tag "$tag" --set "$set_" --adapter "$ad" --max-tokens 1024 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done
}
for arm in grpo collision dfuser; do train ${arm}M_s0 $arm 0; done
for arm in grpo collision dfuser; do evalq ${arm}M_s0 "runs/${arm}M_s0/final"; done
wait || true
./serve.sh stop; touch logs/tiermmmu.DONE; echo "tiermmmu done"
