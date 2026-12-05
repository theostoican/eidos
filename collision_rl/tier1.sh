#!/bin/bash
# Tier 1 on one 24 GB GPU (Qwen3-VL-2B). Ordered so the most decisive results land first; resumable: finished training
# runs and evaluated questions are skipped. Writes logs/tier1.DONE on success, logs/tier1.FAILED on error.
#   A  base model at a 4k token budget                                  (does "RL hurts voting" survive?)
#   A2 base model at a 10k token budget, run last (slow: about 3 MMMU-Pro questions a minute)
#   B  seed 0 of D-FUSEr and of collision / CSR with --spoiled min       (first look at the two key questions)
#   C  the remaining seeds: D-FUSEr s1, spoiled-min s1-s2, EDAS s2
#   D  third seed of GRPO, collision, CSR, D-FUSEr as 200-step runs; evaluated at step 60 (the seed) and step 200 (long)
#   E  GRPO and collision seeds 0-1 retrained on this machine (added 2026-11-10 after seed 2 tied)
# The LR is constant, so a 200-step run's step-60 adapter is the same procedure as a 60-step run.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tier1.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tier1.FAILED
MODE=""
serve() { local want="$1:${MAXLEN:-8192}"; [ "$MODE" = "$want" ] || { ./serve.sh "$1"; MODE=$want; }; }
train() {  # train <out-name> <arm> <seed> [extra args]
  local out=$1 arm=$2 seed=$3; shift 3
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train; rm -rf "runs/$out"
  python train.py --arm "$arm" --seed "$seed" --out "runs/$out" "$@" 2>&1 | tee "logs/train_$out.log"
}
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge "$3" ]; }
evalq() {  # evalq <tag> <adapter dir or ''> [extra args]
  local tag=$1 ad=$2; shift 2
  for s in mmmu:1591 mmstar:1500; do
    set_=${s%%:*}; n=${s##*:}
    done_eval "$tag" "$set_" "$n" && continue
    serve eval
    python evaluate.py run --tag "$tag" --set "$set_" ${ad:+--adapter "$ad"} "$@" 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done
}
step60() { ls -d runs/$1/adapters/*_s60 | head -1; }

# A
evalq base4k "" --max-tokens 4096
# B
train dfuser dfuser 0
train collisionmin collision 0 --spoiled min
train csrmin csr 0 --spoiled min
for t in dfuser collisionmin csrmin; do evalq "$t" "runs/$t/final"; done
# C
for k in 1 2; do train collisionmin_s$k collision $k --spoiled min; train csrmin_s$k csr $k --spoiled min; done
train dfuser_s1 dfuser 1
train edas_s2 edas 2
for t in collisionmin_s1 csrmin_s1 collisionmin_s2 csrmin_s2 dfuser_s1 edas_s2; do evalq "$t" "runs/$t/final"; done
# D
for arm in grpo collision csr dfuser; do train ${arm}_s2 $arm 2 --steps 200; done
for arm in grpo collision csr dfuser; do
  evalq ${arm}_s2 "$(step60 ${arm}_s2)"
  evalq ${arm}200_s2 "runs/${arm}_s2/final"
done
# E  GRPO and collision at seeds 0 and 1 retrained on this machine, so that with the seed-2 runs of step D every arm has
#    3 seeds from one setup, paired by question order ("B" = this batch; the committed seed-0/1 runs are an earlier batch)
for k in 0 1; do train grpoB_s$k grpo $k; train collisionB_s$k collision $k; done
for k in 0 1; do evalq grpoB_s$k "runs/grpoB_s$k/final"; evalq collisionB_s$k "runs/collisionB_s$k/final"; done
# A2  base model at a 10k token budget, last: about 12 GPU-hours (the server needs a longer context for it)
export MAXLEN=14336; evalq base10k "" --max-tokens 10240; unset MAXLEN
./serve.sh stop; python evaluate.py report > /dev/null; touch logs/tier1.DONE; echo "tier 1 done"
