#!/bin/bash
# 16k-token run on one 80 GB GPU (Qwen3-VL-2B), approved 2026-11-22. GRPO, collision (as reported: unparsed = 0) and
# D-FUSEr, seed 0, trained on the same MMMU pool as tiermmmu.sh (data/mmmu_train, rebuilt from logs/pool_mmmu.jsonl) and
# evaluated on MMMU-Pro and MMStar, all with a 16,384-token output budget, the limit Qwen recommends for Qwen3-VL.
# Everything else as batch B and the 4k series: 60 steps, G = 8, 16 questions per step, lr 2e-5, LoRA r16, temperature
# 0.7, and the loss normaliser stays 1,024 tokens per group, as in the 4k series. --mb 1 and the chunked log-prob only save
# memory. vLLM gets 55% of the GPU while training (TRAIN_UTIL), a 20,480-token context (MAXLEN) and up to 512 sequences
# at once (MAXSEQS), which only change speed. Last, the untrained base model is evaluated at 16k (tag base16k), so trained and base runs share a budget.
# Resumable: finished training runs and evaluated questions are skipped, and a cut-off training run continues after its
# last logged step (2026-11-24: the first H100's rental ended at D-FUSEr step 47). Writes logs/tier16k.DONE or .FAILED.
# Evaluations run in the order of logs/tier16k.plan, one "<tag> <set>" per line (base16k = the untrained model), read again
# before each one, so the remaining list can change while this runs. 2026-11-24: the A100 needs far longer than projected
# (long answers fill the KV cache), so the plan starts with MMMU-Pro for the three trained runs only; base16k and MMStar
# are added when approved.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tier16k.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tier16k.FAILED
export MAXLEN=20480 TRAIN_UTIL=0.55 MAXSEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=data/mmmu_train; TOK=16384
[ -f $P/pool.jsonl ] || python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P 2>&1 | tee logs/data_mmmu16k.log
cmp $P/pool.jsonl logs/pool_mmmu.jsonl
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm> <seed>
  local out=$1 arm=$2 seed=$3
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train
  # A run cut off mid-way resumes after its last logged step, from that step's adapter (added 2026-11-24; AdamW restarts).
  local n=0; [ -f "runs/$out/log.jsonl" ] && n=$(wc -l < "runs/$out/log.jsonl")
  if [ "$n" -gt 0 ] && ls -d runs/$out/adapters/*_s$n > /dev/null 2>&1; then
    echo "$(date -u +%FT%TZ) resuming $out after step $n" | tee -a logs/resume.log
    python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK --mb 1 \
      --resume $n 2>&1 | tee -a "logs/train_$out.log"
  else
    rm -rf "runs/$out"
    python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK --mb 1 \
      2>&1 | tee "logs/train_$out.log"
  fi
}
nq() { [ "$1" = mmmu ] && echo 1591 || echo 1500; }
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge "$(nq "$2")" ]; }
next_eval() {  # first "<tag> <set>" line of the plan that is not finished yet
  local t s
  while read -r t s; do
    case "$t" in ''|\#*) continue ;; esac
    done_eval "$t" "$s" || { echo "$t $s"; break; }
  done < logs/tier16k.plan
  return 0
}
for arm in grpo collision dfuser; do train ${arm}M16k_s0 $arm 0; done
[ -f logs/tier16k.plan ] || printf '%s\n' "grpoM16k_s0 mmmu" "collisionM16k_s0 mmmu" "dfuserM16k_s0 mmmu" > logs/tier16k.plan
while x=$(next_eval) && [ -n "$x" ]; do
  read -r tag set_ <<< "$x"; ad=""; [ "$tag" = base16k ] || ad="runs/$tag/final"
  echo "$(date -u +%FT%TZ) eval $tag $set_"
  serve eval
  python evaluate.py run --tag "$tag" --set "$set_" ${ad:+--adapter "$ad"} --max-tokens $TOK 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done_eval "$tag" "$set_" || { echo "eval $tag $set_ ended incomplete"; false; }
done
./serve.sh stop; touch logs/tier16k.DONE; echo "tier16k done"
