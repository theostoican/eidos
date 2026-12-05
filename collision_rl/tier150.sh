#!/bin/bash
# Longer training (approved 2026-11-27): GRPO and D-FUSEr at 16k continued from step 60 to step 150 (90 more steps each),
# to test whether more training changes the error structure. Same recipe, pool and question order as tier16k.sh; each run
# starts from the step-60 adapter and log of grpoM16k_s0 / dfuserM16k_s0, copied into runs/<tag>/ by the launcher, so
# train.py resumes after step 60 (its question pointer is replayed from the log; AdamW restarts, as it already did for
# D-FUSEr at step 49). Tags grpoM16k150_s0 and dfuserM16k150_s0. Then MMMU-Pro at 16,384 tokens for both final adapters.
# Same machinery as tiercm16k.sh: resumable training and evaluations from logs/tier150.plan.
# Writes logs/tier150.DONE or .FAILED.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tier150.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tier150.FAILED
export MAXLEN=20480 TRAIN_UTIL=0.55 MAXSEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=data/mmmu_train; TOK=16384; STEPS=150
[ -f $P/pool.jsonl ] || python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P 2>&1 | tee logs/data_mmmu16k.log
cmp $P/pool.jsonl logs/pool_mmmu.jsonl
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm>: continue runs/<out> after its last logged step, up to $STEPS
  local out=$1 arm=$2
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  local n=0; [ -f "runs/$out/log.jsonl" ] && n=$(wc -l < "runs/$out/log.jsonl")
  # never start from scratch here: the run must continue the 60-step run
  [ "$n" -ge 60 ] && ls -d runs/$out/adapters/*_s$n > /dev/null 2>&1 || { echo "runs/$out: no adapter for step $n"; false; }
  serve train
  echo "$(date -u +%FT%TZ) resuming $out after step $n" | tee -a logs/resume.log
  python train.py --arm "$arm" --seed 0 --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK --mb 1 \
    --steps $STEPS --resume $n 2>&1 | tee -a "logs/train_$out.log"
}
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge 1591 ]; }
next_eval() {  # first "<tag> <set>" line of the plan that is not finished yet
  local t s
  while read -r t s; do
    case "$t" in ''|\#*) continue ;; esac
    done_eval "$t" "$s" || { echo "$t $s"; break; }
  done < logs/tier150.plan
  return 0
}
train grpoM16k150_s0 grpo
train dfuserM16k150_s0 dfuser
[ -f logs/tier150.plan ] || printf '%s\n' "grpoM16k150_s0 mmmu" "dfuserM16k150_s0 mmmu" > logs/tier150.plan
while x=$(next_eval) && [ -n "$x" ]; do
  read -r tag set_ <<< "$x"
  echo "$(date -u +%FT%TZ) eval $tag $set_"
  serve eval
  python evaluate.py run --tag "$tag" --set "$set_" --adapter "runs/$tag/final" --max-tokens $TOK 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done_eval "$tag" "$set_" || { echo "eval $tag $set_ ended incomplete"; false; }
done
./serve.sh stop; touch logs/tier150.DONE; echo "tier150 done"
