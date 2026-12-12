#!/bin/bash
# collisionmin at 16k (approved 2026-11-25): collision with --spoiled min, i.e. an unparsed (cut-off) rollout scores -lambda,
# never above any wrong answer, so the cut-off loophole is gone and only the diversity term remains. Seed 0, trained on the
# same MMMU pool and recipe as tier16k.sh (data/mmmu_train, rebuilt from logs/pool_mmmu.jsonl), 16,384 tokens for training
# and evaluation, loss normaliser 1,024 tokens per group, MMMU-Pro only. Tag collisionminM16k_s0. It separates the two
# possible sources of collision's +2.1 pass@1 over GRPO at 16k: the diversity reward, or the loophole's push to longer answers.
# Same machinery as tier16k.sh: resumable training (--resume) and evaluations from logs/tiercm16k.plan.
# Writes logs/tiercm16k.DONE or .FAILED.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
trap 'echo "failed at line $LINENO" > logs/tiercm16k.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tiercm16k.FAILED
export MAXLEN=20480 TRAIN_UTIL=0.55 MAXSEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=data/mmmu_train; TOK=16384
[ -f $P/pool.jsonl ] || python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P 2>&1 | tee logs/data_mmmu16k.log
cmp $P/pool.jsonl logs/pool_mmmu.jsonl
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm> <seed> [extra train.py flags]
  local out=$1 arm=$2 seed=$3; shift 3; local extra=("$@")
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train
  # A run cut off mid-way resumes after its last logged step, from that step's adapter (added 2026-11-24; AdamW restarts).
  local n=0; [ -f "runs/$out/log.jsonl" ] && n=$(wc -l < "runs/$out/log.jsonl")
  if [ "$n" -gt 0 ] && ls -d runs/$out/adapters/*_s$n > /dev/null 2>&1; then
    echo "$(date -u +%FT%TZ) resuming $out after step $n" | tee -a logs/resume.log
    python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK --mb 1 "${extra[@]}" \
      --resume $n 2>&1 | tee -a "logs/train_$out.log"
  else
    rm -rf "runs/$out"
    python train.py --arm "$arm" --seed "$seed" --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK --mb 1 "${extra[@]}" \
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
  done < logs/tiercm16k.plan
  return 0
}
train collisionminM16k_s0 collision 0 --spoiled min
[ -f logs/tiercm16k.plan ] || printf '%s\n' "collisionminM16k_s0 mmmu" > logs/tiercm16k.plan
while x=$(next_eval) && [ -n "$x" ]; do
  read -r tag set_ <<< "$x"; ad=""; [ "$tag" = base16k ] || ad="runs/$tag/final"
  echo "$(date -u +%FT%TZ) eval $tag $set_"
  serve eval
  python evaluate.py run --tag "$tag" --set "$set_" ${ad:+--adapter "$ad"} --max-tokens $TOK 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done_eval "$tag" "$set_" || { echo "eval $tag $set_ ended incomplete"; false; }
done
./serve.sh stop; touch logs/tiercm16k.DONE; echo "tiercm16k done"
