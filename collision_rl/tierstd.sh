#!/bin/bash
# Standard-recipe rerun (approved 2026-11-28): the paper's three rewards trained with a standard batch and plain sampling.
# One machine per reward:  ./tierstd.sh grpo | collision | dfuser
# Differences from the paper's runs (tier16k.sh, tiercm16k.sh): 64 kept questions per step (--q 64; about 128 drawn, as
# in MM-Eureka's 128-question rollout batch) instead of 16, and SAMPLING_PRESET=standard (temperature 1.0, no top-p,
# top-k or presence penalty) in training and evaluation. Everything else is unchanged: seed 0, 60 steps, LoRA r16, lr 2e-5,
# G=8, Dr. GRPO normaliser 1,024 tokens, no KL, MMMU training pool (data/mmmu_train from logs/pool_mmmu.jsonl), 16,384
# tokens in training and evaluation, MMMU-Pro only. Collision uses --spoiled min. The grpo machine also evaluates the
# untrained model (tag baseStd) at the same sampling and token budget.
# Tags: grpoStd_s0, collisionminStd_s0, dfuserStd_s0, baseStd. Writes logs/tierstd.DONE or .FAILED.
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs
ARM=${1:-$(cat logs/std.arm 2>/dev/null)}; echo "$ARM" > logs/std.arm
case "$ARM" in grpo) OUT=grpoStd_s0; EXTRA=() ;; collision) OUT=collisionminStd_s0; EXTRA=(--spoiled min) ;;
               dfuser) OUT=dfuserStd_s0; EXTRA=() ;; *) echo "usage: $0 grpo|collision|dfuser"; exit 2 ;; esac
trap 'echo "failed at line $LINENO" > logs/tierstd.FAILED; ./serve.sh stop || true' ERR
rm -f logs/tierstd.FAILED
export SAMPLING_PRESET=standard MAXLEN=20480 TRAIN_UTIL=0.55 MAXSEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=data/mmmu_train; TOK=16384; STEPS=60; Q=64
[ -f $P/pool.jsonl ] || python data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P 2>&1 | tee logs/data_mmmu16k.log
cmp $P/pool.jsonl logs/pool_mmmu.jsonl
MODE=""
serve() { [ "$MODE" = "$1" ] || { ./serve.sh "$1"; MODE=$1; }; }
train() {  # train <out-name> <arm> [extra train.py flags]; a run cut off mid-way resumes after its last logged step
  local out=$1 arm=$2; shift 2; local extra=("$@")
  [ -f "runs/$out/final/adapter_config.json" ] && return 0
  serve train
  local n=0; [ -f "runs/$out/log.jsonl" ] && n=$(wc -l < "runs/$out/log.jsonl")
  local cmd=(python train.py --arm "$arm" --seed 0 --out "runs/$out" --pool $P/pool.jsonl --data-root $P --max-tokens $TOK
             --mb 1 --steps $STEPS --q $Q "${extra[@]}")
  if [ "$n" -gt 0 ] && ls -d runs/$out/adapters/*_s$n > /dev/null 2>&1; then
    echo "$(date -u +%FT%TZ) resuming $out after step $n" | tee -a logs/resume.log
    "${cmd[@]}" --resume $n 2>&1 | tee -a "logs/train_$out.log"
  else
    rm -rf "runs/$out"; "${cmd[@]}" 2>&1 | tee "logs/train_$out.log"
  fi
}
done_eval() { [ -f "results/$2/$1.jsonl" ] && [ "$(wc -l < "results/$2/$1.jsonl")" -ge 1591 ]; }
next_eval() {  # first "<tag> <set>" line of the plan that is not finished yet
  local t s
  while read -r t s; do
    case "$t" in ''|\#*) continue ;; esac
    done_eval "$t" "$s" || { echo "$t $s"; break; }
  done < logs/tierstd.plan
  return 0
}
python -c "import common; assert common.SAMPLING == {'temperature': 1.0}, common.SAMPLING; print('sampling', common.SAMPLING)"
train $OUT $ARM "${EXTRA[@]}"
if [ ! -f logs/tierstd.plan ]; then
  echo "$OUT mmmu" > logs/tierstd.plan; [ "$ARM" = grpo ] && echo "baseStd mmmu" >> logs/tierstd.plan
fi
while x=$(next_eval) && [ -n "$x" ]; do
  read -r tag set_ <<< "$x"; ad=""; [ "$tag" = baseStd ] || ad="runs/$tag/final"
  echo "$(date -u +%FT%TZ) eval $tag $set_"
  serve eval
  python evaluate.py run --tag "$tag" --set "$set_" ${ad:+--adapter "$ad"} --max-tokens $TOK 2>&1 | tail -3 | tee -a "logs/eval_$tag.log"
  done_eval "$tag" "$set_" || { echo "eval $tag $set_ ended incomplete"; false; }
done
./serve.sh stop; touch logs/tierstd.DONE; echo "tierstd done"
