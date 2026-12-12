#!/bin/bash
# verl rerun (approved 2026-12-05): GRPO and EDAS trained with an open-source framework, verl v0.10.0 (tag v0.10.0,
# commit 769b3e6, installed from its own uv.lock), patched only to add EDAS (verlrun/patch_verl.py; the EDAS code is
# the official implementation, verbatim). One machine per reward:  ./tierverl.sh grpo | edas | majvote   (SMOKE=1: tiny test)
# majvote (added 2026-12-07): Tang et al. (ICML 2025) majority-voting objective, leave-one-out advantage, +-1 rewards
# (verlrun/majvote_verl.py); everything else identical to the GRPO and EDAS runs.
# Recipe = tierstd.sh (the paper's main recipe) in verl terms:
#   Qwen3-VL-2B-Instruct, LoRA rank 16 / alpha 32 on all linear layers of the language model (vision tower excluded),
#   lr 2e-5 constant, AdamW, no weight decay, grad clip 1.0; G = 8 answers per question at temperature 1.0 (top-p 1,
#   top-k off); 64 kept questions per step (DAPO-style group filter on accuracy: groups whose 8 answers are all right or
#   all wrong are dropped and more questions drawn, as our loop does); one update per batch (ppo_mini_batch_size = 64,
#   one epoch, so the PPO ratio is 1 and clipping never acts); Dr. GRPO: advantage = reward - group mean
#   (norm_adv_by_std_in_grpo=False), loss = sum of token losses / 128 per answer, averaged over the 512 answers =
#   sum / (1,024 x 64 questions), as train.py's norm 1,024 per kept question; no KL, no entropy bonus; 60 steps;
#   prompts up to 4,096 tokens, answers up to 16,384; an answer cut off at the limit scores as unparsed.
#   EDAS: alpha 0.4, beta 0.2, kappa 2.0 (the official GRPO launcher's values), applied after the Dr. GRPO advantage.
# Evaluation is ours, unchanged: the step-60 LoRA adapter (exported by verl's model merger) on MMMU-Pro with
# evaluate.py (16 samples at temperature 1.0, 16,384 tokens) in the pinned paper environment (requirements.txt).
# Tags: grpoVerl_s0, edasVerl_s0, majvoteVerl_s0. Writes logs/tierverl.DONE or .FAILED (smoke test: logs/tierverl_smoke.*).
set -Eeo pipefail; cd "$(dirname "$0")"; mkdir -p logs runs; R=$(pwd)
ARM=${1:-$(cat logs/verl.arm 2>/dev/null)}; echo "$ARM" > logs/verl.arm
case "$ARM" in grpo) OUT=grpoVerl_s0; EST=grpo ;; edas) OUT=edasVerl_s0; EST=edas ;; majvote) OUT=majvoteVerl_s0; EST=majvote ;; *) echo "usage: $0 grpo|edas|majvote"; exit 2 ;; esac
MK=logs/tierverl; [ "${SMOKE:-0}" = 1 ] && MK=logs/tierverl_smoke     # the smoke test has its own markers
trap 'echo "failed at line $LINENO" > $MK.FAILED' ERR
rm -f $MK.FAILED
V=${VERL_DIR:-/workspace/verl}; EVENV=${EVAL_VENV:-/workspace/venv}; export UV_PYTHON=3.12
UV=(env "PATH=$V/.venv/bin:$PATH")   # the venv bootstrapverl.sh built with `uv sync --frozen` (calling `uv run` from every Ray worker deadlocked on uv's lock)
STEPS=60; Q=64; RESP=16384; PROMPT=4096; SAVE=20; EVLIM=""; EVTOK=16384
if [ "${SMOKE:-0}" = 1 ]; then OUT=${OUT}_smoke; STEPS=2; Q=4; RESP=2048; SAVE=2; EVLIM="--limit 16"; EVTOK=2048; fi
P=data/mmmu_train; D=data/verl; CK=$R/runs/$OUT/ckpt
export EDAS_METRICS=$R/runs/$OUT/edas_metrics.jsonl TENSORBOARD_DIR=$R/runs/$OUT/tb
# One GPU, but vast containers cap processes+threads (pids.max 1,792) and verl's default 8+8+8 helper processes, each
# with a thread per host core, hit that cap (tokenizers: "Resource temporarily unavailable"). Fewer helpers and capped
# thread pools change nothing about training.
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=1   # vLLM's torch.compile otherwise starts one compile worker process per core
export RAY_num_server_call_thread=2   # Ray sizes its RPC thread pools (and worker pool, see ray_init.num_cpus) by host cores
# measured on the instance: Ray prestarts one idle worker per CPU (~49 threads each, ~800 in all) and its dashboard
# adds ~200, which alone nearly fills the container's 1,792; neither does any work here.
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0 RAY_idle_worker_killing_time_threshold_ms=1000 RAY_DISABLE_DASHBOARD=1
echo "pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null), cores seen by Python $(python3 -c 'import os; print(os.cpu_count())'), nproc $(nproc)" 
mkdir -p runs/$OUT

[ -f $P/pool.jsonl ] || python3 data_mmmu.py --keep logs/pool_mmmu.jsonl --out $P 2>&1 | tee logs/data_mmmu.log
cmp $P/pool.jsonl logs/pool_mmmu.jsonl
(cd $V && "${UV[@]}" python3 $R/verlrun/patch_verl.py $V)
(cd $V && "${UV[@]}" python3 $R/verlrun/test_verl_edas.py) 2>&1 | tee logs/test_verl_edas.log
[ -f $D/train.parquet ] || (cd $V && "${UV[@]}" python3 $R/verlrun/make_data.py --pool $R/$P --out $R/$D)

if [ ! -f "runs/$OUT/final/adapter_config.json" ]; then
  echo "$(date -u +%FT%TZ) train $OUT (resumes from the last checkpoint in $CK if there is one)"
  (cd $V && "${UV[@]}" python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$EST algorithm.norm_adv_by_std_in_grpo=False algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=True algorithm.filter_groups.metric=accuracy \
    data.train_files=$R/$D/train.parquet data.val_files=$R/$D/val.parquet data.image_key=images \
    data.train_batch_size=$Q data.max_prompt_length=$PROMPT data.max_response_length=$RESP \
    data.filter_overlong_prompts=True data.truncation=error data.shuffle=True data.seed=0 data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path=Qwen/Qwen3-VL-2B-Instruct actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear "actor_rollout_ref.model.exclude_modules='.*visual.*'" \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=2e-5 actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.grad_clip=1.0 actor_rollout_ref.actor.ppo_mini_batch_size=$Q actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((PROMPT + RESP)) \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm actor_rollout_ref.actor.loss_scale_factor=128 \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_seqs=512 actor_rollout_ref.rollout.max_model_len=$((PROMPT + RESP)) \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.agent.num_workers=1 reward.num_workers=1 \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$((PROMPT + RESP)) \
    reward.custom_reward_function.path=$R/verlrun/reward.py reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs.max_response_length=$RESP \
    trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_training_steps=$STEPS trainer.total_epochs=3 \
    trainer.save_freq=$SAVE trainer.test_freq=-1 trainer.val_before_train=False trainer.resume_mode=auto \
    trainer.default_local_dir=$CK trainer.project_name=collision_rl trainer.experiment_name=$OUT \
    'trainer.logger=["console","tensorboard"]' \
    ray_kwargs.ray_init.runtime_env.py_executable=$V/.venv/bin/python3 \
    ray_kwargs.ray_init.num_cpus=16 \
    +ray_kwargs.ray_init.include_dashboard=False \
  ) 2>&1 | tee -a "logs/train_$OUT.log"
  A=$CK/global_step_$STEPS/actor
  [ -d "$A" ] || { echo "no checkpoint at $A"; false; }
  (cd $V && "${UV[@]}" python3 -m verl.model_merger merge --backend fsdp --local_dir $A --target_dir $R/runs/$OUT/merged) \
    2>&1 | tee -a "logs/train_$OUT.log"
  AC=$(find runs/$OUT/merged -name adapter_config.json | head -1)
  [ -n "$AC" ] || { echo "the model merger wrote no LoRA adapter under runs/$OUT/merged"; false; }
  rm -rf runs/$OUT/final; cp -r "$(dirname "$AC")" runs/$OUT/final
  ls runs/$OUT/final; rm -rf runs/$OUT/merged
fi

# the majvote machine also scores the untrained model (tag baseVerl) at the same plain temperature 1.0 (added 2026-12-07)
EVALS="$OUT"; [ "$ARM" = majvote ] && [ -z "$EVLIM" ] && EVALS="$OUT baseVerl"
for T in $EVALS; do
  AD="--adapter runs/$T/final"; [ "$T" = baseVerl ] && AD=""
  if ! { [ -f results/mmmu/$T.jsonl ] && [ -z "$EVLIM" ] && [ "$(wc -l < results/mmmu/$T.jsonl)" -ge 1591 ]; }; then
    echo "$(date -u +%FT%TZ) eval $T mmmu"
    ( . $EVENV/bin/activate; export SAMPLING_PRESET=standard MAXLEN=20480 MAXSEQS=512
      python -c "import common; assert common.SAMPLING == {'temperature': 1.0}, common.SAMPLING"
      ./serve.sh eval
      python evaluate.py run --tag $T --set mmmu $AD --max-tokens $EVTOK $EVLIM 2>&1 | tail -3 | tee -a logs/eval_$T.log
      ./serve.sh stop )
    [ -n "$EVLIM" ] || [ "$(wc -l < results/mmmu/$T.jsonl)" -ge 1591 ] || { echo "eval $T ended incomplete"; false; }
  fi
done
touch $MK.DONE; echo "tierverl done"
