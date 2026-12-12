#!/bin/bash
# Watches one machine of the verl rerun (2026-12-05; adapted from watchstd.sh). Usage: watchverl.sh grpo|edas
# Every 10 minutes: mirror results and run logs into ~/eidos/collision_rl/remote/ (instance logs go to
# remote/logs_verl_<arm>/). Keeps the GPU working and ends the spend on its own:
#   tierverl.SMOKEFAIL                     -> sync, then STOP the instance for debugging (no retries)  (exit 3)
#   tierverl.DONE                          -> final sync incl. the adapter, then DESTROY the instance  (exit 0)
#   tierverl.FAILED / not running / stalled -> restart tierverl on the instance (it resumes), up to MAXREC times;
#                                            after that, sync and STOP the instance (disk kept)   (exit 1)
#   past the deadline                     -> sync, then STOP it                                   (exit 2)
# "Stalled" = no result row, training-log line or tierverl.log line for 90 minutes (a step can take ~30 min).
# While the bootstrap (tmux session "boot": install, smoke test) runs, only syncing happens.
# The API key is read from ~/.vast_api_key and never printed.
ARM=${1:?usage: watchverl.sh grpo|edas|majvote}
case "$ARM" in grpo) OUT=grpoVerl_s0 ;; edas) OUT=edasVerl_s0 ;; majvote) OUT=majvoteVerl_s0 ;; *) exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd); ID=$(cat "$D/instance_idverl_$ARM"); K=$(cat ~/.vast_api_key); H=vastverl_$ARM
L=~/eidos/collision_rl/remote; R=/workspace/eidos/collision_rl; LL=$L/logs_verl_$ARM; mkdir -p $LL
DEADLINE=$(date -d "${DEADLINE:?set DEADLINE}" +%s); MAXREC=${MAXREC:-4}; REC=0; SSHFAIL=0; LOG=$D/watch_verl_$ARM.log
api() { curl -s -X "$1" -H "Authorization: Bearer $K" -H "Content-Type: application/json" ${3:+-d "$3"} "https://console.vast.ai/api/v0/instances/$ID/$2"; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
sync() {
  rsync -az -e ssh $H:/workspace/bootstrap.log $LL/ 2>/dev/null
  rsync -az -e ssh $H:$R/logs/ $LL/ 2>/dev/null
  rsync -az -e ssh --include='*/' --include='results/**' --include='runs/*/edas_metrics.jsonl' --include='runs/*/final/**' --exclude='runs/*/ckpt/**' \
        --exclude='*' $H:$R/ $L/ 2>/dev/null
}
sync_adapters() {   # the final LoRA adapter (verl's sharded checkpoints stay on the instance)
  rsync -az -e ssh --include='*/' --include='runs/*/final/**' --exclude='runs/*/ckpt/**' --exclude='*' $H:$R/ $L/ 2>/dev/null
}
stop_gpu() { say "stopping instance $ID: $1"; api PUT "" '{"state":"stopped"}' | tee -a "$LOG"; echo >> "$LOG"; }
recover() {
  if [ $REC -ge $MAXREC ]; then sync_adapters; stop_gpu "$1, and $MAXREC restarts already used"; exit 1; fi
  REC=$((REC + 1)); say "recovering ($REC/$MAXREC): $1"
  ssh $H "bash /workspace/patch/recoververl.sh '$1'" >> "$LOG" 2>&1
}
nres() { wc -l < $L/results/mmmu/$1.jsonl 2>/dev/null || echo 0; }
say "watching instance $ID ($ARM; deadline $(date -u -d @$DEADLINE +%FT%TZ), up to $MAXREC restarts)"
while true; do
  sleep 600; sync
  st=$(ssh $H "cd $R 2>/dev/null; ls logs/tierverl.DONE logs/tierverl.FAILED logs/tierverl.SMOKEFAIL 2>/dev/null; tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ';
                 [ -n \"\$(find results logs -type f \\( -name '*.jsonl' -o -name tierverl.log -o -name 'train_*.log' -o -name 'eval_*.log' \\) -mmin -90 2>/dev/null | head -1)\" ] && echo progress || echo STALLED;
                 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sed 's/^/gpu%=/'" 2>/dev/null)
  ok=$?; st=$(echo $st); say "check: ${st:-<nothing>} (ssh rc $ok)"
  if [ $ok -ne 0 ]; then SSHFAIL=$((SSHFAIL + 1)); [ $SSHFAIL -ge 3 ] && say "ssh failing ($SSHFAIL checks in a row)"; continue; fi
  SSHFAIL=0
  if [[ $st == *tierverl.SMOKEFAIL* ]]; then sync; stop_gpu "smoke test failed; debug on the instance"; exit 3; fi
  if [[ $st == *tierverl.DONE* ]]; then
    sync; sync_adapters; sync
    ok2=1
    [ -f $LL/tierverl.DONE ] && [ -f $L/runs/$OUT/final/adapter_model.safetensors ] && [ "$(nres $OUT)" -ge 1591 ] || ok2=0
    if [ $ok2 = 1 ]; then say "tierverl $ARM done; destroying $ID"; api DELETE "" | tee -a "$LOG"; echo >> "$LOG"; exit 0; fi
    stop_gpu "DONE seen but local copy incomplete"; exit 1
  fi
  if [[ $st == *boot* ]]; then :   # bootstrap (install, smoke test) still running: never intervene
  elif [[ $st == *tierverl.FAILED* ]]; then recover "tierverl failed"
  elif [[ $st != *tierverl* ]] && [[ $st != *boot* ]]; then recover "tierverl not running"
  elif [[ $st == *STALLED* ]] && [[ $st != *boot* ]]; then recover "no progress for 90 min"; fi
  if [ $(date +%s) -gt $DEADLINE ]; then sync_adapters; stop_gpu "deadline reached"; exit 2; fi
done
