#!/bin/bash
# Copy of watchcm16k.sh for the 150-step GRPO and D-FUSEr continuation (2026-11-27). Watches its instance from this machine (same logic as watch.sh for Tier 1). Every 10 minutes: mirror results
# and run logs (and each finished adapter, since 2026-11-24) into ~/eidos/collision_rl/remote/ (instance logs go to remote/logs_tier150/, so Tier 1's logs are kept).
# Keeps the GPU working and ends the spend on its own:
#   tier150.DONE                                    -> final sync incl. adapters, then DESTROY the instance  (exit 0)
#   tier150.FAILED / not running / stalled          -> restart tier150 on the instance (it resumes), up to MAXREC times;
#                                                     after that, sync and STOP the instance (disk kept)   (exit 1)
#   past the deadline                              -> sync, then STOP it                                   (exit 2)
# "Stalled" = no result row, training step or tier150.log line written for 45 minutes.
# The API key is read from ~/.vast_api_key and never printed.
D=$(cd "$(dirname "$0")" && pwd); ID=$(cat "$D/instance_id150"); K=$(cat ~/.vast_api_key)
L=~/eidos/collision_rl/remote; R=/workspace/eidos/collision_rl; mkdir -p $L/logs_tier150
DEADLINE=$(date -d "${DEADLINE:?set DEADLINE}" +%s); MAXREC=${MAXREC:-4}; REC=0; SSHFAIL=0; LOG=$D/watch_tier150.log
api() { curl -s -X "$1" -H "Authorization: Bearer $K" -H "Content-Type: application/json" ${3:+-d "$3"} "https://console.vast.ai/api/v0/instances/$ID/$2"; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
sync() {
  rsync -az -e ssh vast150:/workspace/bootstrap.log $L/logs_tier150/ 2>/dev/null
  rsync -az -e ssh vast150:$R/logs/ $L/logs_tier150/ 2>/dev/null
  rsync -az -e ssh --include='*/' --include='results/**' --include='runs/*/log.jsonl' --include='runs/*/config*.json' --include='runs/*/final/**' \
        --exclude='*' vast150:$R/ $L/ 2>/dev/null
}
sync_adapters() {   # final adapters (~70 MB each) and the kept checkpoints of steps 80-140
  rsync -az -e ssh --include='*/' --include='runs/*/final/**' --include='runs/*150_s0/adapters/*_s80/**' \
        --include='runs/*150_s0/adapters/*_s100/**' --include='runs/*150_s0/adapters/*_s120/**' \
        --include='runs/*150_s0/adapters/*_s140/**' --exclude='*' vast150:$R/ $L/ 2>/dev/null
}
stop_gpu() { say "stopping instance $ID: $1"; api PUT "" '{"state":"stopped"}' | tee -a "$LOG"; echo >> "$LOG"; }
recover() {
  if [ $REC -ge $MAXREC ]; then sync_adapters; stop_gpu "$1, and $MAXREC restarts already used"; exit 1; fi
  REC=$((REC + 1)); say "recovering ($REC/$MAXREC): $1"
  ssh vast150 "bash /workspace/patch/recover150.sh '$1'" >> "$LOG" 2>&1
}
say "watching instance $ID (deadline $(date -u -d @$DEADLINE +%FT%TZ), up to $MAXREC restarts)"
while true; do
  sleep 600; sync
  st=$(ssh vast150 "cd $R 2>/dev/null; ls logs/tier150.DONE logs/tier150.FAILED 2>/dev/null; tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ';
                 [ -n \"\$(find results runs logs/tier150.log -type f \\( -name '*.jsonl' -o -name tier150.log \\) -mmin -45 2>/dev/null | head -1)\" ] && echo progress || echo STALLED;
                 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sed 's/^/gpu%=/'" 2>/dev/null)
  ok=$?; st=$(echo $st); say "check: ${st:-<nothing>} (ssh rc $ok)"
  if [ $ok -ne 0 ]; then SSHFAIL=$((SSHFAIL + 1)); [ $SSHFAIL -ge 3 ] && say "ssh failing ($SSHFAIL checks in a row)"; continue; fi
  SSHFAIL=0
  if [[ $st == *tier150.DONE* ]]; then
    sync; sync_adapters; sync
    # both runs' final adapters and complete result files must be here
    if [ -f $L/logs_tier150/tier150.DONE ] && [ -f $L/runs/grpoM16k150_s0/final/adapter_model.safetensors ] && \
       [ -f $L/runs/dfuserM16k150_s0/final/adapter_model.safetensors ] && \
       [ "$(wc -l < $L/results/mmmu/grpoM16k150_s0.jsonl 2>/dev/null || echo 0)" -ge 1591 ] && \
       [ "$(wc -l < $L/results/mmmu/dfuserM16k150_s0.jsonl 2>/dev/null || echo 0)" -ge 1591 ] && \
       [ "$(wc -l < $L/results/mmmu/grpoM16k150at100_s0.jsonl 2>/dev/null || echo 0)" -ge 1591 ]; then
      say "tier150 done; destroying $ID"; api DELETE "" | tee -a "$LOG"; echo >> "$LOG"; exit 0
    fi
    stop_gpu "DONE seen but local copy incomplete"; exit 1
  fi
  if [[ $st == *tier150.FAILED* ]]; then recover "tier150 failed"
  elif [[ $st != *tier150* ]] && [[ $st != *boot* ]]; then recover "tier150 not running"
  elif [[ $st == *STALLED* ]] && [[ $st != *boot* ]]; then recover "no progress for 45 min"; fi
  if [ $(date +%s) -gt $DEADLINE ]; then sync_adapters; stop_gpu "deadline reached"; exit 2; fi
done
