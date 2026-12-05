#!/bin/bash
# Watches the 16k-run instance from this machine (same logic as watch.sh for Tier 1). Every 10 minutes: mirror results
# and run logs (and each finished adapter, since 2026-11-24) into ~/eidos/collision_rl/remote/ (instance logs go to remote/logs_tier16k/, so Tier 1's logs are kept).
# Keeps the GPU working and ends the spend on its own:
#   tier16k.DONE                                    -> final sync incl. adapters, then DESTROY the instance  (exit 0)
#   tier16k.FAILED / not running / stalled          -> restart tier16k on the instance (it resumes), up to MAXREC times;
#                                                     after that, sync and STOP the instance (disk kept)   (exit 1)
#   past the deadline                              -> sync, then STOP it                                   (exit 2)
# "Stalled" = no result row, training step or tier16k.log line written for 45 minutes.
# The API key is read from ~/.vast_api_key and never printed.
D=$(cd "$(dirname "$0")" && pwd); ID=$(cat "$D/instance_id16k"); K=$(cat ~/.vast_api_key)
L=~/eidos/collision_rl/remote; R=/workspace/eidos/collision_rl; mkdir -p $L/logs_tier16k
DEADLINE=$(date -d "${DEADLINE:?set DEADLINE}" +%s); MAXREC=${MAXREC:-4}; REC=0; SSHFAIL=0; LOG=$D/watch_tier16k.log
api() { curl -s -X "$1" -H "Authorization: Bearer $K" -H "Content-Type: application/json" ${3:+-d "$3"} "https://console.vast.ai/api/v0/instances/$ID/$2"; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
sync() {
  rsync -az -e ssh vast16:/workspace/bootstrap.log $L/logs_tier16k/ 2>/dev/null
  rsync -az -e ssh vast16:$R/logs/ $L/logs_tier16k/ 2>/dev/null
  rsync -az -e ssh --include='*/' --include='results/**' --include='runs/*/log.jsonl' --include='runs/*/config*.json' --include='runs/*/final/**' \
        --exclude='*' vast16:$R/ $L/ 2>/dev/null
}
sync_adapters() {   # final adapters (~70 MB each)
  rsync -az -e ssh --include='*/' --include='runs/*/final/**' --exclude='*' vast16:$R/ $L/ 2>/dev/null
}
stop_gpu() { say "stopping instance $ID: $1"; api PUT "" '{"state":"stopped"}' | tee -a "$LOG"; echo >> "$LOG"; }
recover() {
  if [ $REC -ge $MAXREC ]; then sync_adapters; stop_gpu "$1, and $MAXREC restarts already used"; exit 1; fi
  REC=$((REC + 1)); say "recovering ($REC/$MAXREC): $1"
  ssh vast16 "bash /workspace/patch/recover16k.sh '$1'" >> "$LOG" 2>&1
}
say "watching instance $ID (deadline $(date -u -d @$DEADLINE +%FT%TZ), up to $MAXREC restarts)"
while true; do
  sleep 600; sync
  st=$(ssh vast16 "cd $R 2>/dev/null; ls logs/tier16k.DONE logs/tier16k.FAILED 2>/dev/null; tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ';
                 [ -n \"\$(find results runs logs/tier16k.log -type f \\( -name '*.jsonl' -o -name tier16k.log \\) -mmin -45 2>/dev/null | head -1)\" ] && echo progress || echo STALLED;
                 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sed 's/^/gpu%=/'" 2>/dev/null)
  ok=$?; st=$(echo $st); say "check: ${st:-<nothing>} (ssh rc $ok)"
  if [ $ok -ne 0 ]; then SSHFAIL=$((SSHFAIL + 1)); [ $SSHFAIL -ge 3 ] && say "ssh failing ($SSHFAIL checks in a row)"; continue; fi
  SSHFAIL=0
  if [[ $st == *tier16k.DONE* ]]; then
    sync; sync_adapters; sync
    if [ -f $L/logs_tier16k/tier16k.DONE ] && [ $(ls $L/runs/*M16k_s0/final/adapter_config.json 2>/dev/null | wc -l) -ge 3 ]; then
      say "tier16k done; destroying $ID"; api DELETE "" | tee -a "$LOG"; echo >> "$LOG"; exit 0
    fi
    stop_gpu "DONE seen but local copy incomplete"; exit 1
  fi
  if [[ $st == *tier16k.FAILED* ]]; then recover "tier16k failed"
  elif [[ $st != *tier16k* ]] && [[ $st != *boot* ]]; then recover "tier16k not running"
  elif [[ $st == *STALLED* ]] && [[ $st != *boot* ]]; then recover "no progress for 45 min"; fi
  if [ $(date +%s) -gt $DEADLINE ]; then sync_adapters; stop_gpu "deadline reached"; exit 2; fi
done
