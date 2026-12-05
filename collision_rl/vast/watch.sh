#!/bin/bash
# Watches the Tier 1 instance from this machine. Every 10 minutes: mirror results, training logs and run logs into
# ~/eidos/collision_rl/remote/. Keeps the GPU working and ends the spend on its own:
#   tier1.DONE                                   -> final sync incl. adapters, then DESTROY the instance   (exit 0)
#   tier1.FAILED / tier1 not running / stalled   -> restart tier1 on the instance (it resumes), up to MAXREC times;
#                                                   after that, sync and STOP the instance (disk kept)    (exit 1)
#   past the deadline                            -> sync, then STOP it                                    (exit 2)
# "Stalled" = tier1 is running but no result row, training step or tier1.log line was written for 45 minutes.
ID=$(cat "$(dirname "$0")/instance_id"); K=$(cat ~/.vast_api_key)
L=~/eidos/collision_rl/remote; R=/workspace/eidos/collision_rl; mkdir -p $L
DEADLINE=$(date -d "${DEADLINE:-2026-11-12T05:00:00Z}" +%s); MAXREC=${MAXREC:-4}; REC=0; SSHFAIL=0; LOG=$(dirname "$0")/watch.log
api() { curl -s -X "$1" -H "Authorization: Bearer $K" -H "Content-Type: application/json" ${3:+-d "$3"} "https://console.vast.ai/api/v0/instances/$ID/$2"; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
sync() {
  rsync -az -e ssh vast:/workspace/bootstrap.log $L/ 2>/dev/null
  rsync -az -e ssh --include='*/' --include='results/**' --include='logs/**' --include='runs/*/log.jsonl' --include='runs/*/config.json' \
        --exclude='*' vast:$R/ $L/ 2>/dev/null
}
sync_adapters() {   # final adapters and the step-60 adapters of the 200-step runs (~70 MB each)
  rsync -az -e ssh --include='*/' --include='runs/*/final/**' --include='runs/*/adapters/*_s60/**' --exclude='*' vast:$R/ $L/ 2>/dev/null
}
stop_gpu() { say "stopping instance $ID: $1"; api PUT "" '{"state":"stopped"}' | tee -a "$LOG"; echo >> "$LOG"; }
recover() {
  if [ $REC -ge $MAXREC ]; then sync_adapters; stop_gpu "$1, and $MAXREC restarts already used"; exit 1; fi
  REC=$((REC + 1)); say "recovering ($REC/$MAXREC): $1"
  ssh vast "bash /workspace/patch/recover.sh '$1'" >> "$LOG" 2>&1
}
say "watching instance $ID (deadline $(date -u -d @$DEADLINE +%FT%TZ), up to $MAXREC restarts)"
while true; do
  sleep 600; sync
  st=$(ssh vast "cd $R 2>/dev/null; ls logs/tier1.DONE logs/tier1.FAILED 2>/dev/null; tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ';
                 [ -n \"\$(find results runs logs/tier1.log -type f \\( -name '*.jsonl' -o -name tier1.log \\) -mmin -45 2>/dev/null | head -1)\" ] && echo progress || echo STALLED;
                 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sed 's/^/gpu%=/'" 2>/dev/null)
  ok=$?; st=$(echo $st); say "check: ${st:-<nothing>} (ssh rc $ok)"
  if [ $ok -ne 0 ]; then SSHFAIL=$((SSHFAIL + 1)); [ $SSHFAIL -ge 3 ] && say "ssh failing ($SSHFAIL checks in a row)"; continue; fi
  SSHFAIL=0
  if [[ $st == *tier1.DONE* ]]; then
    sync; sync_adapters; sync
    if [ -f $L/logs/tier1.DONE ]; then say "tier 1 done; destroying $ID"; api DELETE "" | tee -a "$LOG"; echo; exit 0; fi
    stop_gpu "DONE seen but local copy incomplete"; exit 1
  fi
  if [[ $st == *tier1.FAILED* ]]; then recover "tier1 failed"
  elif [[ $st != *tier1* ]] && [[ $st != *boot* ]]; then recover "tier1 not running"
  elif [[ $st == *STALLED* ]]; then recover "no progress for 45 min"; fi
  if [ $(date +%s) -gt $DEADLINE ]; then sync_adapters; stop_gpu "deadline reached"; exit 2; fi
done
