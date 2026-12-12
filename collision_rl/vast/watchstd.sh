#!/bin/bash
# Watches one machine of the standard-recipe rerun (2026-11-28; adapted from watch150.sh). Usage: watchstd.sh grpo|collision|dfuser
# Every 10 minutes: mirror results and run logs into ~/eidos/collision_rl/remote/ (instance logs go to
# remote/logs_std_<arm>/). Keeps the GPU working and ends the spend on its own:
#   tierstd.DONE                           -> final sync incl. adapters, then DESTROY the instance  (exit 0)
#   tierstd.FAILED / not running / stalled -> restart tierstd on the instance (it resumes), up to MAXREC times;
#                                            after that, sync and STOP the instance (disk kept)   (exit 1)
#   past the deadline                     -> sync, then STOP it                                   (exit 2)
# "Stalled" = no result row, training step or tierstd.log line for 90 minutes (a step of the 4x batch can take ~30 min).
# The API key is read from ~/.vast_api_key and never printed.
ARM=${1:?usage: watchstd.sh grpo|collision|dfuser}
case "$ARM" in grpo) OUT=grpoStd_s0 ;; collision) OUT=collisionminStd_s0 ;; dfuser) OUT=dfuserStd_s0 ;; *) exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd); ID=$(cat "$D/instance_idstd_$ARM"); K=$(cat ~/.vast_api_key); H=vaststd_$ARM
L=~/eidos/collision_rl/remote; R=/workspace/eidos/collision_rl; LL=$L/logs_std_$ARM; mkdir -p $LL
DEADLINE=$(date -d "${DEADLINE:?set DEADLINE}" +%s); MAXREC=${MAXREC:-4}; REC=0; SSHFAIL=0; LOG=$D/watch_std_$ARM.log
api() { curl -s -X "$1" -H "Authorization: Bearer $K" -H "Content-Type: application/json" ${3:+-d "$3"} "https://console.vast.ai/api/v0/instances/$ID/$2"; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
sync() {
  rsync -az -e ssh $H:/workspace/bootstrap.log $LL/ 2>/dev/null
  rsync -az -e ssh $H:$R/logs/ $LL/ 2>/dev/null
  rsync -az -e ssh --include='*/' --include='results/**' --include='runs/*/log.jsonl' --include='runs/*/config*.json' --include='runs/*/final/**' \
        --exclude='*' $H:$R/ $L/ 2>/dev/null
}
sync_adapters() {   # final adapter and the kept checkpoints of steps 20 and 40
  rsync -az -e ssh --include='*/' --include='runs/*/final/**' --include="runs/$OUT/adapters/*_s20/**" \
        --include="runs/$OUT/adapters/*_s40/**" --exclude='*' $H:$R/ $L/ 2>/dev/null
}
stop_gpu() { say "stopping instance $ID: $1"; api PUT "" '{"state":"stopped"}' | tee -a "$LOG"; echo >> "$LOG"; }
recover() {
  if [ $REC -ge $MAXREC ]; then sync_adapters; stop_gpu "$1, and $MAXREC restarts already used"; exit 1; fi
  REC=$((REC + 1)); say "recovering ($REC/$MAXREC): $1"
  ssh $H "bash /workspace/patch/recoverstd.sh '$1'" >> "$LOG" 2>&1
}
nres() { wc -l < $L/results/mmmu/$1.jsonl 2>/dev/null || echo 0; }
say "watching instance $ID ($ARM; deadline $(date -u -d @$DEADLINE +%FT%TZ), up to $MAXREC restarts)"
while true; do
  sleep 600; sync
  st=$(ssh $H "cd $R 2>/dev/null; ls logs/tierstd.DONE logs/tierstd.FAILED 2>/dev/null; tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ';
                 [ -n \"\$(find results runs logs/tierstd.log -type f \\( -name '*.jsonl' -o -name tierstd.log \\) -mmin -90 2>/dev/null | head -1)\" ] && echo progress || echo STALLED;
                 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | sed 's/^/gpu%=/'" 2>/dev/null)
  ok=$?; st=$(echo $st); say "check: ${st:-<nothing>} (ssh rc $ok)"
  if [ $ok -ne 0 ]; then SSHFAIL=$((SSHFAIL + 1)); [ $SSHFAIL -ge 3 ] && say "ssh failing ($SSHFAIL checks in a row)"; continue; fi
  SSHFAIL=0
  if [[ $st == *tierstd.DONE* ]]; then
    sync; sync_adapters; sync
    ok2=1
    [ -f $LL/tierstd.DONE ] && [ -f $L/runs/$OUT/final/adapter_model.safetensors ] && [ "$(nres $OUT)" -ge 1591 ] || ok2=0
    [ "$ARM" = grpo ] && [ "$(nres baseStd)" -lt 1591 ] && ok2=0
    if [ $ok2 = 1 ]; then say "tierstd $ARM done; destroying $ID"; api DELETE "" | tee -a "$LOG"; echo >> "$LOG"; exit 0; fi
    stop_gpu "DONE seen but local copy incomplete"; exit 1
  fi
  if [[ $st == *tierstd.FAILED* ]]; then recover "tierstd failed"
  elif [[ $st != *tierstd* ]] && [[ $st != *boot* ]]; then recover "tierstd not running"
  elif [[ $st == *STALLED* ]] && [[ $st != *boot* ]]; then recover "no progress for 90 min"; fi
  if [ $(date +%s) -gt $DEADLINE ]; then sync_adapters; stop_gpu "deadline reached"; exit 2; fi
done
