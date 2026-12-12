#!/bin/bash
# Rent, check and start one machine of the verl rerun (2026-12-05; copy of launchstd.sh) in ONE call (lesson of 2026-11-25: separate calls left a rented GPU
# idle for hours). For each A100 80GB offer, cheapest first: rent it, add the ssh keys, wait until it runs, measure a
# real Hugging Face download on it (destroy and try the next offer below 20 MB/s or if ssh never comes up), upload the
# bundle, start the bootstrap, and start the watcher (which destroys the instance when the run is done and synced, or
# stops it at the deadline). The API key is read from ~/.vast_api_key and never printed.
#   bash vast/launchverl.sh <bundle-dir> grpo|edas     (bundle-dir holds code.tgz)
# Differences from launchstd.sh: CUDA >= 13.0 drivers (verl's uv.lock pins cu130 wheels), 150 GB disk, verl scripts.
set -uo pipefail
cd ~/eidos/collision_rl; K=$(cat ~/.vast_api_key); UP=$1; ARM=${2:?arm}; HA=vastverl_$ARM
API=https://console.vast.ai/api/v0
log() { echo "$(date -u +%FT%TZ) $*"; }
inst() { curl -s -H "Authorization: Bearer $K" "$API/instances/$1/"; }
destroy() { log "destroying $1: $2"; curl -s -X DELETE -H "Authorization: Bearer $K" "$API/instances/$1/" | head -c 200; echo; }

Q='{"gpu_ram":{"gte":75000},"num_gpus":{"eq":1},"rentable":{"eq":true},"rented":{"eq":false},"reliability2":{"gte":0.93},"cuda_max_good":{"gte":13.0},"disk_space":{"gte":150},"inet_down":{"gte":500},"cpu_ram":{"gte":48000},"cpu_cores_effective":{"gte":8},"duration":{"gte":259200},"dph_total":{"lte":1.2},"type":"on-demand","order":[["dph_total","asc"]],"limit":40}'
OFFERS=$(curl -s -G -H "Authorization: Bearer $K" --data-urlencode "q=$Q" "$API/bundles/" | python3 -c "
import json,sys; d=json.load(sys.stdin)
for o in d.get('offers',[]):
  if not o['gpu_name'].startswith(('A100','H100')) or o.get('host_id')==639771: continue
  print(o['id'], o['gpu_name'].replace(' ','_'), round(o['dph_total'],3), round(o['reliability2'],3), int(o['inet_down']), round(o['duration']/86400,1), o.get('geolocation','').replace(' ',''))" | head -6)
log "offers (id gpu \$/h reliability down_mbps max_days location):"; echo "$OFFERS"
[ -z "$OFFERS" ] && { log "no offer matches; nothing rented"; exit 3; }

while read -r -u 3 OFFER G P REL DN DAYS LOC; do   # offers on fd 3: ssh in the loop would read stdin
  R=$(curl -s -X PUT -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
    -d '{"client_id":"me","image":"vastai/pytorch:cuda-13.0.3-auto","disk":150,"runtype":"ssh_direct ssh_proxy","label":"tierverl-'"$ARM"'-collision-rl"}' \
    "$API/asks/$OFFER/")
  ID=$(echo "$R" | python3 -c "import json,sys; print(json.load(sys.stdin).get('new_contract') or '')" 2>/dev/null)
  [ -z "$ID" ] && { log "offer $OFFER: rent failed: $(echo "$R" | head -c 160)"; continue; }
  echo "$ID" > vast/instance_idverl_$ARM; log "rented $ID ($G, \$$P/h, $LOC, offer lasts $DAYS days)"
  for key in "$(cat ~/.ssh/vast_ed25519.pub)" "<second public key removed>"; do
    curl -s -X POST -H "Authorization: Bearer $K" -H "Content-Type: application/json" -d "{\"ssh_key\": \"$key\"}" "$API/instances/$ID/ssh/" > /dev/null
  done
  HOST=""; PORT=""
  for i in $(seq 1 60); do       # up to 15 min to reach "running"
    read -r ST HOST PORT <<< "$(inst $ID | python3 -c "
import json,sys; d=json.load(sys.stdin); i=d.get('instances',d)
p=(i.get('ports') or {}).get('22/tcp') or [{}]
print(i.get('actual_status'), i.get('public_ipaddr') or '-', p[0].get('HostPort') or '-')" 2>/dev/null)"
    [ "$ST" = running ] && [ "$HOST" != - ] && [ "$PORT" != - ] && break
    sleep 15
  done
  if [ "$ST" != running ]; then destroy $ID "not running after 15 min (status $ST)"; continue; fi
  log "running at $HOST:$PORT"
  python3 - "$HOST" "$PORT" "$HA" <<'EOF'
import re, sys, pathlib
p = pathlib.Path.home() / ".ssh/config"; t = p.read_text()
h = sys.argv[3]; t = re.sub(r"\nHost " + h + r"\n(  .*\n)*", "\n", t)
t = t.rstrip("\n") + f"\n\nHost {h}\n  HostName {sys.argv[1]}\n  Port {sys.argv[2]}\n  User root\n  IdentityFile ~/.ssh/vast_ed25519\n  StrictHostKeyChecking accept-new\n  ServerAliveInterval 30\n"
p.write_text(t)
EOF
  OK=""
  for i in $(seq 1 20); do timeout 30 ssh -o ConnectTimeout=20 $HA true 2>/dev/null && { OK=1; break; }; sleep 15; done
  [ -z "$OK" ] && { destroy $ID "ssh not reachable"; continue; }
  SPEED=$(timeout 90 ssh $HA 'curl -sL -r 0-299999999 -o /dev/null --max-time 60 -w "%{speed_download}" https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/resolve/main/model.safetensors' 2>/dev/null)
  MBS=$(python3 -c "print(int(float('${SPEED:-0}' or 0)/1e6))")
  log "download test: $MBS MB/s"
  [ "$MBS" -lt 20 ] && { destroy $ID "download only $MBS MB/s"; continue; }
  timeout 120 ssh $HA 'mkdir -p /workspace/patch; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /workspace | tail -1' 2>&1 | grep -v "^Welcome\|^Have fun"
  scp -q "$UP/code.tgz" vast/bootstrapverl.sh vast/recoververl.sh $HA:/workspace/patch/ || { destroy $ID "upload failed"; continue; }
  timeout 60 ssh $HA "tmux new -d -s boot 'bash /workspace/patch/bootstrapverl.sh $ARM > /workspace/bootstrap.log 2>&1'; sleep 2; tmux ls" 2>&1 | grep -v "^Welcome\|^Have fun"
  DL=$(date -u -d "+48 hours" +%FT%TZ)
  DEADLINE=$DL nohup bash vast/watchverl.sh $ARM > /dev/null 2>&1 &
  echo $! > vast/watchverl_$ARM.pid
  log "bootstrap started on $ID; watcher PID $(cat vast/watchverl_$ARM.pid), deadline $DL"
  unset K; exit 0
done 3<<< "$OFFERS"
log "no offer worked; nothing left running"; unset K; exit 4
