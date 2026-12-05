#!/bin/bash
# On the instance: once the D-FUSEr seed-0 run has saved its final adapter, restart tier1.sh with the updated scripts.
cd /workspace/eidos/collision_rl
until [ -f runs/dfuser/final/adapter_config.json ]; do sleep 15; done
sleep 3
cp /workspace/patch/evaluate.py.new evaluate.py.tmp && mv evaluate.py.tmp evaluate.py
cp /workspace/patch/serve.sh.new serve.sh.tmp && chmod +x serve.sh.tmp && mv serve.sh.tmp serve.sh
cp /workspace/patch/tier1.sh.new tier1.sh.tmp && chmod +x tier1.sh.tmp && mv tier1.sh.tmp tier1.sh
tmux kill-session -t tier1; pkill -f "[t]rain.py --arm"; sleep 5
tmux new -d -s tier1 "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier1.sh 2>&1 | tee -a logs/tier1.log'"
echo "swapped at $(date -u +%FT%TZ)" >> logs/swap.log
