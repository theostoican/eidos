#!/bin/bash
# On the instance: restart tier4k.sh after a failure or a stall. tier4k.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run starts again from step 0.
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tier4k.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tier4k 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tier4k.FAILED ] && mv logs/tier4k.FAILED "logs/tier4k.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tier4k after: $REASON" >> logs/recover.log
tmux new -d -s tier4k "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier4k.sh 2>&1 | tee -a logs/tier4k.log'"
