#!/bin/bash
# On the instance: restart tier1.sh after a failure or a stall. tier1.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run starts again from step 0.
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tier1.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tier1 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tier1.FAILED ] && mv logs/tier1.FAILED "logs/tier1.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tier1 after: $REASON" >> logs/recover.log
tmux new -d -s tier1 "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier1.sh 2>&1 | tee -a logs/tier1.log'"
