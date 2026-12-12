#!/bin/bash
# On the instance: restart tiermmmu.sh after a failure or a stall. tiermmmu.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run starts again from step 0.
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tiermmmu.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tiermmmu 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tiermmmu.FAILED ] && mv logs/tiermmmu.FAILED "logs/tiermmmu.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tiermmmu after: $REASON" >> logs/recover.log
tmux new -d -s tiermmmu "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tiermmmu.sh 2>&1 | tee -a logs/tiermmmu.log'"
