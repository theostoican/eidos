#!/bin/bash
# On the instance: restart tier150.sh after a failure or a stall. tier150.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run continues after its last logged step (since 2026-11-24).
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tier150.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tier150 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tier150.FAILED ] && mv logs/tier150.FAILED "logs/tier150.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tier150 after: $REASON" >> logs/recover.log
tmux new -d -s tier150 "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier150.sh 2>&1 | tee -a logs/tier150.log'"
