#!/bin/bash
# On the instance: restart tier16k.sh after a failure or a stall. tier16k.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run continues after its last logged step (since 2026-11-24).
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tier16k.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tier16k 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tier16k.FAILED ] && mv logs/tier16k.FAILED "logs/tier16k.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tier16k after: $REASON" >> logs/recover.log
tmux new -d -s tier16k "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tier16k.sh 2>&1 | tee -a logs/tier16k.log'"
