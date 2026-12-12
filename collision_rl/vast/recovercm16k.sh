#!/bin/bash
# On the instance: restart tiercm16k.sh after a failure or a stall. tiercm16k.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run continues after its last logged step (since 2026-11-24).
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tiercm16k.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tiercm16k 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tiercm16k.FAILED ] && mv logs/tiercm16k.FAILED "logs/tiercm16k.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tiercm16k after: $REASON" >> logs/recover.log
tmux new -d -s tiercm16k "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tiercm16k.sh 2>&1 | tee -a logs/tiercm16k.log'"
