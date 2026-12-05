#!/bin/bash
# On the instance (standard-recipe rerun, copy of recover150.sh): restart tierstd.sh (it reads its reward from logs/std.arm) after a failure or a stall. tierstd.sh resumes: finished training runs and evaluated
# questions are skipped; a half-finished training run continues after its last logged step (since 2026-11-24).
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tierstd.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tierstd 2>/dev/null; pkill -f "[t]rain.py --arm"; pkill -f "[e]valuate.py run"
./serve.sh stop; pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[t]rain.py --arm"; sleep 5
[ -f logs/tierstd.FAILED ] && mv logs/tierstd.FAILED "logs/tierstd.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tierstd after: $REASON" >> logs/recover.log
tmux new -d -s tierstd "bash -lc '. /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tierstd.sh 2>&1 | tee -a logs/tierstd.log'"
