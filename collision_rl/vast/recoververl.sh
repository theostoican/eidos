#!/bin/bash
# On the instance (verl rerun, 2026-12-05; adapted from recoverstd.sh): restart tierverl.sh (it reads its reward from
# logs/verl.arm) after a failure or a stall. Training resumes from verl's last checkpoint (trainer.resume_mode=auto,
# saved every 20 steps); a finished adapter or finished evaluation questions are not redone.
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON=3.12
cd /workspace/eidos/collision_rl
REASON=$(cat logs/tierverl.FAILED 2>/dev/null || echo "$1")
tmux kill-session -t tierverl 2>/dev/null; pkill -f "[v]erl.trainer.main_ppo"; pkill -f "[e]valuate.py run"
./serve.sh stop; /workspace/verl/.venv/bin/ray stop --force > /dev/null 2>&1
pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM::"; pkill -9 -f "[r]aylet"; pkill -9 -f "[v]erl.trainer.main_ppo"; sleep 5
[ -f logs/tierverl.FAILED ] && mv logs/tierverl.FAILED "logs/tierverl.FAILED.$(date +%s)"
echo "$(date -u +%FT%TZ) restarted tierverl after: $REASON" >> logs/recover.log
tmux new -d -s tierverl "bash -lc 'export PATH=\$HOME/.local/bin:\$PATH UV_PYTHON=3.12; . /workspace/venv/bin/activate; cd /workspace/eidos/collision_rl; ./tierverl.sh 2>&1 | tee -a logs/tierverl.log'"
