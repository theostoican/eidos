#!/usr/bin/env python
"""Adds EDAS to a verl v0.10.0 checkout (tag v0.10.0, commit 769b3e6). Idempotent; every edit asserts its anchor.
  python verlrun/patch_verl.py /workspace/verl
1. core_algos.py: append verlrun/edas_verl.py (the official EDAS code, verbatim, plus a registered "edas" estimator)
   and verlrun/majvote_verl.py (Tang et al.'s majority-voting objective, registered as "majvote"; added 2026-12-07).
2. trainer_utils.compute_advantage: pass non_tensor_batch to "edas" as it already does for "gdpo".
3. v1/trainer_base._compute_advantage: when the estimator is "edas" or "majvote", also fetch each answer's extra_fields from the
   TransferQueue and copy the reward function's accuracy / answer_pred / format out of extra_fields["reward_extra_info"]
   into non_tensor_batch (v0.10.0 fetches a fixed field list there; with rewards computed while sampling, as the group
   filter requires, the reward function's extra outputs live only in extra_fields).
4. reward_loop naive manager: pass the response length to the reward function in extra_info, so an answer cut off at
   the token limit is scored as unparsed, as in our own loop (finish_reason "length" -> no answer).
GRPO runs use the same patched checkout; edits 1-3 do nothing unless adv_estimator is edas or majvote, and edit 4 only adds two
extra_info entries that our reward function reads."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]); here = pathlib.Path(__file__).resolve().parent


def edit(rel, old, new):
    p = root / rel; t = p.read_text()
    if new in t: print("already patched:", rel); return
    assert t.count(old) == 1, f"{rel}: anchor found {t.count(old)} times"
    p.write_text(t.replace(old, new)); print("patched:", rel)


p = root / "verl/trainer/ppo/core_algos.py"; t = p.read_text()
if "compute_edas_outcome_advantage" in t: print("already patched: core_algos.py")
else: p.write_text(t + (here / "edas_verl.py").read_text()); print("patched: core_algos.py"); t = p.read_text()
if "compute_majvote_outcome_advantage" in t: print("already patched: core_algos.py (majvote)")
else: p.write_text(t + (here / "majvote_verl.py").read_text()); print("patched: core_algos.py (majvote)")

edit("verl/trainer/ppo/trainer_utils.py",
     'if adv_estimator in (AdvantageEstimator.GDPO, "gdpo"):',
     'if adv_estimator in (AdvantageEstimator.GDPO, "gdpo", "edas", "majvote"):  # collision_rl: EDAS / majvote read reward fields')

A = '        data.batch["token_level_scores"] = data.batch["rm_scores"]\n' \
    '        data.non_tensor_batch["uid"] = np.array(data.batch.pop("uid").tolist(), dtype=object)\n'
edit("verl/trainer/ppo/v1/trainer_base.py", A, A +
     '        if _edas_keys:  # collision_rl: EDAS reads the reward function\'s extra outputs\n'
     '            _ef = [e.get("reward_extra_info", {}) if isinstance(e, dict) else {} for e in data.batch.pop("extra_fields").tolist()]\n'
     '            for _k in _edas_keys:\n'
     '                data.non_tensor_batch[_k] = np.array([e.get(_k) for e in _ef], dtype=object)\n')
B = '        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob"]\n'
edit("verl/trainer/ppo/v1/trainer_base.py", B, B +
     '        _edas_keys = ["accuracy", "answer_pred", "format"] if str(self.config.algorithm.adv_estimator) in ("edas", "majvote") else []\n'
     '        fields = fields + (["extra_fields"] if _edas_keys else [])  # collision_rl\n')

C = '        extra_info["rollout_reward_scores"] = rollout_reward_scores\n'
edit("verl/experimental/reward_loop/reward_manager/naive.py", C, C +
     '        extra_info["valid_response_length"] = int(valid_response_length)  # collision_rl\n'
     '        extra_info["response_width"] = int(response_length)  # collision_rl\n')
