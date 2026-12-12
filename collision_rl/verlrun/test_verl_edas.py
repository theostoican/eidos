#!/usr/bin/env python
"""Checks, inside the patched verl environment, before any training (run by tierverl.sh):
1. the registered "edas" estimator equals an independent implementation of the EDAS rule (paper/README formula,
   unparsed answers = one wrong class "") on random groups, with and without std normalisation;
2. "edas" raises if the reward fields are missing (no silent fallback to GRPO);
3. "grpo" in verl with norm_adv_by_std_in_grpo=False is reward minus the group mean (Dr. GRPO);
4. the reward function: correct / wrong / unparsed / cut-off answers."""
import math, os, random, sys, tempfile
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["EDAS_METRICS"] = os.path.join(tempfile.mkdtemp(), "m.jsonl")
from verl.trainer.ppo import core_algos  # noqa: E402
from reward import compute_score  # noqa: E402


class Cfg(dict):
    def get(self, k, d=None): return dict.get(self, k, d)


def reference(rewards, uids, acc, ans, norm, alpha=0.4, beta=0.2, kappa=2.0, eps=1e-6):
    groups = defaultdict(list)
    for i, u in enumerate(uids): groups[u].append(i)
    adv = [0.0] * len(rewards)
    for u, ix in groups.items():
        r = torch.tensor([rewards[i] for i in ix]); m = r.mean().item(); s = r.std().item()
        for i in ix: adv[i] = (rewards[i] - m) / (s + eps) if norm else rewards[i] - m
        w = [i for i in ix if acc[i] == 0.0]; N = len(w)
        if N <= 1: continue
        cnt = Counter(ans[i].strip().lower() for i in w); K = len(cnt); base = sum(abs(adv[i]) for i in w) / N
        H = sum(-(c / N) * math.log(c / N) for c in cnt.values())
        for i in w:
            d = -beta * base if K == 1 else alpha * base * (-math.log(cnt[ans[i].strip().lower()] / N) - H) / math.log(N)
            adv[i] = adv[i] + math.copysign(min(abs(d), abs(adv[i]) / kappa), d)
    return adv


rng = random.Random(0); fn = core_algos.get_adv_estimator_fn("edas"); L = 5
for trial in range(300):
    G = 8; ng = rng.randint(1, 6); uids, acc, ans, rew = [], [], [], []
    for g in range(ng):
        gold = rng.choice("ABCD"); pool = rng.sample("ABCDEFGHIJ", rng.randint(1, 4)) + [""]
        for _ in range(G):
            a = gold if rng.random() < rng.random() else rng.choice(pool)
            uids.append(f"u{g}"); ans.append(a); acc.append(float(a == gold)); rew.append(float(a == gold))
    tl = torch.zeros(len(rew), L); tl[:, -1] = torch.tensor(rew); mask = torch.ones(len(rew), L)
    for norm in (False, True):
        out, _ = fn(token_level_rewards=tl.clone(), response_mask=mask, index=np.array(uids, dtype=object),
                    config=Cfg(norm_adv_by_std_in_grpo=norm),
                    non_tensor_batch={"accuracy": np.array(acc, dtype=object), "answer_pred": np.array(ans, dtype=object),
                                      "format": np.array([1.0] * len(acc), dtype=object)})
        ref = reference(rew, uids, acc, ans, norm)
        err = max(abs(out[i, 0].item() - ref[i]) for i in range(len(ref)))
        assert err < 1e-5, (trial, norm, err)
print("1. edas estimator matches the reference rule on 300 random batches (both normalisations); mathruler:",
      core_algos._HAS_MATHRULER)

try:
    fn(token_level_rewards=tl, response_mask=mask, index=np.array(uids, dtype=object), config=Cfg(), non_tensor_batch={})
    raise SystemExit("edas did not raise without reward fields")
except ValueError:
    print("2. edas raises when the reward fields are missing")

g = core_algos.get_adv_estimator_fn("grpo")
out, _ = g(token_level_rewards=tl, response_mask=mask, index=np.array(uids, dtype=object), norm_adv_by_std_in_grpo=False)
ref = reference(rew, uids, [1.0] * len(rew), ans, False)
assert max(abs(out[i, 0].item() - ref[i]) for i in range(len(ref))) < 1e-6
print("3. verl grpo with norm_adv_by_std_in_grpo=False = reward minus group mean")

ok = lambda s, gt, n=4, v=100, M=16384: compute_score("mmmu_train", s, gt, {"n_options": n, "valid_response_length": v}, M)
assert ok("... Answer: B", "B")["score"] == 1.0 and ok("... Answer: B", "B")["answer_pred"] == "B"
assert ok("... Answer: C", "B")["score"] == 0.0 and ok("... Answer: C", "B")["answer_pred"] == "C"
assert ok("no letter here", "B") == {"score": 0.0, "accuracy": 0.0, "answer_pred": "", "format": 1.0, "truncated": 0.0}
assert ok("... Answer: B", "B", v=16384)["score"] == 0.0 and ok("... Answer: B", "B", v=16384)["answer_pred"] == ""
assert ok("... Answer: E", "B", n=4)["answer_pred"] != "E"
print("4. reward: correct / wrong / unparsed / cut-off answers scored as in train.py")


# 5. majvote (Tang et al.): independent reference that enumerates every random tie-break (all orders of the distinct
# answers; the vote goes to the first answer in the order with the most votes) instead of counting tied answers
import itertools
def mv_ref(ans, acc):
    corr = {a for a, c in zip(ans, acc) if c == 1.0}
    def p(xs):
        if not xs: return 0.0
        cls = sorted(set(xs)); wins = [max(order, key=xs.count) for order in itertools.permutations(cls)]
        return sum(w in corr for w in wins) / len(wins)
    full = p(ans)
    return [2.0 * (full - p(ans[:i] + ans[i + 1:])) for i in range(len(ans))]
mv = core_algos.get_adv_estimator_fn("majvote")
# hand cases (8 answers, +-1 rewards): clear majority -> no answer decides the vote -> all zero
for a, c, want in [(list("BBBBBACD"), [1]*5 + [0]*3, [0.0]*8),
                   (list("BBBAAACD"), [1]*3 + [0]*5, [1.0]*3 + [-1.0]*3 + [0.0, 0.0]),  # B/A tie: dropping a B -> A wins
                   (list("BBBBAAAC"), [1]*4 + [0]*4, [1.0]*4 + [0.0]*4),                 # B by one: dropping a B -> tie
                   (["", "", "", "B", "B", "A", "C", "D"], [0, 0, 0, 1, 1, 0, 0, 0], [-1.0]*3 + [0.0]*5)]:  # "no answer" wins; dropping one -> tie with B
    tl = torch.zeros(8, L); mask = torch.ones(8, L)
    out, _ = mv(token_level_rewards=tl, response_mask=mask, index=np.array(["u"] * 8, dtype=object), config=Cfg(),
                non_tensor_batch={"accuracy": np.array([float(x) for x in c], dtype=object), "answer_pred": np.array(a, dtype=object)})
    got = [round(out[i, 0].item(), 6) for i in range(8)]
    assert got == [round(w, 6) for w in want] == [round(x, 6) for x in mv_ref(a, [float(x) for x in c])], (a, got, want)
for trial in range(300):
    uids, acc, ans = [], [], []
    for g in range(rng.randint(1, 6)):
        gold = rng.choice("ABCD"); pool = rng.sample("ABCDEFGHIJ", rng.randint(1, 4)) + [""]
        for _ in range(8):
            a = gold if rng.random() < rng.random() else rng.choice(pool)
            uids.append(f"u{g}"); ans.append(a); acc.append(float(a == gold))
    n = len(ans); tl = torch.zeros(n, L); mask = torch.ones(n, L)
    out, _ = mv(token_level_rewards=tl, response_mask=mask, index=np.array(uids, dtype=object), config=Cfg(),
                non_tensor_batch={"accuracy": np.array(acc, dtype=object), "answer_pred": np.array(ans, dtype=object)})
    for u in set(uids):
        ix = [i for i in range(n) if uids[i] == u]; ref = mv_ref([ans[i] for i in ix], [acc[i] for i in ix])
        assert max(abs(out[i, 0].item() - r) for i, r in zip(ix, ref)) < 1e-6, trial
try:
    mv(token_level_rewards=tl, response_mask=mask, index=np.array(uids, dtype=object), config=Cfg(), non_tensor_batch={})
    raise SystemExit("majvote did not raise without reward fields")
except ValueError:
    pass
print("5. majvote estimator: hand cases and 300 random batches match the leave-one-out reference; raises without fields")
print("verl EDAS + majvote checks passed")
