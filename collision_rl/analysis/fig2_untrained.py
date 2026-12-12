#!/usr/bin/env python3
"""Vote curve (Figure 2) for the single untrained reference used in Table 1: the untrained model at plain temperature
1.0 (baseVerl).  python3 analysis/fig2_untrained.py -> paper/data/fig2_baseVerl.dat
maj@k exactly as paper/figdata.py: an unfinished answer votes for "no answer"; k = 2, 4, 8 average 100 random
k-subsets of each question's 16 samples (same seed)."""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from recount import plurality  # noqa: E402
S, KS = "baseVerl", (1, 2, 4, 8, 16)
F = {r["id"]: r for r in map(json.loads, open(ROOT / "remote/results/mmmu" / f"{S}.jsonl"))}; assert len(F) >= 1591
ids = sorted(F, key=str)
ab = lambda xs: [x if x is not None else "\0abstain" for x in xs]
crng = random.Random(0)
def majk(k):
    tot = 0.0
    for i in ids:
        r = F[i]
        if k == 1: tot += sum(x == r["gold"] for x in r["answers"]) / 16; continue
        reps = 1 if k == 16 else 100
        tot += sum(plurality(ab(crng.sample(r["answers"], k)), r["gold"]) for _ in range(reps)) / reps
    return 100 * tot / len(ids)
M = {k: majk(k) for k in KS}
with open(ROOT / "paper/data" / f"fig2_{S}.dat", "w") as fh:
    fh.write("k obs\n")
    for k in KS: fh.write(f"{k} {M[k]:.2f}\n")
print(M)
