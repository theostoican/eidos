#!/usr/bin/env python
"""Wrong-answer concentration per run, base model at three token budgets vs batch-B GRPO, D-FUSEr and collision.
  python analysis/concentration.py [results dir]
Per run: standardised sum q^2 among parsed wrong answers (averaged within each count of wrong answers, weighted by the
pooled count mix, as in recount.py), the mean share of the most common wrong answer, the share of questions where it
holds more than 75% of the wrong answers (D-FUSEr's "typically > 75%" claim), pass@1 and maj@16 (unparsed = abstain).
Questions with fewer than 2 parsed wrong answers are left out of the concentration measures."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from recount import per_question, mean

ROOT = Path(__file__).resolve().parent.parent; R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
RUNS = {"base": ["base", "base4k", "base10k"], "grpo": ["grpoB_s0", "grpoB_s1", "grpo_s2"],
        "dfuser": ["dfuser", "dfuser_s1", "dfuser_s2"], "collision": ["collisionB_s0", "collisionB_s1", "collision_s2"]}
NQ = {"mmmu": 1591, "mmstar": 1500}

for b in ("mmmu", "mmstar"):
    F = {}
    for stems in RUNS.values():
        for s in stems:
            p = R / b / f"{s}.jsonl"
            if not p.exists(): continue
            rows = {r["id"]: r for r in map(json.loads, open(p))}
            if len(rows) >= NQ[b]: F[s] = rows
    if not F: continue
    ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
    Q = {s: [per_question(F[s][i]["answers"], F[s][i]["gold"]) for i in ids] for s in F}
    strata = collections.Counter(q["nw"] for s in Q for q in Q[s] if q["nw"] >= 2); tot = sum(strata.values())
    def std(s, key):
        acc = collections.defaultdict(list)
        for q in Q[s]:
            if q["nw"] >= 2: acc[q["nw"]].append(q[key])
        return sum(strata[n] / tot * mean(acc[n]) for n in strata if acc[n]) / sum(strata[n] / tot for n in strata if acc[n])
    print(f"## {b} ({len(ids)} questions)\n")
    print("| arm | run | std Σq² | mean top-error share | top error > 75% | pass@1 | maj@16 abstain |")
    print("|---|---|---|---|---|---|---|")
    for arm, stems in RUNS.items():
        for s in stems:
            if s not in Q: continue
            ts = [q["top_share"] for q in Q[s] if q["nw"] >= 2]
            print(f"| {arm} | {s} | {std(s, 's2'):.3f} | {mean(ts):.3f} | {mean([t > .75 for t in ts]):.2f} | "
                  f"{mean([q['p1'] for q in Q[s]]):.3f} | {mean([q['maj_abstain'] for q in Q[s]]):.3f} |")
    print()
