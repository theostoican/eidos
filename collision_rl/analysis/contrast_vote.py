"""Offline test: answer-level contrastive voting. score(a) = log c_RL(a) - alpha * log(c_ref(a) + s), argmax over
answers the RL run sampled (parsed only; unparsed are ~0.3% of RL votes). Ties split. Reference = base model samples."""
import collections, json, math, sys
from pathlib import Path
R = Path(sys.argv[1])
ARMS = {"grpo": ["grpoB_s0", "grpoB_s1", "grpo_s2"], "collision": ["collisionB_s0", "collisionB_s1", "collision_s2"],
        "csr": ["csr", "csr_s1", "csr_s2"], "dfuser": ["dfuser", "dfuser_s1", "dfuser_s2"],
        "edas": ["edas", "edas_s1", "edas_s2"], "collisionmin": ["collisionmin", "collisionmin_s1", "collisionmin_s2"]}
REFS = ["base", "base4k", "base10k"]; NQ = {"mmmu": 1591, "mmstar": 1500}
ALPHAS = [0, .25, .5, .75, 1.0]; S = 1.0
def vote(rl, ref, gold, alpha):
    c = collections.Counter(a for a in rl if a is not None)
    if not c: return 0.0
    cr = collections.Counter(a for a in ref if a is not None)
    sc = {a: math.log(n) - alpha * math.log(cr[a] + S) for a, n in c.items()}
    m = max(sc.values()); top = [a for a, v in sc.items() if abs(v - m) < 1e-12]
    return (gold in top) / len(top)
out = {}
for b in ("mmmu", "mmstar"):
    F = {}
    for s in REFS + [x for v in ARMS.values() for x in v]:
        p = R / b / f"{s}.jsonl"
        if p.exists():
            rows = {r["id"]: r for r in map(json.loads, open(p))}
            if len(rows) >= NQ[b]: F[s] = rows
    ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
    print(f"## {b}: {len(ids)} questions; runs found: {sorted(F)}")
    for ref in REFS:
        print(f"\nreference = {ref}; maj@16 (%) by alpha, mean over 3 seeds; pass@1 unchanged by construction")
        print("arm          " + "  ".join(f"a={a:<5}" for a in ALPHAS))
        for arm, stems in ARMS.items():
            stems = [s for s in stems if s in F]
            if not stems: continue
            row = []
            for a in ALPHAS:
                v = [sum(vote(F[s][i]["answers"], F[ref][i]["answers"], F[s][i]["gold"], a) for i in ids) / len(ids) for s in stems]
                row.append(100 * sum(v) / len(v)); out[(b, ref, arm, a)] = v
            print(f"{arm:<12} " + "  ".join(f"{x:7.2f}" for x in row))
