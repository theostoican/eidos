# Do different training runs make different mistakes? Votes of 16 samples from ONE run vs 16 samples drawn one from each
# of 16 DIFFERENT runs (same questions). Same pass@1 by construction (on average); the difference is error correlation.
import json, random, sys, collections
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recount import plurality
R = sys.argv[1] if len(sys.argv) > 1 else "results"
RUNS = ["grpoB_s0","grpoB_s1","grpo_s2","collisionB_s0","collisionB_s1","collision_s2","csr_s2","edas_s2","dfuser","dfuser_s1",
        "dfuser_s2","collisionmin","collisionmin_s1","collisionmin_s2","csrmin","csrmin_s1","csrmin_s2",
        "grpo","grpo_s1","collision","collision_s1","csr","csr_s1","edas","edas_s1"]
ab = lambda xs: [x if x is not None else "\0abstain" for x in xs]
for bench in ["mmmu", "mmstar"]:
    D = {s: {r["id"]: r for r in map(json.loads, open(f"{R}/{bench}/{s}.jsonl"))} for s in RUNS}
    ids = sorted(set.intersection(*[set(d) for d in D.values()]))
    rng = random.Random(0); single = mixed = p1s = p1m = 0; conc_s = conc_m = []; cs = []; cm = []
    for i in ids:
        g = D[RUNS[0]][i]["gold"]
        for rep in range(4):
            s = rng.choice(RUNS); a = D[s][i]["answers"]                                     # one run, its 16 samples
            b = [D[t][i]["answers"][rng.randrange(16)] for t in rng.sample(RUNS, 16)]          # 16 runs, one sample each
            single += plurality(ab(a), g); mixed += plurality(ab(b), g)
            p1s += sum(x == g for x in a) / 16; p1m += sum(x == g for x in b) / 16
            for votes, c in ((a, cs), (b, cm)):
                w = collections.Counter(x for x in votes if x is not None and x != g); n = sum(w.values())
                if n >= 2: c.append(sum((v / n) ** 2 for v in w.values()))
    n = 4 * len(ids)
    print(f"{bench}: pass@1 one-run {100*p1s/n:.1f} / mixed {100*p1m/n:.1f}   maj@16 one-run {100*single/n:.1f}  mixed-across-16-runs {100*mixed/n:.1f}"
          f"  (gain {100*(mixed-single)/n:+.1f})   wrong-answer concentration sum q^2: {sum(cs)/len(cs):.3f} vs {sum(cm)/len(cm):.3f}")
    # same question, how often do two different runs' modal wrong answers coincide?
    agree = tot = 0
    for i in ids:
        g = D[RUNS[0]][i]["gold"]; modes = []
        for s in RUNS:
            w = collections.Counter(x for x in D[s][i]["answers"] if x is not None and x != g)
            if w: modes.append(w.most_common(1)[0][0])
        for x in range(len(modes)):
            for y in range(x + 1, len(modes)): agree += modes[x] == modes[y]; tot += 1
    print(f"   two different runs share the same most-common wrong answer on {100*agree/tot:.0f}% of question pairs")
