import json, random, collections, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recount import per_question, plurality
R = sys.argv[1] if len(sys.argv) > 1 else "results"
rng=random.Random(0); T=300
def sim(p, m, n=16, conc=None):
    """expected plurality-correct with per-sample accuracy p, wrong mass spread uniformly over m-1 options"""
    opts=["G"]+[f"w{i}" for i in range(m-1)]; w=[p]+[(1-p)/(m-1)]*(m-1); s=0
    for _ in range(T): s+=plurality(rng.choices(opts,w,k=n),"G")
    return s/T
for bench, m in [("mmmu",10),("mmstar",4)]:
    for stems in [["grpoB_s0","grpoB_s1","grpo_s2"],["collisionB_s0","collisionB_s1","collision_s2"],["dfuser","dfuser_s1","dfuser_s2"]]:
        obs=[];spread=[];p1=[];cache={}
        for s in stems:
            for r in map(json.loads, open(f"{R}/{bench}/{s}.jsonl")):
                q=per_question(r["answers"], r["gold"]); k=q["k"]; p1.append(k/16); obs.append(q["maj_abstain"])
                if k not in cache: cache[k]=sim(k/16, m)
                spread.append(cache[k])
        n=len(obs); print(f"{bench:6s} {stems[0][:9]:9s} pass@1 {100*sum(p1)/n:.1f}  maj@16 observed {100*sum(obs)/n:.1f}  with errors spread uniformly over {m-1} wrong options {100*sum(spread)/n:.1f}  headroom {100*(sum(spread)-sum(obs))/n:+.1f}")
