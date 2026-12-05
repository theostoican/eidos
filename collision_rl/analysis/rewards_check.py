#!/usr/bin/env python
"""Phase-1 check of the closed-form expected rewards against common.py, by Monte Carlo on i.i.d. groups.
  python analysis/rewards_check.py      -> prints markdown, writes analysis/rewards_check.md

For a group of G i.i.d. rollouts with answer distribution p (gold y, wrong answers w, unparsed None), the expected
per-rollout reward E[r] should be:
  collision (lam):  p_y - lam (G-1)/G * S2 - (lam/G) * (1 - p_y - p_none)          S2 = sum_w p_w^2
  csr (lam, as run): p_y - lam * S2 - lam * p_y (1 - p_y)
  dfuser:            p_y + 1/2 * (P(parsed wrong) - E[share of rollouts on the group's modal wrong answer])
                     -> large-G limit p_y + 1/2 (1 - p_y - p_none - max_w p_w)
It also reports the reward of an unparsed rollout against the expected reward of a wrong one (the loophole).
"""
import collections, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import types; sys.modules.setdefault("PIL", types.ModuleType("PIL")); sys.modules["PIL"].Image = None   # common.py imports PIL; not needed here
from common import collision, csr, dfuser, edas_adjust

G, TRIALS = 8, 40000

def sample(p, rng):
    keys, w = zip(*p.items()); return rng.choices(keys, w, k=G)

def mc(p, fn, rng):
    """mean per-rollout reward, and mean reward of rollouts by type (gold / wrong / unparsed)"""
    tot, by = 0.0, collections.defaultdict(lambda: [0.0, 0])
    for _ in range(TRIALS):
        g = sample(p, rng); r = fn(g, rng)
        tot += sum(r)
        for a, x in zip(g, r):
            t = "gold" if a == "Y" else ("none" if a is None else "wrong"); by[t][0] += x; by[t][1] += 1
    return tot / (TRIALS * G), {t: s / n for t, (s, n) in by.items()}

def edas_reward_view(g, rng):
    """EDAS acts on Dr.-GRPO advantages; report the adjusted advantage so its ordering of wrong vs unparsed shows."""
    r = [1.0 if a == "Y" else 0.0 for a in g]; m = sum(r) / len(r); adv = [x - m for x in r]
    return edas_adjust(adv, g, "Y")

DISTS = {
    "concentrated errors":  {"Y": .30, "A": .50, "B": .10, "C": .05, None: .05},
    "spread errors":        {"Y": .30, "A": .17, "B": .17, "C": .16, "D": .15, None: .05},
    "high accuracy":        {"Y": .70, "A": .20, "B": .05, None: .05},
    "many unparsed":        {"Y": .25, "A": .35, "B": .10, None: .30},
    "no unparsed":          {"Y": .40, "A": .40, "B": .20},
}

def formulas(p, lam_c=1.0, lam_s=0.5):
    py, pn = p["Y"], p.get(None, 0.0); w = [v for k, v in p.items() if k not in ("Y", None)]; S2 = sum(x * x for x in w)
    return dict(collision=py - lam_c * (G - 1) / G * S2 - lam_c / G * (1 - py - pn),
                csr=py - lam_s * S2 - lam_s * py * (1 - py),
                dfuser_limit=py + .5 * (1 - py - pn - max(w)))

def main():
    rng = random.Random(0); out = ["# Expected-reward formulas vs common.py (Monte Carlo, G = 8, "
                                   f"{TRIALS:,} groups per cell)\n",
                                   "| distribution | reward | formula | simulated | diff |", "| --- | --- | --- | --- | --- |"]
    loop = ["\n## Loophole: mean reward by rollout type (simulated)\n",
            "| distribution | reward | gold | wrong (parsed) | unparsed | unparsed − wrong |", "| --- | --- | --- | --- | --- | --- |"]
    worst = 0.0
    for name, p in DISTS.items():
        F = formulas(p)
        fns = {"collision": lambda g, r: collision(g, "Y", 1.0), "csr": lambda g, r: csr(g, "Y", 0.5),
               "dfuser": lambda g, r: dfuser(g, "Y", r), "edas (advantage)": edas_reward_view}
        for k, fn in fns.items():
            m, by = mc(p, fn, rng)
            if k in ("collision", "csr"):
                worst = max(worst, abs(m - F[k]))
                out.append(f"| {name} | {k} | {F[k]:.4f} | {m:.4f} | {m - F[k]:+.4f} |")
            elif k == "dfuser":
                out.append(f"| {name} | dfuser (large-G limit) | {F['dfuser_limit']:.4f} | {m:.4f} | {m - F['dfuser_limit']:+.4f} |")
            if None in p:
                loop.append(f"| {name} | {k} | {by.get('gold', float('nan')):+.3f} | {by.get('wrong', float('nan')):+.3f} | "
                            f"{by['none']:+.3f} | {by['none'] - by.get('wrong', float('nan')):+.3f} |")
    se = 1.0 / math.sqrt(TRIALS * G)
    out.append(f"\nLargest |diff| for collision and csr: {worst:.4f} (Monte Carlo s.e. per cell is about {se:.4f}).")
    txt = "\n".join(out + loop); print(txt); (Path(__file__).parent / "rewards_check.md").write_text(txt + "\n")

if __name__ == "__main__":
    main()
