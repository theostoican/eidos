#!/usr/bin/env python
"""Training-data control (2026-11-21): the same recipe trained on MMMU test leftovers (*M_s0, tiermmmu.sh) against
ViRL39K (batch B, seeds 0-2), standard library only.
  python analysis/mmmudata.py [results dir] [runs dir]    -> prints markdown, writes analysis/mmmudata.md

  1. Every run on its own: pass@1, maj@16 (reported = unparsed dropped; abstain = unparsed is a vote for nothing),
     unparsed share, mean answer length, standardised sum q^2 of the parsed wrong answers (as in recount.py).
  2. Paired question-bootstrap differences: each arm MMMU-trained minus ViRL-trained at seed 0, and collision / D-FUSEr
     minus GRPO within each training set. These CIs carry no seed variance (seed-to-seed swings at 1k reached 2.6 pp).
  3. Leakage check: the MMMU pool comes from MMMU test only, while 544 of the 1,591 MMMU-Pro questions come from MMMU
     validation. If leftover near-duplicates drove the gain, MMMU training would gain more on the test-derived questions.
  4. The training logs: reward accuracy, answer length, cut-off share and wrong-answer sum q^2 early and late."""
import collections, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from recount import per_question, mean, boot

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "remote" / "results"
RUNS_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "remote" / "runs"
NQ = {"mmmu": 1591, "mmstar": 1500}
ARMS = ("grpo", "collision", "dfuser")
VIRL = {"grpo": ["grpoB_s0", "grpoB_s1", "grpo_s2"], "collision": ["collisionB_s0", "collisionB_s1", "collision_s2"],
        "dfuser": ["dfuser", "dfuser_s1", "dfuser_s2"]}
MMMU = {a: f"{a}M_s0" for a in ARMS}
BASE = ["base", "base4k"]
NAME = {"grpo": "GRPO", "collision": "collision", "dfuser": "D-FUSEr"}

def load(b, stem):
    p = RES / b / f"{stem}.jsonl"
    if not p.exists(): return None
    rows = {r["id"]: r for r in map(json.loads, open(p))}
    return rows if len(rows) >= NQ[b] else None

out = ["# Training-data control: MMMU test leftovers vs ViRL39K (seed 0, 1k tokens)\n",
       "Points. maj@16 'abstain' counts an unparsed answer as a vote for nothing; 'reported' drops it (the repo's scoring). "
       "Brackets: 95% question-bootstrap CIs, no seed variance.\n"]
for b in ("mmmu", "mmstar"):
    stems = BASE + [s for a in ARMS for s in VIRL[a]] + list(MMMU.values())
    F = {s: r for s in stems if (r := load(b, s)) is not None}
    ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
    Q = {s: [per_question(F[s][i]["answers"], F[s][i]["gold"]) for i in ids] for s in F}
    chars = {s: mean(mean(F[s][i]["chars"]) for i in ids) for s in F if "chars" in F[s][ids[0]]}
    strata = collections.Counter(q["nw"] for s in Q for q in Q[s] if q["nw"] >= 2); tot = sum(strata.values())
    def std(s, key="s2"):
        acc = collections.defaultdict(list)
        for q in Q[s]:
            if q["nw"] >= 2: acc[q["nw"]].append(q[key])
        return sum(strata[n] / tot * mean(acc[n]) for n in strata if acc[n]) / sum(strata[n] / tot for n in strata if acc[n])
    col = lambda s, k: [q[k] for q in Q[s]]
    title = {"mmmu": "MMMU-Pro (standard, 10 options)", "mmstar": "MMStar"}[b]
    out += [f"## {title}, n = {len(ids)}\n",
            "| run | training data | pass@1 | maj@16 abstain | maj@16 reported | unparsed | chars | Σq² std |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    def row(label, data, s):
        out.append(f"| {label} | {data} | {100*mean(col(s,'p1')):.1f} | {100*mean(col(s,'maj_abstain')):.1f} | "
                   f"{100*mean(col(s,'maj')):.1f} | {100*mean(col(s,'unparsed')):.1f}% | {chars.get(s, float('nan')):.0f} | {std(s):.3f} |")
    for s, lab in (("base", "base, 1k"), ("base4k", "base, 4k")):
        if s in Q: row(lab, "–", s)
    for a in ARMS:
        if VIRL[a][0] in Q: row(NAME[a], "ViRL39K s0", VIRL[a][0])
        if MMMU[a] in Q: row(NAME[a], "**MMMU test**", MMMU[a])
    out.append("")
    out += ["ViRL39K seeds 0-2 for scale (mean ± SD over seeds):\n", "| arm | pass@1 | maj@16 abstain |", "| --- | --- | --- |"]
    for a in ARMS:
        ss = [s for s in VIRL[a] if s in Q]
        if len(ss) < 2: continue
        p = [100 * mean(col(s, "p1")) for s in ss]; m = [100 * mean(col(s, "maj_abstain")) for s in ss]
        out.append(f"| {NAME[a]} ({len(ss)} seeds) | {statistics.mean(p):.1f} ± {statistics.stdev(p):.1f} | "
                   f"{statistics.mean(m):.1f} ± {statistics.stdev(m):.1f} |")
    out.append("")

    def diff(x, y, k): return boot([u - v for u, v in zip(col(x, k), col(y, k))], f"{b}{x}{y}{k}")
    out += ["Paired differences (pp, 95% CI):\n"]
    for a in ARMS:
        if MMMU[a] in Q and VIRL[a][0] in Q:
            out.append(f"- {NAME[a]}, MMMU − ViRL39K: pass@1 {diff(MMMU[a], VIRL[a][0], 'p1')}; "
                       f"maj@16 abstain {diff(MMMU[a], VIRL[a][0], 'maj_abstain')}")
        if MMMU[a] in Q and "base4k" in Q:
            out.append(f"- {NAME[a]} MMMU − base 4k: pass@1 {diff(MMMU[a], 'base4k', 'p1')}; "
                       f"maj@16 abstain {diff(MMMU[a], 'base4k', 'maj_abstain')}")
    for a in ("collision", "dfuser"):
        for lab, src in (("ViRL39K s0", VIRL), ("MMMU", MMMU)):
            x, y = (src[a][0], src["grpo"][0]) if src is VIRL else (src[a], src["grpo"])
            if x in Q and y in Q:
                out.append(f"- {NAME[a]} − GRPO, {lab}: pass@1 {diff(x, y, 'p1')}; maj@16 abstain {diff(x, y, 'maj_abstain')}; "
                           f"maj@16 reported {diff(x, y, 'maj')}")
    out.append("")

    # f(k) residual: what the error structure adds to maj@16 at equal number of correct samples
    runs = [s for s in ("base4k",) + tuple(VIRL[a][0] for a in ARMS) + tuple(MMMU.values()) if s in Q]
    fk = collections.defaultdict(list)
    for s in runs:
        for q in Q[s]: fk[q["k"]].append(q["maj_abstain"])
    f = {k: mean(v) for k, v in fk.items()}
    out += ["Residual = maj@16 abstain − what the run's k-of-16 profile predicts (f(k) pooled over the runs listed), "
            "i.e. what the error structure adds at equal pass@1 profile:\n"]
    out.append("- " + "; ".join(f"{s} {100*mean(q['maj_abstain'] - f[q['k']] for q in Q[s]):+.2f}" for s in runs))
    out.append("")

    if b == "mmmu":   # 3. leakage check by MMMU source split
        sub = {"validation": [j for j, i in enumerate(ids) if str(i).startswith("validation_")],
               "test": [j for j, i in enumerate(ids) if str(i).startswith("test_")]}
        out += ["### Leakage check: MMMU-Pro questions by MMMU source split\n",
                "The MMMU pool comes from MMMU test only. A gain driven by leftover near-duplicates would be larger on the "
                "test-derived questions.\n",
                "| run | pass@1, from MMMU validation (n = %d) | pass@1, from MMMU test (n = %d) |" % (len(sub["validation"]), len(sub["test"])),
                "| --- | --- | --- |"]
        for s in ["base4k"] + [x for a in ARMS for x in (VIRL[a][0], MMMU[a])]:
            if s in Q:
                out.append(f"| {s} | " + " | ".join(f"{100*mean(Q[s][j]['p1'] for j in sub[t]):.1f}" for t in ("validation", "test")) + " |")
        out.append("")
        for a in ARMS:
            x, y = MMMU[a], VIRL[a][0]
            if x in Q and y in Q:
                d = {t: [Q[x][j]["p1"] - Q[y][j]["p1"] for j in sub[t]] for t in sub}
                # difference in differences, bootstrapped within each split
                import random, zlib
                rng = random.Random(zlib.crc32(f"did{a}".encode())); bs = []
                for _ in range(2000):
                    mv = mean(d["validation"][rng.randrange(len(d["validation"]))] for _ in d["validation"])
                    mt = mean(d["test"][rng.randrange(len(d["test"]))] for _ in d["test"])
                    bs.append(mt - mv)
                bs.sort()
                out.append(f"- {NAME[a]}, MMMU − ViRL39K pass@1: validation-derived {100*mean(d['validation']):+.1f}, "
                           f"test-derived {100*mean(d['test']):+.1f}; test − validation {100*(mean(d['test'])-mean(d['validation'])):+.1f} "
                           f"[{100*bs[50]:+.1f}, {100*bs[1949]:+.1f}]")
        out.append("")

# 4. training logs
out += ["## Training logs (means over steps 1-10 and 51-60)\n",
        "| run | reward acc 1-10 | reward acc 51-60 | chars 1-10 | chars 51-60 | cut off 1-10 | cut off 51-60 | wrong Σq² 51-60 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for a in ARMS:
    for s in (VIRL[a][0], MMMU[a]):
        p = RUNS_DIR / s / "log.jsonl"
        if not p.exists(): continue
        L = [json.loads(l) for l in open(p)]
        m = lambda k, lo, hi: mean(r.get(k) for r in L if lo <= r["step"] <= hi)
        out.append(f"| {s} | {m('acc',1,10):.3f} | {m('acc',51,60):.3f} | {m('resp_chars',1,10):.0f} | {m('resp_chars',51,60):.0f} | "
                   f"{100*m('spoiled_frac',1,10):.1f}% | {100*m('spoiled_frac',51,60):.1f}% | {m('wrong_s2',51,60):.3f} |")
out.append("")
txt = "\n".join(out); print(txt); (Path(__file__).parent / "mmmudata.md").write_text(txt + "\n")
