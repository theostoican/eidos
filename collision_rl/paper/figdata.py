#!/usr/bin/env python3
"""Numbers and figure data for the paper (standard library only).
  python3 paper/figdata.py               -> main results (standard recipe): paper/data/*.dat and paper/data/numbers.md
  RECIPE=orig python3 paper/figdata.py   -> Appendix robustness check (original recipe): paper/data/numbers_orig.md
Standard recipe (tierstd.sh): 64 kept questions per step, temperature-1.0 sampling; untrained reference baseStd (16k
tokens, temperature 1.0). Original recipe (tier16k.sh, tiercm16k.sh): 16 kept questions per step, Qwen3-VL recommended
sampling; untrained reference base10k. The 150-step runs are analysed in analysis/run150.py.


The paper reports the 16k-token runs only: GRPO, collision and D-FUSEr, seed 0, trained and evaluated at 16,384 tokens
on the MMMU training pool, evaluated on MMMU-Pro. The untrained model at 10,240 tokens is the reference. Every run is in
the correct setup: no reward ranks an unfinished answer above a wrong one (GRPO and D-FUSEr as defined; collision
trained with `--spoiled min`, so an unfinished answer gets -lambda). The 1k- and 4k-token runs are analysed in
analysis/README.md; the version of this script that also covered them is in the session scratchpad
(paper_bak_20261127_with1k).

Scoring follows analysis/recount.py. maj@k counts an unfinished answer as a vote for "no answer". Sum q^2 is taken over
parsed wrong answers, averaged within each count of wrong answers and weighted by the count mix pooled over the runs.
f(k) is pooled over the three trained runs. Brackets are paired question bootstraps."""
import collections, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from recount import per_question, plurality, mean, boot  # noqa: E402

RES, RUNS, OUT = ROOT / "remote/results", ROOT / "remote/runs", Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
B, NQ, NOPT = "mmmu", 1591, 10
import os
RECIPE = os.environ.get("RECIPE", "std")
if RECIPE == "std":
    ARMS = {"grpo": "grpoStd_s0", "collision": "collisionminStd_s0", "dfuser": "dfuserStd_s0"}; BASE = "baseStd"; NUMS = "numbers.md"
else:
    ARMS = {"grpo": "grpoM16k_s0", "collision": "collisionminM16k_s0", "dfuser": "dfuserM16k_s0"}; BASE = "base10k"; NUMS = "numbers_orig.md"
STEMS, TRAINED = [BASE] + list(ARMS.values()), list(ARMS.values())
KS = (1, 2, 4, 8, 16)


def load(stem):
    rows = {r["id"]: r for r in map(json.loads, open(RES / B / f"{stem}.jsonl"))}
    assert len(rows) >= NQ, (stem, len(rows))
    return rows


def train_log(stem, key, lo, hi):
    L = [json.loads(l) for l in open(RUNS / stem / "log.jsonl")]
    xs = [x[key] for x in L if lo <= x["step"] <= hi and key in x]
    return sum(xs) / len(xs)


F = {s: load(s) for s in STEMS}
ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
Q = {s: [per_question(F[s][i]["answers"], F[s][i]["gold"]) for i in ids] for s in STEMS}
strata = collections.Counter(q["nw"] for s in STEMS for q in Q[s] if q["nw"] >= 2)
fk = collections.defaultdict(list)
for s in TRAINED:
    for q in Q[s]: fk[q["k"]].append(q["maj_abstain"])
f = {k: mean(v) for k, v in fk.items()}
RESID = {s: [q["maj_abstain"] - f[q["k"]] for q in Q[s]] for s in TRAINED}
ab = lambda xs: [x if x is not None else "\0abstain" for x in xs]

# maj@k for k = 1..16, averaged over random k-subsets of each question's 16 samples (k = 1 and 16 exact)
crng = random.Random(0)
def majk(s, k):
    tot = 0.0
    for i in ids:
        r = F[s][i]
        if k == 1: tot += sum(x == r["gold"] for x in r["answers"]) / 16; continue
        reps = 1 if k == 16 else 100
        tot += sum(plurality(ab(crng.sample(r["answers"], k)), r["gold"]) for _ in range(reps)) / reps
    return 100 * tot / len(ids)

# the same question accuracies, wrong answers drawn evenly over the other NOPT - 1 options
srng, CACHE = random.Random(0), {}
def even(c, n):
    """chance the vote over n samples is right when each is correct with p = c/16, else one of NOPT - 1 wrong options"""
    if (c, n) not in CACHE:
        opts = ["G"] + [f"w{i}" for i in range(NOPT - 1)]; w = [c / 16] + [(1 - c / 16) / (NOPT - 1)] * (NOPT - 1)
        CACHE[c, n] = sum(plurality(srng.choices(opts, w, k=n), "G") for _ in range(400)) / 400
    return CACHE[c, n]

M = {}
for s in STEMS:
    acc = collections.defaultdict(list)
    for q in Q[s]:
        if q["nw"] >= 2: acc[q["nw"]].append(q["s2"])
    w = [n for n in strata if acc[n]]
    ch = [c for i in ids for c in F[s][i].get("chars", [])]
    M[s] = dict(p1=100 * mean([q["p1"] for q in Q[s]]), abst=100 * mean([q["maj_abstain"] for q in Q[s]]),
                rep=100 * mean([q["maj"] for q in Q[s]]), worst=100 * mean([q["maj_worst"] for q in Q[s]]),
                unp=100 * mean([q["unparsed"] for q in Q[s]]),
                s2=sum(strata[n] * mean(acc[n]) for n in w) / sum(strata[n] for n in w),
                res=100 * mean(RESID[s]) if s in RESID else None, chars=mean(ch) if ch else None)


def per_q(s, key):
    return RESID[s] if key == "res" else [q[key] for q in Q[s]]


def diff(x, y, key):
    d = [u - v for u, v in zip(per_q(x, key), per_q(y, key))]
    s = boot(d, f"16k{B}{x}{y}{key}")
    return tuple(float(v) for v in s.replace("[", "").replace("]", "").replace(",", "").split())


fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
md = [f"# Numbers quoted in the paper (generated by paper/figdata.py, RECIPE={RECIPE}; 16k-token runs, MMMU-Pro)\n",
      f"{len(ids)} questions; runs: {', '.join(STEMS)}\n"]

# ---- Table 2: results ------------------------------------------------------------------------------------------------
MK = {s: {k: majk(s, k) for k in KS} for s in STEMS}
md.append("## Table 2: results\n")
md.append("| run | pass@1 | maj@16 | vote gain | maj dropped | maj worst | unfinished % | std Σq² | f(k) residual | "
          "answer chars | train chars 1-10 | train chars 51-60 | train unfinished 1-10 | train unfinished 51-60 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in STEMS:
    r = M[s]
    tr = (f"{train_log(s, 'resp_chars', 1, 10):.0f} | {train_log(s, 'resp_chars', 51, 60):.0f} | "
          f"{100 * train_log(s, 'spoiled_frac', 1, 10):.1f} | {100 * train_log(s, 'spoiled_frac', 51, 60):.1f}"
          if s in TRAINED else " | | | ")
    md.append(f"| {s} | {r['p1']:.1f} | {r['abst']:.1f} | {r['abst'] - r['p1']:+.1f} | {r['rep']:.1f} | "
              f"{r['worst']:.1f} | {r['unp']:.1f} | {r['s2']:.3f} | "
              f"{'' if r['res'] is None else format(r['res'], '+.2f')} | "
              f"{'' if r['chars'] is None else format(r['chars'], '.0f')} | {tr} |")
md.append("")

md.append("## Each diversity reward minus GRPO (paired question bootstrap)\n")
D = {}
for arm in ("collision", "dfuser"):
    D[arm] = {k: diff(ARMS[arm], ARMS["grpo"], k) for k in ("p1", "maj_abstain", "res")}
    md.append(f"- {arm}: pass@1 {fmt(D[arm]['p1'])}; maj@16 {fmt(D[arm]['maj_abstain'])}; "
              f"f(k) residual {fmt(D[arm]['res'])}")
for arm, s in ARMS.items():
    md.append(f"- {arm} minus {BASE}: pass@1 {fmt(diff(s, BASE, 'p1'))}; maj@16 {fmt(diff(s, BASE, 'maj_abstain'))}")
md.append("")

# ---- Figure 2: the vote as k grows, observed and with wrong answers spread evenly -------------------------------------
md.append("## Figure 2: maj@k, observed and with each question's wrong answers spread evenly\n")
md.append("| run | " + " | ".join(f"k={k}" for k in KS) + " | maj@16 − pass@1 | even k=16 | even maj@16 − pass@1 | headroom at 16 |")
md.append("|---|" + "---|" * (len(KS) + 4))
EV = {}
for s in STEMS:
    EV[s] = {k: (MK[s][1] if k == 1 else 100 * mean([even(q["k"], k) for q in Q[s]])) for k in KS}
    md.append(f"| {s} | " + " | ".join(f"{MK[s][k]:.1f}" for k in KS) +
              f" | {MK[s][16] - MK[s][1]:+.1f} | {EV[s][16]:.1f} | {EV[s][16] - MK[s][1]:+.1f} | {EV[s][16] - MK[s][16]:+.1f} |")
    with open(OUT / f"fig2_{s}.dat", "w") as fh:
        fh.write("k obs even\n")
        for k in KS: fh.write(f"{k} {MK[s][k]:.2f} {EV[s][k]:.2f}\n")
md.append("")

# ---- Do trained runs make the base model's mistakes? -------------------------------------------------------------------
def modal_wrong(s, i):
    w = collections.Counter(x for x in F[s][i]["answers"] if x is not None and x != F[s][i]["gold"])
    return w.most_common(1)[0][0] if w else None

def agree(a, b):
    hit = tot = 0
    for i in ids:
        x, y = modal_wrong(a, i), modal_wrong(b, i)
        if x is not None and y is not None: hit += x == y; tot += 1
    return 100 * hit / tot, tot

md.append("## Same mistakes: most common wrong answer, over questions where both runs give a wrong answer\n")
for arm, s in ARMS.items():
    a, n = agree(s, BASE)
    md.append(f"- {arm} vs {BASE}: {a:.0f}% of {n} questions")
pairs = [(x, y) for j, x in enumerate(TRAINED) for y in TRAINED[j + 1:]]
for x, y in pairs:
    a, n = agree(x, y); md.append(f"- {x} vs {y}: {a:.0f}% of {n} questions")
ag = [agree(x, y)[0] for x, y in pairs]; agb = [agree(s, BASE)[0] for s in TRAINED]
md.append(f"- mean: trained vs base {mean(agb):.0f}%, trained vs trained {mean(ag):.0f}%; "
          f"chance if wrong answers were uniform over {NOPT - 1} options {100 / (NOPT - 1):.0f}%")
rng = random.Random(0); one = mix = p1o = p1m = 0; n = 0
for i in ids:
    gold = F[TRAINED[0]][i]["gold"]
    for _ in range(8):
        a = rng.sample(F[rng.choice(TRAINED)][i]["answers"], 12)                         # one run, 12 of its 16
        c = [x for s in TRAINED for x in rng.sample(F[s][i]["answers"], 4)]              # 4 from each of 3 runs
        one += plurality(ab(a), gold); mix += plurality(ab(c), gold); n += 1
        p1o += sum(x == gold for x in a) / 12; p1m += sum(x == gold for x in c) / 12
md.append(f"- maj@12 from one run {100 * one / n:.1f} vs 4 samples from each of the 3 runs {100 * mix / n:.1f} "
          f"(gain {100 * (mix - one) / n:+.1f}; pass@1 {100 * p1o / n:.1f} vs {100 * p1m / n:.1f})")
md.append("")

(OUT / NUMS).write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---- Appendix: leakage check by MMMU source split; precise values for the table ----------------------------------------
lrng = random.Random(0)
split = {"validation": [j for j, i in enumerate(ids) if str(i).startswith("validation_")],
         "test": [j for j, i in enumerate(ids) if str(i).startswith("test_")]}
ext = ["## Leakage check: pass@1 gain over the untrained model on MMMU-Pro questions derived from MMMU validation vs test\n"]
for arm, s in ARMS.items():
    g = {k: [Q[s][j]["p1"] - Q[BASE][j]["p1"] for j in J] for k, J in split.items()}
    d0 = mean(g["test"]) - mean(g["validation"]); bs = []
    for _ in range(2000):
        bs.append(mean([lrng.choice(g["test"]) for _ in g["test"]]) - mean([lrng.choice(g["validation"]) for _ in g["validation"]]))
    bs.sort()
    ext.append(f"- {arm}: validation-derived (n={len(g['validation'])}) {100 * mean(g['validation']):+.1f}, test-derived "
               f"(n={len(g['test'])}) {100 * mean(g['test']):+.1f}; test − validation {100 * d0:+.1f} "
               f"[{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]")
ext.append("")
ext.append("## Unrounded values for Table 2\n")
for s in STEMS:
    ext.append(f"- {s}: pass@1 {M[s]['p1']:.3f}, maj@16 {M[s]['abst']:.3f}, vote gain {M[s]['abst'] - M[s]['p1']:.3f}, "
               f"Σq² {M[s]['s2']:.4f}, residual {M[s]['res'] if M[s]['res'] is None else round(M[s]['res'], 3)}, chars {M[s]['chars']:.0f}")
ext.append("")
with open(OUT / NUMS, "a") as fh: fh.write("\n".join(ext) + "\n")
print("\n".join(ext))
