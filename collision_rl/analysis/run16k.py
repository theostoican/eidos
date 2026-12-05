#!/usr/bin/env python
"""16k-token run (tier16k.sh, 2026-11-22 to 25): GRPO, collision and D-FUSEr, seed 0, trained on the MMMU pool and
evaluated on MMMU-Pro at 16,384 tokens (*M16k_s0), against the same recipe at 1k (*M_s0, same data), the ViRL39K 4k
series (*4k_s0) and the untrained base at 4k and 10k. Since 2026-11-26 also collisionmin at 16k (tiercm16k.sh: collision
with --spoiled min, so a cut-off or unparsed rollout scores below any wrong answer; tag collisionminM16k_s0), and the
Tier 1 seed-0 runs at 1k on ViRL39K (grpo, collision, collisionmin, dfuser), where closing the loophole removed
collision's gain. Standard library only.
  python analysis/run16k.py [results dir] [runs dir]    -> prints markdown, writes analysis/run16k.md
MMStar was not evaluated at 16k (the user skipped it, and base16k, on 2026-11-24 to stay near budget).

  1. Every run: pass@1, maj@16 (abstain = an unparsed answer is a vote for nothing; reported = it is dropped, the repo's
     scoring), unparsed and cut-off shares, mean answer length, standardised sum q^2 of the parsed wrong answers.
  2. Paired question-bootstrap differences (no seed variance: one seed per arm; seed swings at 1k reached 2.6 pp).
  3. f(k) residual: what the error structure adds to maj@16 at an equal k-of-16 profile.
  4. Leakage check: the MMMU pool comes from MMMU test only; 544 MMMU-Pro questions come from MMMU validation.
  5. Length: collision answers are twice as long as GRPO's. Does collision's per-question gain track how much longer
     its answers are? Descriptive only: length and difficulty are entangled.
  6. Compute-matched voting: maj@k over random k-subsets, against the characters generated.
  7. Training logs, including D-FUSEr around its resume after step 49 (AdamW state restarted)."""
import collections, json, random, statistics, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from recount import per_question, mean, boot

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "remote" / "results"
RUNS_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "remote" / "runs"
ARMS = ("grpo", "collision", "dfuser")
NAME = {"grpo": "GRPO", "collision": "collision", "dfuser": "D-FUSEr", "collisionmin": "collisionmin"}
RUNS = [("base4k", "base", "–", "4k"), ("base10k", "base", "–", "10k")]
RUNS += [(a, a, "ViRL39K (Tier 1)", "1k") for a in ARMS + ("collisionmin",)]
RUNS += [(f"{a}4k_s0", a, "ViRL39K", "4k") for a in ARMS]
RUNS += [(f"{a}M_s0", a, "MMMU pool", "1k") for a in ARMS]
RUNS += [(f"{a}M16k_s0", a, "MMMU pool", "16k") for a in ARMS]
RUNS += [("collisionminM16k_s0", "collisionmin", "MMMU pool", "16k")]
T16 = {a: f"{a}M16k_s0" for a in ARMS + ("collisionmin",)}

def load(stem):
    p = RES / "mmmu" / f"{stem}.jsonl"
    if not p.exists(): return None
    rows = {r["id"]: r for r in map(json.loads, open(p))}
    return rows if len(rows) >= 1591 else None

F = {s: r for s, *_ in RUNS if (r := load(s)) is not None}
ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
Q = {s: [per_question(F[s][i]["answers"], F[s][i]["gold"]) for i in ids] for s in F}
col = lambda s, k: [q[k] for q in Q[s]]
qchars = lambda s: [mean(F[s][i]["chars"]) if "chars" in F[s][i] else None for i in ids]
strata = collections.Counter(q["nw"] for s in Q for q in Q[s] if q["nw"] >= 2); tot = sum(strata.values())
def std_s2(s):
    acc = collections.defaultdict(list)
    for q in Q[s]:
        if q["nw"] >= 2: acc[q["nw"]].append(q["s2"])
    return sum(strata[n] / tot * mean(acc[n]) for n in strata if acc[n]) / sum(strata[n] / tot for n in strata if acc[n])
def diff(x, y, k): return boot([u - v for u, v in zip(col(x, k), col(y, k))], f"16k{x}{y}{k}")

out = ["# 16k-token run: MMMU-Pro (standard, 10 options), seed 0\n",
       f"n = {len(ids)} questions, 16 samples each. Points. maj@16 'abstain' counts an unparsed answer as a vote for "
       "nothing; 'reported' drops it. Brackets: 95% question-bootstrap CIs, no seed variance (one seed per arm).\n",
       "| run | budget | training data | pass@1 | maj@16 abstain | maj@16 reported | unparsed | cut off | chars | Σq² std |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for s, a, data, bud in RUNS:
    if s not in Q: continue
    tr = [mean(F[s][i]["trunc"]) for i in ids if "trunc" in F[s][i]]; ch = [c for c in qchars(s) if c is not None]
    lab = "base" if a == "base" else NAME[a]
    if bud == "16k": lab = f"**{lab}**"
    out.append(f"| {lab} | {bud} | {data} | {100*mean(col(s,'p1')):.1f} | {100*mean(col(s,'maj_abstain')):.1f} | "
               f"{100*mean(col(s,'maj')):.1f} | {100*mean(col(s,'unparsed')):.1f}% | "
               f"{100*mean(tr) if tr else float('nan'):.1f}% | {mean(ch) if ch else float('nan'):.0f} | {std_s2(s):.3f} |")
out.append("")

out.append("## Paired differences (pp, 95% CI)\n")
for x, y in (("collision", "grpo"), ("dfuser", "grpo"), ("collision", "dfuser"),
             ("collisionmin", "grpo"), ("collisionmin", "collision"), ("collisionmin", "dfuser")):
    if T16[x] in Q and T16[y] in Q:
        out.append(f"- {NAME[x]} − {NAME[y]}, 16k: pass@1 {diff(T16[x], T16[y], 'p1')}; maj@16 abstain "
                   f"{diff(T16[x], T16[y], 'maj_abstain')}; maj@16 reported {diff(T16[x], T16[y], 'maj')}")
for a in T16:
    if T16[a] in Q and "base10k" in Q:
        out.append(f"- {NAME[a]} 16k − base 10k: pass@1 {diff(T16[a], 'base10k', 'p1')}; maj@16 abstain {diff(T16[a], 'base10k', 'maj_abstain')}")
for a in ARMS:
    if T16[a] in Q and f"{a}M_s0" in Q:
        out.append(f"- {NAME[a]}, 16k − 1k (same MMMU data): pass@1 {diff(T16[a], f'{a}M_s0', 'p1')}; maj@16 abstain {diff(T16[a], f'{a}M_s0', 'maj_abstain')}")
for a in ARMS:
    if T16[a] in Q and f"{a}4k_s0" in Q:
        out.append(f"- {NAME[a]}, 16k MMMU − 4k ViRL39K: pass@1 {diff(T16[a], f'{a}4k_s0', 'p1')}")
out.append("")
out.append("Within each budget, each arm − GRPO (pass@1 / maj@16 abstain), to see how the gap moves with budget "
           "(collisionmin was run at 1k ViRL39K in Tier 1 and at 16k only):\n")
for bud, fmt in (("1k ViRL39K (Tier 1)", "{}"), ("1k MMMU", "{}M_s0"), ("4k ViRL39K", "{}4k_s0"), ("16k MMMU", "{}M16k_s0")):
    g = fmt.format("grpo")
    parts = [f"{NAME[a]} {diff(fmt.format(a), g, 'p1')} / {diff(fmt.format(a), g, 'maj_abstain')}"
             for a in ("collision", "dfuser", "collisionmin") if fmt.format(a) in Q and g in Q]
    if parts: out.append(f"- {bud}: " + "; ".join(parts))
out.append("")

runs = [s for s in ("base10k",) + tuple(T16.values()) if s in Q]
fk = collections.defaultdict(list)
for s in runs:
    for q in Q[s]: fk[q["k"]].append(q["maj_abstain"])
f = {k: mean(v) for k, v in fk.items()}
out += ["## f(k) residual\n", "maj@16 abstain minus what the run's k-of-16 profile predicts (f(k) pooled over the runs "
        "listed), i.e. what its error structure adds at an equal pass@1 profile:\n",
        "- " + "; ".join(f"{s} {100*mean(q['maj_abstain'] - f[q['k']] for q in Q[s]):+.2f}" for s in runs), ""]

sub = {"validation": [j for j, i in enumerate(ids) if str(i).startswith("validation_")],
       "test": [j for j, i in enumerate(ids) if str(i).startswith("test_")]}
out += ["## Leakage check: MMMU-Pro questions by MMMU source split\n",
        "The MMMU pool comes from MMMU test only. A gain driven by leftover near-duplicates would be larger on the "
        "test-derived questions. Gains are against the untrained base at 10k.\n",
        f"| run | pass@1, from MMMU validation (n = {len(sub['validation'])}) | pass@1, from MMMU test (n = {len(sub['test'])}) |",
        "| --- | --- | --- |"]
for s in ["base10k"] + list(T16.values()):
    if s in Q:
        out.append(f"| {s} | " + " | ".join(f"{100*mean(Q[s][j]['p1'] for j in sub[t]):.1f}" for t in ("validation", "test")) + " |")
out.append("")
for a in T16:
    x, y = T16[a], "base10k"
    if x in Q and y in Q:
        d = {t: [Q[x][j]["p1"] - Q[y][j]["p1"] for j in sub[t]] for t in sub}
        rng = random.Random(zlib.crc32(f"did16k{a}".encode())); bs = []
        for _ in range(2000):
            mv = mean(d["validation"][rng.randrange(len(d["validation"]))] for _ in d["validation"])
            mt = mean(d["test"][rng.randrange(len(d["test"]))] for _ in d["test"])
            bs.append(mt - mv)
        bs.sort()
        out.append(f"- {NAME[a]} 16k − base 10k, pass@1: validation-derived {100*mean(d['validation']):+.1f}, test-derived "
                   f"{100*mean(d['test']):+.1f}; test − validation {100*(mean(d['test'])-mean(d['validation'])):+.1f} "
                   f"[{100*bs[50]:+.1f}, {100*bs[1949]:+.1f}]")
out.append("")

if T16["collision"] in Q and T16["grpo"] in Q:
    x, y = T16["collision"], T16["grpo"]
    cx, cy = qchars(x), qchars(y)
    dp = [a["p1"] - b["p1"] for a, b in zip(Q[x], Q[y])]; dl = [u / v for u, v in zip(cx, cy)]
    def quart(key, label):
        order = sorted(range(len(ids)), key=lambda j: key[j]); n = len(order)
        rows = []
        for qi in range(4):
            js = order[qi * n // 4:(qi + 1) * n // 4]
            rows.append(f"| {qi+1} | {min(key[j] for j in js):.2f}–{max(key[j] for j in js):.2f} | "
                        f"{100*mean(Q[y][j]['p1'] for j in js):.1f} | {boot([dp[j] for j in js], f'q{label}{qi}')} |")
        return rows
    def rank(v):   # average ranks, so ties (many Δpass@1 values repeat) are handled
        o = sorted(range(len(v)), key=lambda j: v[j]); r = [0.0] * len(v); i = 0
        while i < len(o):
            k = i
            while k + 1 < len(o) and v[o[k + 1]] == v[o[i]]: k += 1
            for t in range(i, k + 1): r[o[t]] = (i + k) / 2
            i = k + 1
        return r
    def pearson(u, v):   # statistics.correlation needs Python 3.10; this machine has 3.9
        mu, mv = mean(u), mean(v)
        return sum((a - mu) * (b - mv) for a, b in zip(u, v)) / (sum((a - mu) ** 2 for a in u) * sum((b - mv) ** 2 for b in v)) ** .5
    rho = pearson(rank(dl), rank(dp))
    out += ["## Length: does collision's gain follow its longer answers?\n",
            "Per question, length ratio = collision mean chars / GRPO mean chars. Descriptive: a question that makes "
            "collision think longer may also be one it finds easier or harder.\n",
            f"- Median length ratio {statistics.median(dl):.2f}; Spearman correlation of length ratio with Δpass@1 {rho:+.3f}.\n",
            "| quartile of length ratio | ratio range | GRPO pass@1 | collision − GRPO pass@1 |", "| --- | --- | --- | --- |"]
    out += quart(dl, "ratio")
    out += ["", "By how long GRPO's own answers are (a rough difficulty proxy):\n",
            "| quartile of GRPO chars | chars range (thousands) | GRPO pass@1 | collision − GRPO pass@1 |", "| --- | --- | --- | --- |"]
    out += quart([c / 1000 for c in cy], "gchars")
    # sample level: accuracy of each run's answers by sample length band, pooled over questions
    out += ["", "Sample-level accuracy by answer length (all 16 × n samples of each run; long answers are mostly hard questions):\n",
            "| answer chars | GRPO share | GRPO correct | collision share | collision correct |", "| --- | --- | --- | --- | --- |"]
    bands = [(0, 4000), (4000, 8000), (8000, 16000), (16000, 32000), (32000, 10**9)]
    def band(s):
        cnt = collections.Counter(); ok = collections.Counter(); n = 0
        for i in ids:
            r = F[s][i]
            for a_, c in zip(r["answers"], r["chars"]):
                b = next(k for k, (lo, hi) in enumerate(bands) if lo <= c < hi); cnt[b] += 1; ok[b] += (a_ == r["gold"]); n += 1
        return cnt, ok, n
    (cg, og, ng), (cc, oc, nc) = band(y), band(x)
    for k, (lo, hi) in enumerate(bands):
        lab = f"{lo//1000}k–{hi//1000}k" if hi < 10**9 else f"≥{lo//1000}k"
        out.append(f"| {lab} | {100*cg[k]/ng:.1f}% | {100*og[k]/max(cg[k],1):.1f} | {100*cc[k]/nc:.1f}% | {100*oc[k]/max(cc[k],1):.1f} |")
    out.append("")
    if T16["collisionmin"] in Q:
        cm = T16["collisionmin"]
        out += ["With collisionmin (the loophole closed). Per question, length ratio and Δpass@1 for each pair:\n"]
        for u, v in ((cm, y), (x, cm)):
            cu, cv = qchars(u), qchars(v)
            dpp = [a["p1"] - b["p1"] for a, b in zip(Q[u], Q[v])]; dll = [a / b for a, b in zip(cu, cv)]
            out.append(f"- {u} vs {v}: mean chars {mean(cu):.0f} vs {mean(cv):.0f}; median length ratio "
                       f"{statistics.median(dll):.2f}; Spearman(length ratio, Δpass@1) {pearson(rank(dll), rank(dpp)):+.3f}")
        out += ["", "Sample-level accuracy by answer length, all four 16k runs (share of samples / percent correct):\n",
                "| answer chars | " + " | ".join(NAME[a] for a in T16 if T16[a] in Q) + " |",
                "| --- |" + " --- |" * sum(T16[a] in Q for a in T16)]
        B = {a: band(T16[a]) for a in T16 if T16[a] in Q}
        for k, (lo, hi) in enumerate(bands):
            lab = f"{lo//1000}k–{hi//1000}k" if hi < 10**9 else f"≥{lo//1000}k"
            out.append(f"| {lab} | " + " | ".join(f"{100*c[k]/n:.1f}% / {100*o[k]/max(c[k],1):.1f}" for c, o, n in B.values()) + " |")
        out.append("")

# compute-matched voting: collision answers are ~2x longer, so its maj@8 costs about the tokens of GRPO's maj@16
from recount import plurality
def maj_k(s, k, reps=200):
    """expected maj@k (abstain rule) per question, over `reps` random k-subsets of the 16 samples (seeded per run)"""
    rng = random.Random(zlib.crc32(f"majk{s}{k}".encode())); res = []
    for i in ids:
        b = [x if x is not None else "\0abstain" for x in F[s][i]["answers"]]; g = F[s][i]["gold"]
        res.append(plurality(b, g) if k >= len(b) else mean(plurality(rng.sample(b, k), g) for _ in range(reps)))
    return res
MK = {(s, k): maj_k(s, k) for s in T16.values() if s in Q for k in (4, 8, 16)}
gen = {s: mean(c for c in qchars(s) if c is not None) for s in T16.values() if s in Q}
out += ["## Compute-matched voting\n",
        "maj@k (abstain rule) averaged over random k-subsets of each question's 16 samples, with the characters generated "
        "per question (k × mean answer length) as the inference cost.\n",
        "| run | maj@4 | maj@8 | maj@16 | chars per question at k = 8 | at k = 16 |", "| --- | --- | --- | --- | --- | --- |"]
for s in T16.values():
    if s in Q:
        out.append(f"| {s} | {100*mean(MK[(s,4)]):.1f} | {100*mean(MK[(s,8)]):.1f} | {100*mean(MK[(s,16)]):.1f} | "
                   f"{8*gen[s]/1000:.0f}k | {16*gen[s]/1000:.0f}k |")
if T16["collision"] in Q and T16["grpo"] in Q:
    c8, g16, g8 = MK[(T16["collision"], 8)], MK[(T16["grpo"], 16)], MK[(T16["grpo"], 8)]
    out += ["", f"- collision maj@8 − GRPO maj@16 (about equal characters generated): {boot([u - v for u, v in zip(c8, g16)], 'cm8g16')}",
            f"- collision maj@8 − GRPO maj@8 (equal samples): {boot([u - v for u, v in zip(c8, g8)], 'cm8g8')}"]
    if T16["collisionmin"] in Q:
        m16, m8 = MK[(T16["collisionmin"], 16)], MK[(T16["collisionmin"], 8)]
        out += [f"- collisionmin maj@16 − GRPO maj@16: {boot([u - v for u, v in zip(m16, g16)], 'mm16g16')}",
                f"- collision maj@8 − collisionmin maj@16: {boot([u - v for u, v in zip(c8, m16)], 'cm8m16')}",
                f"- collision maj@8 − collisionmin maj@8: {boot([u - v for u, v in zip(c8, m8)], 'cm8m8')}"]
out.append("")

out += ["## Training logs (means over steps 1-10 and 51-60)\n",
        "| run | reward acc 1-10 | reward acc 51-60 | chars 1-10 | chars 51-60 | cut off 1-10 | cut off 51-60 | wrong Σq² 51-60 | min/step 51-60 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
LOGS = {}
for a in T16:
    for s in (f"{a}M_s0", T16[a]):
        p = RUNS_DIR / s / "log.jsonl"
        if not p.exists(): continue
        L = LOGS[s] = [json.loads(l) for l in open(p)]
        m = lambda k, lo, hi: mean(r.get(k) for r in L if lo <= r["step"] <= hi)
        out.append(f"| {s} | {m('acc',1,10):.3f} | {m('acc',51,60):.3f} | {m('resp_chars',1,10):.0f} | {m('resp_chars',51,60):.0f} | "
                   f"{100*m('spoiled_frac',1,10):.1f}% | {100*m('spoiled_frac',51,60):.1f}% | {m('wrong_s2',51,60):.3f} | "
                   f"{(m('t_gen',51,60) + m('t_train',51,60)) / 60:.1f} |")
out.append("")
if T16["dfuser"] in LOGS:
    L = LOGS[T16["dfuser"]]
    m = lambda k, lo, hi: mean(r.get(k) for r in L if lo <= r["step"] <= hi)
    out += ["D-FUSEr 16k was cut off after step 49 (the H100's rental ended) and resumed from the step-49 adapter on an "
            "A100, with the question order replayed and a fresh AdamW state. Around the resume:\n",
            "| steps | reward acc | chars | cut off |", "| --- | --- | --- | --- |"]
    for lo, hi in ((40, 49), (50, 54), (55, 60)):
        out.append(f"| {lo}-{hi} | {m('acc',lo,hi):.3f} | {m('resp_chars',lo,hi):.0f} | {100*m('spoiled_frac',lo,hi):.1f}% |")
    out.append("")
txt = "\n".join(out); print(txt); (Path(__file__).parent / "run16k.md").write_text(txt + "\n")
