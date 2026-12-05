#!/usr/bin/env python
"""Phase-1 recount of the committed per-question results (no GPU, standard library only).
  python analysis/recount.py            -> prints markdown, writes analysis/recount.md

Per benchmark and arm (seeds pooled per question, as in evaluate.py):
  1. Loophole: maj@16 as reported (unparsed dropped), with unparsed as an 'abstain' candidate, and the worst case where
     every unparsed vote joins the most common wrong answer.
  2. Error concentration among parsed wrong answers: sum q^2, max q, entropy, standardised to a common N_wrong mix.
  3. Where the voting gain comes from: f(k) = P(maj correct | k of 16 samples correct), pooled over arms, predicts each
     arm's maj@16 from its pass@1 profile alone; the residual is what the error structure adds.
"""
import collections, json, math, random, re, zlib
from pathlib import Path

import os, sys
ROOT = Path(__file__).resolve().parent.parent; RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
ARMS = tuple(os.environ.get("ARMS", "base,base4k,grpo,collision,csr,edas,dfuser,collisionmin,csrmin,grpo200,collision200,csr200,dfuser200").split(","))
SETS = tuple(os.environ.get("SETS", "mmmu,mmstar").split(","))
N = 16

def load(bench):
    D = {}
    for p in sorted((RES / bench).glob("*.jsonl")):
        arm = re.sub(r"_s\d+$", "", p.stem)
        if arm not in ARMS: continue                        # a partial file of an arm not asked for must not shrink the question set
        D.setdefault(arm, []).append({r["id"]: r for r in map(json.loads, open(p))})
    ids = sorted(set.intersection(*[set(d) for runs in D.values() for d in runs]), key=str)
    return D, ids

def plurality(votes, gold):
    """share of the win that goes to gold, ties split; 0 when there are no votes"""
    c = collections.Counter(votes)
    if not c: return 0.0
    m = max(c.values()); top = [x for x, n in c.items() if n == m]
    return (gold in top) / len(top)

def per_question(b, g):
    parsed = [x for x in b if x is not None]; nun = len(b) - len(parsed)
    wrong = collections.Counter(x for x in parsed if x != g); nw = sum(wrong.values()); k = sum(x == g for x in b)
    worst = list(parsed)
    if nun:
        tgt = wrong.most_common(1)[0][0] if wrong else "\0wrong"
        worst += [tgt] * nun
    q = [v / nw for v in wrong.values()] if nw else []
    top_w = max(wrong.values()) if wrong else 0
    return dict(
        p1=k / len(b), k=k, nw=nw, unparsed=nun / len(b),
        maj=plurality(parsed, g), maj_abstain=plurality([x if x is not None else "\0abstain" for x in b], g),
        maj_worst=plurality(worst, g),
        s2=sum(x * x for x in q) if nw >= 2 else None, mx=max(q) if nw >= 2 else None,
        H=-sum(x * math.log(x) for x in q) if nw >= 2 else None,
        # a question the vote loses although gold was sampled: the modal wrong answer ties or beats gold
        lost=(1.0 if top_w >= k else 0.0) if k >= 1 else None,
        top_share=top_w / nw if nw else None)

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")

def boot(diffs, key, reps=2000):
    d = [x for x in diffs if x is not None]; rng = random.Random(zlib.crc32(key.encode())); n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return f"{100 * sum(d) / n:+.2f} [{100 * bs[int(.025 * reps)]:+.2f}, {100 * bs[int(.975 * reps)]:+.2f}]"

def analyse(bench, out):
    D, ids = load(bench)
    arms = [a for a in ARMS if a in D]
    # Q[arm][seed][question] -> dict
    Q = {a: [[per_question(run[i]["answers"], run[i]["gold"]) for i in ids] for run in D[a]] for a in arms}
    pooled = lambda a, key: [mean([Q[a][s][j][key] for s in range(len(Q[a]))]) if any(Q[a][s][j][key] is not None for s in range(len(Q[a]))) else None
                             for j in range(len(ids))]

    out += [f"## {bench} (n = {len(ids)} questions; seeds: " + ", ".join(f"{a} {len(D[a])}" for a in arms) + ")\n"]

    # 1. loophole
    out += ["### 1. Unparsed answers and maj@16\n",
            "| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for a in arms:
        m = {k: mean(pooled(a, k)) for k in ("unparsed", "p1", "maj", "maj_abstain", "maj_worst")}
        out.append(f"| {a} | {100*m['unparsed']:.2f}% | {m['p1']:.4f} | {m['maj']:.4f} | {m['maj_abstain']:.4f} | {m['maj_worst']:.4f} | {100*(m['maj']-m['maj_worst']):+.2f} pp |")
    out.append("")
    for x, y in (("collision", "grpo"), ("csr", "grpo"), ("collision", "csr"), ("grpo", "base4k"), ("collision", "base4k"), ("grpo", "base10k"), ("collisionmin", "grpo"), ("csrmin", "grpo"), ("dfuser", "grpo"), ("collisionmin", "collision"), ("csrmin", "csr"), ("collisionmin", "csrmin"), ("dfuser", "csr")):
        if x in arms and y in arms:
            row = []
            for k in ("p1", "maj", "maj_abstain", "maj_worst"):
                X, Y = pooled(x, k), pooled(y, k)
                row.append(f"{k} {boot([u - v for u, v in zip(X, Y)], f'{bench}{x}{y}{k}')}")
            out.append(f"- {x} − {y} (pp, 95% CI): " + "; ".join(row))
    out.append("")

    # 2. concentration, standardised over N_wrong
    strata = collections.Counter(Q[a][s][j]["nw"] for a in arms for s in range(len(Q[a])) for j in range(len(ids)) if Q[a][s][j]["nw"] >= 2)
    tot = sum(strata.values())
    def std(a, key):
        acc = collections.defaultdict(list)
        for s in range(len(Q[a])):
            for j in range(len(ids)):
                r = Q[a][s][j]
                if r["nw"] >= 2: acc[r["nw"]].append(r[key])
        num = sum(strata[n] / tot * mean(acc[n]) for n in strata if acc[n]); den = sum(strata[n] / tot for n in strata if acc[n])
        return num / den
    out += ["### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)\n",
            "Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, "
            "so arms with more wrong answers per question are not penalised mechanically.\n",
            "| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for a in arms:
        rows = [Q[a][s][j] for s in range(len(Q[a])) for j in range(len(ids)) if Q[a][s][j]["nw"] >= 2]
        out.append(f"| {a} | {len(rows)/len(Q[a]):.0f} | {mean(r['s2'] for r in rows):.3f} | {std(a,'s2'):.3f} | {mean(r['mx'] for r in rows):.3f} | "
                   f"{std(a,'mx'):.3f} | {std(a,'H'):.3f} | {100*mean(1.0 if r['mx'] > .75 else 0.0 for r in rows):.1f}% |")
    out.append("")

    # 3. decomposition: f(k) pooled over arms and seeds, once per maj variant
    out += ["### 3. Where maj@16 comes from\n",
            "f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, "
            "i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. "
            "Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.\n",
            "| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    res = {}
    for key in ("maj", "maj_abstain"):
        fk = collections.defaultdict(list)
        for a in arms:
            for s in range(len(Q[a])):
                for r in Q[a][s]: fk[r["k"]].append(r[key])
        f = {k: mean(v) for k, v in fk.items()}
        for a in arms:
            pred = [mean([f[Q[a][s][j]["k"]] for s in range(len(Q[a]))]) for j in range(len(ids))]
            res[a, key] = [u - v for u, v in zip(pooled(a, key), pred)]
    for a in arms:
        out.append(f"| {a} | {mean(pooled(a,'p1')):.4f} | {mean(pooled(a,'maj')):.4f} | {100*mean(res[a,'maj']):+.2f} pp | "
                   f"{mean(pooled(a,'maj_abstain')):.4f} | {100*mean(res[a,'maj_abstain']):+.2f} pp | {100*mean(pooled(a,'lost')):.1f}% |")
    out.append("\n*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.\n")
    for x, y in (("collision", "grpo"), ("csr", "grpo"), ("edas", "grpo"), ("collision", "csr"), ("grpo", "base"), ("grpo", "base4k"), ("grpo", "base10k"), ("collisionmin", "grpo"), ("csrmin", "grpo"), ("dfuser", "grpo"), ("collisionmin", "collision"), ("csrmin", "csr"), ("collisionmin", "csrmin"), ("dfuser", "csr")):
        if x in arms and y in arms:
            out.append(f"- residual {x} − {y}: dropped {boot([u - v for u, v in zip(res[x,'maj'], res[y,'maj'])], f'{bench}{x}{y}res')} pp; "
                       f"abstain {boot([u - v for u, v in zip(res[x,'maj_abstain'], res[y,'maj_abstain'])], f'{bench}{x}{y}resa')} pp")
    out.append("")
    # f(k) by arm in the contested band, where the error structure decides the vote
    out += ["P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):\n", "| arm | " + " | ".join(f"k={k}" for k in range(3, 9)) + " |",
            "| --- |" + " --- |" * 6]
    for a in arms:
        cells = []
        for k in range(3, 9):
            v = [r["maj"] for s in range(len(Q[a])) for r in Q[a][s] if r["k"] == k]
            cells.append(f"{mean(v):.2f} (n={len(v)})" if v else "–")
        out.append(f"| {a} | " + " | ".join(cells) + " |")
    out.append("")

if __name__ == "__main__":
    out = ["# Phase-1 recount of committed results\n"]
    for b in SETS:
        if (RES / b).is_dir(): analyse(b, out)
    txt = "\n".join(out); print(txt); (Path(__file__).parent / os.environ.get("OUT", "recount.md")).write_text(txt + "\n")
