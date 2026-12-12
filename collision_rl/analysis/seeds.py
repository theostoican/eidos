#!/usr/bin/env python
"""Run-level scoring and seed-paired comparisons (standard library only).
  python analysis/seeds.py [results dir]    -> prints markdown, writes analysis/seeds.md

Two training batches exist. A = the committed runs (seeds 0-1 of GRPO, collision, CSR, EDAS). B = the runs trained in
Tier 1 on one RTX 4090 (everything else, including GRPO and collision retrained at seeds 0-1). Within a batch, runs
with the same seed saw the same questions in the same order; sampling is not seeded, so a rerun is not a replica.

  1. Every run on its own: pass@1, maj@16 three ways (unparsed dropped as reported / an abstain candidate / joining the
     modal wrong answer), unparsed and truncated shares, mean response length.
  2. Run-to-run noise: the same recipe and seed in batch A and batch B, and the spread across seeds within batch B.
  3. Paired comparisons: per-seed differences, their mean, a paired t over seeds (the honest test: it carries seed
     variance), and a question bootstrap of the seed-averaged difference (which does not).
"""
import json, math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from recount import per_question, mean, boot

ROOT = Path(__file__).resolve().parent.parent; RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
SETS = ("mmmu", "mmstar")
RUNS = {  # (arm, batch) -> {seed: result file stem}
    ("grpo", "A"): {0: "grpo", 1: "grpo_s1"},
    ("grpo", "B"): {0: "grpoB_s0", 1: "grpoB_s1", 2: "grpo_s2"},
    ("collision", "A"): {0: "collision", 1: "collision_s1"},
    ("collision", "B"): {0: "collisionB_s0", 1: "collisionB_s1", 2: "collision_s2"},
    ("csr", "A"): {0: "csr", 1: "csr_s1"},
    ("csr", "B"): {2: "csr_s2"},
    ("edas", "A"): {0: "edas", 1: "edas_s1"},
    ("edas", "B"): {2: "edas_s2"},
    ("dfuser", "B"): {0: "dfuser", 1: "dfuser_s1", 2: "dfuser_s2"},
    ("collisionmin", "B"): {0: "collisionmin", 1: "collisionmin_s1", 2: "collisionmin_s2"},
    ("csrmin", "B"): {0: "csrmin", 1: "csrmin_s1", 2: "csrmin_s2"},
    ("grpo200", "B"): {2: "grpo200_s2"}, ("collision200", "B"): {2: "collision200_s2"},
    ("csr200", "B"): {2: "csr200_s2"}, ("dfuser200", "B"): {2: "dfuser200_s2"},
}
NQ = {"mmmu": 1591, "mmstar": 1500}
PAIRS_B = [("collision", "grpo"), ("collisionmin", "grpo"), ("collision", "collisionmin"), ("csrmin", "grpo"),
           ("dfuser", "grpo"), ("csr", "grpo"), ("csr", "csrmin")]
KEYS = ("p1", "maj", "maj_abstain", "maj_worst")

def t_p(t, df):
    """two-sided p of Student's t, by Simpson integration of the density from 0 to |t|"""
    if df < 1 or not math.isfinite(t): return float("nan")
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    a = abs(t); n = 2000; h = a / n
    s = f(0) + f(a) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    return max(0.0, 1 - 2 * s * h / 3)

def load(bench):
    """stem -> {id: row}, complete files only"""
    out = {}
    for p in (RES / bench).glob("*.jsonl"):
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        if len(rows) >= NQ[bench]: out[p.stem] = rows
    return out

def score(rows, ids):
    Q = [per_question(rows[i]["answers"], rows[i]["gold"]) for i in ids]
    s = {k: mean([q[k] for q in Q]) for k in KEYS + ("unparsed",)}
    tr = [x for i in ids for x in rows[i].get("trunc", [])]; ch = [x for i in ids for x in rows[i].get("chars", [])]
    s["trunc"] = sum(tr) / len(tr) if tr else None; s["chars"] = sum(ch) / len(ch) if ch else None
    return s, Q

def paired(xs, ys):
    d = [x - y for x, y in zip(xs, ys)]; n = len(d); m = sum(d) / n
    if n < 2: return m, None, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)); se = sd / math.sqrt(n)
    t = m / se if se > 0 else float("inf") * (1 if m >= 0 else -1)
    return m, sd, t, t_p(t, n - 1)

def analyse(bench, out):
    F = load(bench)
    if not F: return
    ids = sorted(set.intersection(*[set(r) for r in F.values()]), key=str)
    S, Q = {}, {}
    for stem in F: S[stem], Q[stem] = score(F[stem], ids)
    pp = lambda x: f"{100 * x:.1f}" if x is not None else "–"
    out.append(f"## {bench} ({len(ids)} questions)\n")
    out.append("### Every run\n")
    out.append("| arm | batch | seed | pass@1 | maj@16 reported | maj@16 abstain | maj@16 worst | unparsed % | truncated % | chars |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for (arm, b), seeds in RUNS.items():
        for s, stem in sorted(seeds.items()):
            if stem not in S: continue
            r = S[stem]
            out.append(f"| {arm} | {b} | {s} | " + " | ".join(pp(r[k]) for k in KEYS + ("unparsed", "trunc"))
                       + f" | {r['chars']:.0f} |" if r["chars"] else f"| {arm} | {b} | {s} | " + " | ".join(pp(r[k]) for k in KEYS + ("unparsed", "trunc")) + " | – |")
    out.append("")

    out.append("### Run-to-run noise\n")
    out.append("Same recipe, same seed (so the same question order), batch B minus batch A, in points:\n")
    out.append("| arm | seed | Δ pass@1 | Δ maj@16 reported | Δ maj@16 abstain |")
    out.append("|---|---|---|---|---|")
    for arm in ("grpo", "collision", "csr", "edas"):
        for s in (0, 1, 2):
            a, b = RUNS.get((arm, "A"), {}).get(s), RUNS.get((arm, "B"), {}).get(s)
            if a in S and b in S:
                out.append(f"| {arm} | {s} | " + " | ".join(f"{100 * (S[b][k] - S[a][k]):+.1f}" for k in ("p1", "maj", "maj_abstain")) + " |")
    out.append("\nSpread across seeds within batch B (SD of maj@16 abstain, points): " + ", ".join(
        f"{arm} {100 * math.sqrt(sum((v - sum(vs) / len(vs)) ** 2 for v in vs) / (len(vs) - 1)):.1f} (n={len(vs)})"
        for (arm, b), seeds in RUNS.items() if b == "B"
        for vs in [[S[st]["maj_abstain"] for st in seeds.values() if st in S]] if len(vs) >= 2) + "\n")

    def compare(title, pairs):
        out.append(f"### {title}\n")
        out.append("Per-seed differences in points; t and p are the paired t-test over seeds (df = seeds − 1). "
                   "The bracket is a 95% question-bootstrap CI of the seed-averaged difference (no seed variance).\n")
        out.append("| comparison | metric | per seed | mean | SD over seeds | t | p (seeds) | question bootstrap |")
        out.append("|---|---|---|---|---|---|---|---|")
        for label, plist in pairs:
            if not plist: continue
            for k in ("p1", "maj_abstain", "maj"):
                xs = [S[x][k] for x, y in plist]; ys = [S[y][k] for x, y in plist]
                m, sd, t, p = paired(xs, ys)
                qd = [mean([Q[x][j][k] - Q[y][j][k] for x, y in plist]) for j in range(len(ids))]
                f = lambda v, fmt: fmt.format(v) if v is not None else "–"
                out.append(f"| {label} | {k} | " + ", ".join(f"{100 * (a - b):+.1f}" for a, b in zip(xs, ys))
                           + f" | {100 * m:+.2f} | {f(sd and 100 * sd, '{:.2f}')} | {f(t, '{:.2f}')} | {f(p, '{:.3f}')} | "
                           + boot(qd, f"{bench}{label}{k}") + " |")
        out.append("")

    def plist(x, y, batches=("B",)):
        return [(RUNS[(x, b)][s], RUNS[(y, b)][s]) for b in batches if (x, b) in RUNS and (y, b) in RUNS
                for s in sorted(RUNS[(x, b)]) if s in RUNS[(y, b)] and RUNS[(x, b)][s] in S and RUNS[(y, b)][s] in S]
    compare("Batch B, paired by seed", [(f"{x} − {y}", plist(x, y)) for x, y in PAIRS_B])
    compare("Both batches, each pair within its batch", [(f"{x} − {y}", plist(x, y, ("A", "B")))
                                                          for x, y in (("collision", "grpo"), ("csr", "grpo"))])

if __name__ == "__main__":
    out = ["# Run-level scores and seed-paired comparisons\n"]
    for b in SETS:
        if (RES / b).is_dir(): analyse(b, out)
    txt = "\n".join(out); print(txt); (Path(__file__).parent / os.environ.get("OUT", "seeds.md")).write_text(txt + "\n")
