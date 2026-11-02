#!/usr/bin/env python
"""Card-default failures broken down by AUDITED root cause, and where sampling diversity helps.

Slices (labels from the repo's earlier vision audit of the single-sample thinking run,
commit 5aa5ed6 / 8e5d6f3: every one of its 523 wrong answers was examined against the image):
  P  confirmed perception error (85 questions; two vision agents agreed)
  N  audited wrong, NOT confirmed perception (438: reasoning 247 / knowledge 155 / calculation 12 /
     ambiguous 10 / unconfirmed perception 12 -- per-case labels for these were not committed)
  U  not audited (the single-sample run answered it correctly; 1,206 questions)

Evidence looked for, per slice:
  A. how the card's 8 ballots fail (outvoted vs one consistent wrong answer vs scattered)
  B. whether FRESH samples recover the answer: a near-replicate of the card (T=1.1, same sampler)
     vs the more diverse T=1.2 / top_k-off arms, and pass@k over the pooled 56 extra samples
  C. whether, within a question, the traces that answer correctly state different (sounder)
     visual premises, and whether questions with more diverse premises get the answer more often
  D. the audit notebook's own 15-chain result for the 85 perception cases

  python card_failures_perception.py --audit-run <results.jsonl.gz of the thinking-full run>
"""
import argparse, collections, glob, gzip, json, random, re, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from analyze import parse_answer, majk_cell

K = 8

def load_arm(pattern, top_p=None):
    cells, corr = collections.defaultdict(dict), {}
    for f in sorted(glob.glob(pattern)):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if top_p is not None and r["top_p"] != top_p: continue
            cells[r["id"]][r["sample_idx"]] = parse_answer(r["text"], r["n_options"]) if r["finish_reason"] == "stop" else None
    return cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-run", required=True)
    ap.add_argument("--notebook", default="../MMMU_Pro_premise_findings_all85_v3.ipynb")
    ap.add_argument("--out", default="outputs/RESULT_CARD_FAILURES_PERCEPTION.md")
    a = ap.parse_args()
    Q = json.load(open("outputs/card_failures_questions.json"))
    qs = sorted(Q); gold = {q: Q[q]["gold"] for q in qs}
    nb = open(a.notebook).read()
    P = set(re.findall(r"(?:test|validation|dev)_[A-Za-z_]+_\d+", nb)) & set(qs)
    wrong1 = {json.loads(l)["id"] for l in gzip.open(a.audit_run, "rt") if not json.loads(l).get("correct")} & set(qs)
    N = wrong1 - P; U = set(qs) - wrong1
    SL = [("P perception (audited)", P), ("N audited, not perception", N), ("U not audited", U)]
    fail = {q for q in qs if Q[q]["vote"] < 0.5}
    rng = random.Random(0)
    L = ["# Card-default failures by audited root cause, and where diversity helps\n",
         f"{len(qs)} questions x {K} samples at the model-card defaults. Slices: P = {len(P)} confirmed perception errors, "
         f"N = {len(N)} audited wrong but not perception (mostly reasoning / knowledge), U = {len(U)} not audited.\n",
         "## A. How the card fails, by slice\n",
         "| slice | n | maj@1 | maj@8 | pass@8 | vote failures | of those: outvoted | one consistent wrong (>=5/8) | scattered | distinct answers (failures) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, S in SL + [("ALL", set(qs))]:
        sub = sorted(S); f = [q for q in sub if q in fail]
        cat = collections.Counter(Q[q]["cat"][0] for q in f)
        L.append(f"| {name} | {len(sub)} | {np.mean([Q[q]['k_correct'] for q in sub])/K:.3f} | {np.mean([Q[q]['vote'] for q in sub]):.3f} | "
                 f"{np.mean([Q[q]['k_correct']>0 for q in sub]):.3f} | {len(f)} ({len(f)/len(sub)*100:.0f}%) | "
                 f"{cat['C']} ({cat['C']/max(len(f),1)*100:.0f}%) | {cat['D']} ({cat['D']/max(len(f),1)*100:.0f}%) | "
                 f"{cat['E']} ({cat['E']/max(len(f),1)*100:.0f}%) | {np.mean([Q[q]['distinct'] for q in f]):.2f} |")
    share = {n: len(S & fail) / len(fail) for n, S in SL}
    L.append("\nShare of the card's " + str(len(fail)) + " vote failures: " + ", ".join(f"{n} {v*100:.0f}%" for n, v in share.items()) + ".")

    # ---------- B. fresh samples ----------
    arms = collections.OrderedDict()
    arms["card T=1.1 (near-replicate)"] = load_arm("cots/card_t11.shard*.jsonl.gz")
    for p in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
        arms[f"T=1.2 top_k off, top_p {p}"] = load_arm("cots/t12_sweep.shard*.jsonl.gz", p)
    arms["T=1.2 top_k off, top_p 0.95"] = load_arm("cots/t12_p095.shard*.jsonl.gz", 0.95)
    def m(arm, sub):
        c = arms[arm]; sub = [q for q in sub if len(c.get(q, {})) == K]
        b = {q: [c[q][s] for s in range(K)] for q in sub}
        return (len(sub), np.mean([sum(x == gold[q] for x in b[q]) for q in sub]) / K,
                np.mean([majk_cell(b[q], gold[q], K, 400, rng) for q in sub]),
                np.mean([any(x == gold[q] for x in b[q]) for q in sub]))
    L += ["", "## B. Do fresh samples recover the card's vote failures?\n",
          "Questions = the card's vote failures in each slice. Every arm is 8 fresh samples, so the card-replicate row is "
          "the regression-to-the-mean baseline; rows below it add sampling diversity.\n"]
    for name, S in SL:
        f = sorted(S & fail)
        L += [f"\n**{name}: {len(f)} card vote failures**\n", "| fresh arm | n | maj@1 | maj@8 | pass@8 |", "|---|---|---|---|---|"]
        for arm in arms:
            n_, a1, a8, p8 = m(arm, f)
            L.append(f"| {arm} | {n_} | {a1:.3f} | {a8:.3f} | {p8:.3f} |")
    # pooled pass@k over the 56 non-collapsed extra samples (T=1.1 card + T=1.2 top_p 0.5-0.85)
    pool_arms = [x for x in arms if "0.95" not in x]
    pooled = {q: [arms[x][q][s] for x in pool_arms for s in range(K) if q in arms[x] and len(arms[x][q]) == K] for q in qs}
    L += ["", "Pooled extra samples (card T=1.1 + the six T=1.2 arms = 56 per question), on the card's vote failures:\n",
          "| slice | n | P(correct) per sample | pass@8 | pass@16 | pass@32 | pass@56 | never correct in 56 | majority of 56 correct |", "|---|---|---|---|---|---|---|---|---|"]
    def passk(b, g, k, B=300):
        c = [x == g for x in b]
        if k >= len(c): return float(any(c))
        return np.mean([any(rng.sample(c, k)) for _ in range(B)])
    stash = {}
    for name, S in SL + [("ALL failures", set(qs))]:
        f = [q for q in sorted(S & fail) if len(pooled[q]) == 56]
        pc = np.array([np.mean([x == gold[q] for x in pooled[q]]) for q in f])
        maj = np.mean([majk_cell(pooled[q], gold[q], 56, 400, rng) for q in f])
        stash[name] = (f, pc)
        L.append(f"| {name} | {len(f)} | {pc.mean():.3f} | " + " | ".join(f"{np.mean([passk(pooled[q], gold[q], k) for q in f]):.3f}" for k in (8, 16, 32, 56))
                 + f" | {np.mean(pc==0)*100:.0f}% | {maj:.3f} |")
    # the hard core: card never right (0/8)
    L += ["", "Questions the card NEVER answers correctly (0 of 8), by slice: recovered by any of the 56 extra samples?\n",
          "| slice | n never-right | recovered at least once | P(correct) per extra sample | T=1.1 replicate pass@8 | T=1.2 top_p 0.8 pass@8 |", "|---|---|---|---|---|---|"]
    for name, S in SL:
        nv = [q for q in sorted(S) if Q[q]["k_correct"] == 0 and len(pooled[q]) == 56]
        pc = np.array([np.mean([x == gold[q] for x in pooled[q]]) for q in nv])
        L.append(f"| {name} | {len(nv)} | {np.mean(pc>0)*100:.0f}% | {pc.mean():.3f} | {m('card T=1.1 (near-replicate)', nv)[3]:.3f} | {m('T=1.2 top_k off, top_p 0.8', nv)[3]:.3f} |")

    # ---------- C. premises ----------
    tr = collections.defaultdict(list)       # q -> [(correct, n_unsound, n_sound, top_p)]
    for l in open("vp_t12/outputs/vp_verdicts.jsonl"):
        r = json.loads(l)
        if r["top_p"] <= 0.85:
            tr[r["id"]].append((bool(r["answer_correct"]), r["n_unsound"], r["n_sound"], r["top_p"]))
    vend = collections.defaultdict(list)
    for c in json.load(open("vp_t12/outputs/vp_diversity_cells.json")):
        if c["top_p"] <= 0.85 and c.get("vendi_cell") is not None: vend[c["id"]].append(c["vendi_cell"])
    L += ["", "## C. Visual premises (T=1.2 premise run: 48 judged traces per question, top_p 0.5-0.85)\n",
          "Within a question that has both correct and wrong traces: do the correct traces carry fewer unsound visual premises?\n",
          "| slice | questions with both | unsound premises / trace: wrong | correct | paired diff (wrong - correct) | p | questions where wrong traces have more |", "|---|---|---|---|---|---|---|"]
    for name, S in SL:
        d, w_, c_ = [], [], []
        for q in S:
            t = tr.get(q, [])
            cw = [u for ok, u, s, p in t if not ok]; cc = [u for ok, u, s, p in t if ok]
            if len(cw) >= 3 and len(cc) >= 3:
                d.append(np.mean(cw) - np.mean(cc)); w_.append(np.mean(cw)); c_.append(np.mean(cc))
        d = np.array(d)
        L.append(f"| {name} | {len(d)} | {np.mean(w_):.3f} | {np.mean(c_):.3f} | {d.mean():+.3f} | {stats.ttest_1samp(d, 0).pvalue:.2g} | {np.mean(d>0)*100:.0f}% |")
    L += ["", "Across questions in a slice: does more premise diversity go with getting the answer more often?\n",
          "| slice | n | Spearman(premise Vendi, share of correct traces) | p | mean Vendi: answer ever sampled (card) | never sampled |", "|---|---|---|---|---|---|"]
    for name, S in SL:
        sub = [q for q in S if q in vend and len(tr.get(q, [])) >= 20]
        v = np.array([np.mean(vend[q]) for q in sub]); pc = np.array([np.mean([ok for ok, *_ in tr[q]]) for q in sub])
        r = stats.spearmanr(v, pc)
        ev = [np.mean(vend[q]) for q in sub if Q[q]["k_correct"] > 0]; nv = [np.mean(vend[q]) for q in sub if Q[q]["k_correct"] == 0]
        L.append(f"| {name} | {len(sub)} | {r[0]:+.3f} | {r[1]:.2g} | {np.mean(ev):.3f} (n={len(ev)}) | {np.mean(nv) if nv else float('nan'):.3f} (n={len(nv)}) |")

    # ---------- D. the audit notebook's 15 chains ----------
    rec = [int(x) for x in re.findall(r"recovered in \*\*(\d+)/15\*\* chains", nb)]
    if rec:
        rec = np.array(rec)
        L += ["", "## D. The audit notebook's own 15 chains on the 85 perception cases (one sample per top_p, 0.2-1.0)\n",
              f"Answer recovered in at least one of 15 chains: **{np.mean(rec>0)*100:.0f}%** of the {len(rec)} cases; in a majority (>=8): {np.mean(rec>=8)*100:.0f}%; "
              f"never: {np.mean(rec==0)*100:.0f}%. Mean chains correct: {rec.mean():.1f} of 15.",
              "Notebook findings (vision-audited premises): 427 of 441 misread premises are absent from at least one chain; "
              "one-off premises are misreads 59% of the time against 6% for premises asserted by all 15 chains; "
              "correct-answer chains carry 0.72 misreads against 1.67 for wrong-answer chains."]
    txt = "\n".join(L) + "\n"
    Path(a.out).write_text(txt); print(txt)

if __name__ == "__main__":
    main()
