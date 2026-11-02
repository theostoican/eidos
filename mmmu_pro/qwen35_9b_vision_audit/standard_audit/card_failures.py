#!/usr/bin/env python
"""Failure analysis of the model-card defaults (T=1.0, top_p .95, top_k 20, presence 1.5) on
MMMU-Pro standard (10 options): all 1,729 questions x 8 samples from cots/card_t10*, ballot rule.

Sections: outcome taxonomy per question (how the 8 ballots split), structure of the failures
(one consistent wrong answer vs scattered), breakdowns by subject / image type / difficulty /
image count / image size, answer-letter position effects, trace length, and a perception proxy
(per-question visual-premise soundness from the T=1.2 visual-premise run, vp_t12/).

  python card_failures.py [--out outputs/RESULT_CARD_FAILURES.md]
"""
import argparse, collections, glob, gzip, json, random, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from analyze import parse_answer, majk_cell

K = 8
LETTERS = "ABCDEFGHIJ"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="cots/card_t10.shard*.jsonl.gz")
    ap.add_argument("--vp", default="vp_t12/outputs/vp_verdicts.jsonl")
    ap.add_argument("--out", default="outputs/RESULT_CARD_FAILURES.md")
    ap.add_argument("--json", default="outputs/card_failures_questions.json")
    a = ap.parse_args()

    cells, gold, subj, toks, fin = collections.defaultdict(dict), {}, {}, collections.defaultdict(dict), collections.defaultdict(dict)
    for f in sorted(glob.glob(a.card)):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            ans = parse_answer(r["text"], r["n_options"]) if r["finish_reason"] == "stop" else None
            q, s = r["id"], r["sample_idx"]
            cells[q][s] = ans; gold[q] = r["gold"]; subj[q] = r["subject"]
            toks[q][s] = r["out_tokens"]; fin[q][s] = r["finish_reason"]
    qs = sorted(q for q in cells if len(cells[q]) == K)

    from datasets import load_dataset
    ds = load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test")
    meta = {}
    for row in ds:
        if row["id"] not in cells: continue
        ims = [row[f"image_{i}"] for i in range(1, 8) if row.get(f"image_{i}") is not None]
        meta[row["id"]] = {"img_type": str(row.get("img_type")), "difficulty": row.get("topic_difficulty"),
                           "n_images": len(ims), "mpx": ims[0].size[0] * ims[0].size[1] / 1e6,
                           "min_side": min(ims[0].size), "q_len": len(row["question"])}

    # perception proxy: premise soundness per question from the T=1.2 run (all top_p <= 0.85)
    snd = collections.defaultdict(lambda: [0, 0, 0])
    if Path(a.vp).is_file():
        for l in open(a.vp):
            r = json.loads(l)
            if r["top_p"] <= 0.85:
                x = snd[r["id"]]; x[0] += r["n_sound"]; x[1] += r["n_unsound"]; x[2] += 1
    sound = {q: s / (s + u) for q, (s, u, n) in snd.items() if s + u >= 20}

    rng = random.Random(0)
    Q = {}
    for q in qs:
        b = [cells[q][s] for s in range(K)]
        valid = [x for x in b if x is not None]
        kc = sum(x == gold[q] for x in b)
        wrong = collections.Counter(x for x in valid if x != gold[q])
        top_w, top_n = (wrong.most_common(1)[0] if wrong else (None, 0))
        vote = majk_cell(b, gold[q], K, 400, rng)
        if vote >= 0.5 and kc >= 7: cat = "A solid right (7-8/8)"
        elif vote >= 0.5: cat = "B right, contested (vote right, <7/8)"
        elif kc >= 1: cat = "C outvoted (correct sampled, vote wrong)"
        elif top_n >= 5: cat = "D never right, one consistent wrong answer (>=5/8)"
        else: cat = "E never right, scattered"
        Q[q] = {"k_correct": kc, "vote": vote, "cat": cat, "distinct": len(set(valid)), "spoiled": K - len(valid),
                "top_wrong": top_w, "top_wrong_n": top_n, "gold": gold[q], "subject": subj[q],
                "mean_tokens": float(np.mean([toks[q][s] for s in range(K)])),
                "soundness": sound.get(q), **meta.get(q, {})}
    json.dump(Q, open(a.json, "w"), indent=1)

    n = len(qs)
    kc = np.array([Q[q]["k_correct"] for q in qs]); vote = np.array([Q[q]["vote"] for q in qs])
    L = [f"# Failure analysis: model-card defaults on MMMU-Pro standard (10 options)\n",
         f"Qwen3.5-9B, T=1.0, top_p 0.95, top_k 20, presence 1.5 | {n} questions x {K} samples | ballot rule\n",
         f"maj@1 {kc.mean()/K:.4f} | maj@8 {vote.mean():.4f} | pass@8 {(kc>0).mean():.4f} | "
         f"spoiled ballots {sum(Q[q]['spoiled'] for q in qs)} of {n*K}\n",
         "## 1. How the 8 ballots split\n", "| outcome | questions | share | mean distinct answers | mean premise soundness |", "|---|---|---|---|---|"]
    cats = sorted({Q[q]["cat"] for q in qs})
    for c in cats:
        sub = [q for q in qs if Q[q]["cat"] == c]
        sv = [Q[q]["soundness"] for q in sub if Q[q]["soundness"] is not None]
        L.append(f"| {c} | {len(sub)} | {len(sub)/n*100:.1f}% | {np.mean([Q[q]['distinct'] for q in sub]):.2f} | "
                 f"{np.mean(sv):.3f} (n={len(sv)}) |")
    L += ["", "Correct ballots per question (of 8):", "", "| " + " | ".join(str(i) for i in range(K + 1)) + " |",
          "|" + "---|" * (K + 1), "| " + " | ".join(str(int((kc == i).sum())) for i in range(K + 1)) + " |"]

    fails = [q for q in qs if Q[q]["vote"] < 0.5]
    L += ["", f"## 2. Structure of the {len(fails)} vote failures\n"]
    tw = np.array([Q[q]["top_wrong_n"] for q in fails])
    L += [f"- the single most common wrong answer holds >=5 of 8 ballots in **{(tw>=5).sum()}** ({(tw>=5).mean()*100:.0f}%), "
          f"all 8 in {(tw==8).sum()}; 3-4 ballots in {((tw>=3)&(tw<=4)).sum()}; <=2 in {(tw<=2).sum()}",
          f"- the correct answer was sampled at least once in **{sum(Q[q]['k_correct']>0 for q in fails)}** ({np.mean([Q[q]['k_correct']>0 for q in fails])*100:.0f}%)",
          f"- mean distinct answers: failures {np.mean([Q[q]['distinct'] for q in fails]):.2f} vs successes "
          f"{np.mean([Q[q]['distinct'] for q in qs if Q[q]['vote']>=0.5]):.2f}"]

    def table(title, key, order=None, minn=15):
        groups = collections.defaultdict(list)
        for q in qs:
            groups[key(q)].append(q)
        rows = []
        for g, sub in groups.items():
            if len(sub) < minn: continue
            k_ = np.array([Q[q]["k_correct"] for q in sub]); v_ = np.array([Q[q]["vote"] for q in sub])
            never = np.mean(k_ == 0); outv = np.mean((v_ < 0.5) & (k_ > 0))
            rows.append((g, len(sub), k_.mean() / K, v_.mean(), (k_ > 0).mean(), outv, never))
        rows.sort(key=(lambda r: order.index(r[0]) if order and r[0] in order else 0) if order else (lambda r: r[3]))
        out = ["", f"## {title}\n", "| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |", "|---|---|---|---|---|---|---|"]
        out += [f"| {g} | {m} | {a1:.3f} | {a8:.3f} | {p8:.3f} | {o*100:.1f}% | {nv*100:.1f}% |" for g, m, a1, a8, p8, o, nv in rows]
        return out

    L += table("3. By subject (sorted by maj@8)", lambda q: Q[q]["subject"])
    L += table("4. By difficulty", lambda q: str(Q[q].get("difficulty")))
    L += table("5. By number of images", lambda q: "1" if Q[q].get("n_images") == 1 else "2+")
    mp = np.array([Q[q].get("mpx", np.nan) for q in qs]); cut = np.nanpercentile(mp, [25, 50, 75])
    def mpbin(q):
        v = Q[q].get("mpx", np.nan)
        return ["Q1 smallest", "Q2", "Q3", "Q4 largest"][int(np.searchsorted(cut, v))]
    L += table(f"6. By image size (megapixel quartiles of image 1; cuts {cut[0]:.2f} / {cut[1]:.2f} / {cut[2]:.2f} MP)", mpbin,
               order=["Q1 smallest", "Q2", "Q3", "Q4 largest"])
    # image type: first listed type
    def itype(q):
        t = Q[q].get("img_type", "")
        try: t = eval(t)[0] if t.startswith("[") else t
        except Exception: pass
        return str(t)
    L += table("7. By image type (first listed; groups with >=25 questions)", itype, minn=25)

    # letter position
    L += ["", "## 8. Answer-letter position\n", "| letter | gold share | predicted share (valid ballots) | maj@1 when gold | share of wrong ballots |", "|---|---|---|---|---|"]
    allb = [(cells[q][s], gold[q]) for q in qs for s in range(K) if cells[q][s] is not None]
    gcount = collections.Counter(gold[q] for q in qs); pcount = collections.Counter(p for p, _ in allb)
    wcount = collections.Counter(p for p, g in allb if p != g); nw = sum(wcount.values())
    for ch in LETTERS:
        sub = [q for q in qs if gold[q] == ch]
        acc = np.mean([Q[q]["k_correct"] for q in sub]) / K if sub else float("nan")
        L.append(f"| {ch} | {gcount[ch]/n*100:.1f}% | {pcount[ch]/len(allb)*100:.1f}% | {acc:.3f} | {wcount[ch]/nw*100:.1f}% |")

    # trace length (sample level)
    S = [(toks[q][s], cells[q][s] == gold[q], fin[q][s] != "stop") for q in qs for s in range(K)]
    t = np.array([x[0] for x in S]); c = np.array([x[1] for x in S]); tr = np.array([x[2] for x in S])
    edges = np.percentile(t, [0, 20, 40, 60, 80, 100])
    L += ["", "## 9. Reasoning length (per sample)\n", "| output tokens (quintile) | samples | accuracy | truncated |", "|---|---|---|---|"]
    for i in range(5):
        m = (t >= edges[i]) & ((t < edges[i + 1]) if i < 4 else (t <= edges[i + 1]))
        L.append(f"| {edges[i]:.0f}-{edges[i+1]:.0f} | {m.sum()} | {c[m].mean():.3f} | {tr[m].sum()} |")
    # within-question: is the longer sample less often right?
    wq = []
    for q in qs:
        tt = np.array([toks[q][s] for s in range(K)]); cc = np.array([cells[q][s] == gold[q] for s in range(K)], float)
        if 0 < cc.sum() < K and tt.std() > 0:
            wq.append(stats.pointbiserialr(cc, np.log(tt + 1))[0])
    L.append(f"\nWithin a question (only questions with mixed outcomes, n={len(wq)}): mean correlation between "
             f"log length and correctness = {np.mean(wq):+.3f} (t-test p={stats.ttest_1samp(wq, 0).pvalue:.2g}).")
    r_len = stats.spearmanr([Q[q]["mean_tokens"] for q in qs], [Q[q]["k_correct"] for q in qs])
    L.append(f"Across questions: Spearman(mean length, correct ballots) = {r_len[0]:+.3f} (p={r_len[1]:.1g}).")

    # perception proxy
    have = [q for q in qs if Q[q]["soundness"] is not None]
    sv = np.array([Q[q]["soundness"] for q in have]); vv = np.array([Q[q]["vote"] for q in have]); kk = np.array([Q[q]["k_correct"] for q in have])
    cuts = np.percentile(sv, [10, 33.3, 66.7])
    L += ["", "## 10. Perception proxy: visual-premise soundness (from the T=1.2 premise run, same questions)\n",
          f"{len(have)} of {n} questions have a soundness score (>=20 judged premises); {n-len(have)} state too few visual claims.\n",
          "| soundness band | n | maj@1 | maj@8 | pass@8 | never right |", "|---|---|---|---|---|---|"]
    bands = [("lowest 10%", sv <= cuts[0]), ("10-33%", (sv > cuts[0]) & (sv <= cuts[1])),
             ("middle third", (sv > cuts[1]) & (sv <= cuts[2])), ("top third", sv > cuts[2])]
    for name, m in bands:
        L.append(f"| {name} | {m.sum()} | {kk[m].mean()/K:.3f} | {vv[m].mean():.3f} | {(kk[m]>0).mean():.3f} | {(kk[m]==0).mean()*100:.1f}% |")
    none = [q for q in qs if Q[q]["soundness"] is None]
    if none:
        L.append(f"| no score (text-driven) | {len(none)} | {np.mean([Q[q]['k_correct'] for q in none])/K:.3f} | "
                 f"{np.mean([Q[q]['vote'] for q in none]):.3f} | {np.mean([Q[q]['k_correct']>0 for q in none]):.3f} | "
                 f"{np.mean([Q[q]['k_correct']==0 for q in none])*100:.1f}% |")
    rs = stats.spearmanr(sv, kk)
    f_low = np.mean([Q[q]["soundness"] <= cuts[1] for q in fails if Q[q]["soundness"] is not None])
    L.append(f"\nSpearman(soundness, correct ballots) = {rs[0]:+.3f} (p={rs[1]:.1g}). "
             f"Of the vote failures with a score, {f_low*100:.0f}% sit in the lowest soundness third (33% expected if unrelated).")
    txt = "\n".join(L) + "\n"
    Path(a.out).write_text(txt); print(txt)

if __name__ == "__main__":
    main()
