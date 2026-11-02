#!/usr/bin/env python
"""Card-default failures by FRESHLY AUDITED root cause, and where diversity helps.

Labels: audit_card/ -- every one of the card's 464 vote failures was judged from one of the card
run's own wrong traces plus the image (first pass, audit_card/results), then every perception
call, every 'ambiguous / label questionable' call and a 40-case control sample of the
knowledge/reasoning calls were re-examined by an adversarial second reviewer
(audit_card/verify_results). No earlier annotation is used for the labels; section G compares
them with the repo's older audit only as a cross-check.

  python card_failures_audit.py [--out outputs/RESULT_CARD_FAILURES_AUDIT.md]
"""
import argparse, collections, glob, gzip, json, random, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from analyze import parse_answer, majk_cell

K = 8
ORDER = ["perception", "knowledge", "reasoning", "calculation", "ambiguous"]

def load_arm(pattern, top_p=None):
    cells = collections.defaultdict(dict)
    for f in sorted(glob.glob(pattern)):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if top_p is not None and r["top_p"] != top_p: continue
            cells[r["id"]][r["sample_idx"]] = parse_answer(r["text"], r["n_options"]) if r["finish_reason"] == "stop" else None
    return cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/RESULT_CARD_FAILURES_AUDIT.md")
    ap.add_argument("--labels-out", default="audit_card/final_labels.json")
    ap.add_argument("--notebook", default="../MMMU_Pro_premise_findings_all85_v3.ipynb")
    a = ap.parse_args()
    Q = json.load(open("outputs/card_failures_questions.json"))
    first = json.load(open("audit_card/labels.json"))
    ver = {}
    for f in sorted(glob.glob("audit_card/verify_results/vbatch_*.json")):
        for r in json.load(open(f)):
            ver[r["id"]] = r
    final = {}
    for q, v in first.items():
        r = ver.get(q)
        final[q] = {"first": v["root_cause"], "final": (r["final_root_cause"] if r else v["root_cause"]),
                    "reviewed": bool(r), "verdict": r["verdict"] if r else None,
                    "review_type": r["review_type"] if r else None,
                    "gold_defensible": r.get("gold_defensible") if r else None,
                    "correct_sample_reads_fact": r.get("correct_sample_reads_fact") if r else None,
                    "confidence": (r or v).get("confidence"), "first_confidence": v.get("confidence"),
                    "secondary": v.get("secondary_cause", "")}
    json.dump(final, open(a.labels_out, "w"), indent=1)
    fails = sorted(final); n = len(fails)
    gold = {q: Q[q]["gold"] for q in Q}
    rng = random.Random(0)

    L = ["# Card-default vote failures by freshly audited root cause, and where diversity helps\n",
         f"All {n} questions the 8-sample vote gets wrong at the model-card defaults, each judged from the card run's own "
         f"wrong trace and the image; {len(ver)} of them re-examined by an adversarial second reviewer.\n",
         "## A. What the second review did to the first-pass calls\n",
         "| reviewed as | n | confirmed | overturned | overturned to |", "|---|---|---|---|---|"]
    for rt in ("perception", "ambiguous", "control"):
        rs = [v for v in final.values() if v["review_type"] == rt]
        ov = collections.Counter(f"{v['first']}->{v['final']}" for v in rs if v["verdict"] == "refuted")
        L.append(f"| {rt} | {len(rs)} | {sum(v['verdict']=='confirmed' for v in rs)} | {sum(v['verdict']=='refuted' for v in rs)} | "
                 + (", ".join(f"{k} x{c}" for k, c in ov.most_common()) or "-") + " |")
    ctrl = [v for v in final.values() if v["review_type"] == "control"]
    miss = sum(v["final"] == "perception" for v in ctrl)
    unrev = sum((not v["reviewed"]) for v in final.values())
    L.append(f"\nControl sample: {miss} of {len(ctrl)} knowledge/reasoning calls turned out to be perception "
             f"({miss/len(ctrl)*100:.0f}%). Applied to the {unrev} un-reviewed knowledge/reasoning calls that suggests "
             f"about {unrev*miss/len(ctrl):.0f} more perception errors among them.")

    cnt = collections.Counter(v["final"] for v in final.values())
    L += ["", "## B. Final breakdown of the card's vote failures\n",
          "| root cause | questions | share of failures | share of benchmark | outvoted (correct sampled) | one consistent wrong answer (>=5/8) | scattered | pass@8 | distinct answers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        sub = [q for q in fails if final[q]["final"] == c]
        if not sub: continue
        cat = collections.Counter(Q[q]["cat"][0] for q in sub)
        L.append(f"| {c} | {len(sub)} | {len(sub)/n*100:.0f}% | {len(sub)/len(Q)*100:.1f}% | {cat['C']} ({cat['C']/len(sub)*100:.0f}%) | "
                 f"{cat['D']} ({cat['D']/len(sub)*100:.0f}%) | {cat['E']} ({cat['E']/len(sub)*100:.0f}%) | "
                 f"{np.mean([Q[q]['k_correct']>0 for q in sub]):.3f} | {np.mean([Q[q]['distinct'] for q in sub]):.2f} |")
    amb = [q for q in fails if final[q]["final"] == "ambiguous"]
    L.append(f"\n'ambiguous' = the question or its labelled answer was judged defective or indeterminate by both reviewers "
             f"({len(amb)} questions, {len(amb)/len(Q)*100:.1f}% of the benchmark). With those set aside the card's maj@8 on the remaining "
             f"{len(Q)-len(amb)} questions is {np.mean([Q[q]['vote'] for q in Q if q not in set(amb)]):.4f} "
             f"(vs {np.mean([Q[q]['vote'] for q in Q]):.4f} on all).")

    # C. where the perception failures are
    L += ["", "## C. Where the perception failures are\n", "| subject | vote failures | perception | share |", "|---|---|---|---|"]
    bys = collections.defaultdict(list)
    for q in fails: bys[Q[q]["subject"]].append(final[q]["final"])
    for s, v in sorted(bys.items(), key=lambda kv: -sum(x == "perception" for x in kv[1]))[:12]:
        L.append(f"| {s} | {len(v)} | {sum(x=='perception' for x in v)} | {sum(x=='perception' for x in v)/len(v)*100:.0f}% |")

    # D. direct evidence from the card's own correct samples
    P = [q for q in fails if final[q]["final"] == "perception"]
    rd = collections.Counter(final[q]["correct_sample_reads_fact"] for q in P)
    have = sum(v for k, v in rd.items() if k not in (None, "no_correct_sample"))
    L += ["", "## D. Perception failures where the card ALSO produced a correct sample: does it read the image differently?\n",
          f"Of the {len(P)} confirmed perception failures, {have} had a correct card sample for the reviewer to compare.\n",
          "| the correct sample... | n | share |", "|---|---|---|"]
    for k in ("correctly_and_differently", "same_reading_as_wrong_sample", "not_stated"):
        L.append(f"| {k.replace('_', ' ')} | {rd[k]} | {rd[k]/max(have,1)*100:.0f}% |")

    # E. fresh samples
    arms = collections.OrderedDict()
    arms["card sampler, T=1.1 (re-draw)"] = load_arm("cots/card_t11.shard*.jsonl.gz")
    for p in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
        arms[f"T=1.2, top_k off, top_p {p}"] = load_arm("cots/t12_sweep.shard*.jsonl.gz", p)
    def m(arm, sub):
        c = arms[arm]; sub = [q for q in sub if len(c.get(q, {})) == K]
        b = {q: [c[q][s] for s in range(K)] for q in sub}
        return (np.mean([sum(x == gold[q] for x in b[q]) for q in sub]) / K,
                np.mean([majk_cell(b[q], gold[q], K, 400, rng) for q in sub]),
                np.mean([any(x == gold[q] for x in b[q]) for q in sub]))
    L += ["", "## E. Do fresh samples recover the failures? (8 new samples per arm; other arms are NOT card params)\n",
          "| fresh arm | " + " | ".join(f"{c}: maj@8 / pass@8" for c in ORDER if cnt[c] >= 20) + " |",
          "|---|" + "---|" * sum(cnt[c] >= 20 for c in ORDER)]
    for arm in arms:
        row = [arm]
        for c in ORDER:
            if cnt[c] < 20: continue
            _, a8, p8 = m(arm, [q for q in fails if final[q]["final"] == c])
            row.append(f"{a8:.3f} / {p8:.3f}")
        L.append("| " + " | ".join(row) + " |")
    pooled = {q: [arms[x][q][s] for x in arms for s in range(K) if len(arms[x].get(q, {})) == K] for q in fails}
    def passk(b, g, k, B=300):
        c = [x == g for x in b]
        return float(any(c)) if k >= len(c) else np.mean([any(rng.sample(c, k)) for _ in range(B)])
    L += ["", "Pooled 56 extra samples per question (the re-draw plus the six T=1.2 arms):\n",
          "| root cause | n | P(correct) per sample | pass@8 | pass@16 | pass@32 | pass@56 | never correct in 56 | majority of 56 correct |", "|---|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        sub = [q for q in fails if final[q]["final"] == c and len(pooled[q]) == 56]
        if len(sub) < 20: continue
        pc = np.array([np.mean([x == gold[q] for x in pooled[q]]) for q in sub])
        L.append(f"| {c} | {len(sub)} | {pc.mean():.3f} | " + " | ".join(f"{np.mean([passk(pooled[q], gold[q], k) for q in sub]):.3f}" for k in (8, 16, 32, 56))
                 + f" | {np.mean(pc==0)*100:.0f}% | {np.mean([majk_cell(pooled[q], gold[q], 56, 400, rng) for q in sub]):.3f} |")
    L += ["", "Questions the card NEVER answers correctly (0 of 8): recovered by any of the 56 extra samples?\n",
          "| root cause | n never-right | recovered at least once | re-draw pass@8 | T=1.2 top_p 0.8 pass@8 | T=1.2 top_p 0.85 pass@8 |", "|---|---|---|---|---|---|"]
    for c in ORDER:
        nv = [q for q in fails if final[q]["final"] == c and Q[q]["k_correct"] == 0 and len(pooled[q]) == 56]
        if len(nv) < 10: continue
        L.append(f"| {c} | {len(nv)} | {np.mean([any(x==gold[q] for x in pooled[q]) for q in nv])*100:.0f}% | "
                 f"{m('card sampler, T=1.1 (re-draw)', nv)[2]:.3f} | {m('T=1.2, top_k off, top_p 0.8', nv)[2]:.3f} | {m('T=1.2, top_k off, top_p 0.85', nv)[2]:.3f} |")

    # F. crop views on the audited failures inside the 345-question view experiment
    try:
        import compare_views as cv
        ids = set(json.load(open("outputs/views_q345_ids.json")))
        C = {nm: cv.load(p, ids) for nm, p in (("control", "outputs/views_control.jsonl"), ("crop8", "outputs/views_crop8.jsonl"))}
        qs = sorted(ids); S = {nm: cv.summarise(C[nm][0], gold, qs, rng) for nm in C}; ix = {q: i for i, q in enumerate(qs)}
        L += ["", "## F. Zoomed views (crop8) vs the format-matched control, on the audited failures inside the 345-question set\n",
              "| root cause | n | control maj@8 | crop8 maj@8 | diff | control pass@8 | crop8 pass@8 |", "|---|---|---|---|---|---|---|"]
        for c in ORDER:
            sub = [ix[q] for q in fails if q in ix and final[q]["final"] == c]
            if len(sub) < 8: continue
            sub = np.array(sub)
            L.append(f"| {c} | {len(sub)} | {S['control']['maj8'][sub].mean():.3f} | {S['crop8']['maj8'][sub].mean():.3f} | "
                     f"{(S['crop8']['maj8'][sub].mean()-S['control']['maj8'][sub].mean())*100:+.1f} pp | "
                     f"{S['control']['pass8'][sub].mean():.3f} | {S['crop8']['pass8'][sub].mean():.3f} |")
    except Exception as e:
        L.append(f"\n(section F skipped: {e})")

    # G. cross-check against the older audit
    nb = open(a.notebook).read()
    old = set(re.findall(r"(?:test|validation|dev)_[A-Za-z_]+_\d+", nb)) & set(fails)
    oc = collections.Counter(final[q]["final"] for q in old)
    L += ["", "## G. Cross-check with the repo's older audit (not used for the labels)\n",
          f"{len(old)} of the older audit's 85 confirmed perception cases are card vote failures. The fresh audit labels them: "
          + ", ".join(f"{k} {v}" for k, v in oc.most_common()) + f". Agreement on perception: {oc['perception']}/{len(old)} "
          f"({oc['perception']/max(len(old),1)*100:.0f}%)."]
    txt = "\n".join(L) + "\n"
    Path(a.out).write_text(txt); print(txt)

if __name__ == "__main__":
    main()
