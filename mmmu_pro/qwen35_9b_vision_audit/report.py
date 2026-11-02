#!/usr/bin/env python
"""RESULT.md for the Qwen3.5-9B MMMU-Pro VISION audit, against the same model's STANDARD-setting audit.

  python report.py   (after prep.py, the first pass + audit/assemble.py, and the second review)  -> RESULT.md, audit/final_labels.json

Final label = the second reviewer's call where a case was reviewed, else the first pass's (as in the standard audit)."""
import collections, glob, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; A = HERE / "audit"
ORDER = ["perception", "knowledge", "reasoning", "calculation", "ambiguous", "cut_off"]
NAMES = {"A": "solid right (7-8/8)", "B": "right, contested", "C": "outvoted (correct sampled, vote lost)",
         "D": "one consistent wrong answer (>=5/8)", "E": "scattered"}

def wilson(k, n, z=1.96):
    if n == 0: return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def pct(k, n): lo, hi = wilson(k, n); return f"{100 * k / max(n, 1):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"

def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return f"{100 * x.mean():+.2f} pp [{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]"

def final_labels():
    first = json.load(open(A / "labels.json")) if (A / "labels.json").exists() else {}
    ver = {r["id"]: r for f in sorted(glob.glob(str(A / "verify_results" / "vbatch_*.json"))) for r in json.load(open(f))}
    F = {}
    for q, v in first.items():
        r = ver.get(q); fc = r["final_root_cause"] if r else v["root_cause"]
        F[q] = {"first": v["root_cause"], "final": fc, "reviewed": bool(r), "verdict": r["verdict"] if r else None,
                "review_type": r["review_type"] if r else None,
                "perception_kind": ((r or {}).get("perception_kind") or v.get("perception_kind") or "figure") if fc == "perception" else "",
                "correct_sample_reads_fact": (r or {}).get("correct_sample_reads_fact"), "confidence": (r or v).get("confidence"),
                "misread_fact": v.get("misread_fact"), "decisive_error": v.get("decisive_error"), "review_reason": (r or {}).get("reason")}
    return F, ver

def main():
    P = json.load(open(HERE / "outputs" / "questions.json")); F, ver = final_labels()
    json.dump(F, open(A / "final_labels.json", "w"), indent=1, ensure_ascii=False)
    both = [q for q in P if "standard" in P[q]]; N = len(P)
    V = {q: P[q]["vision"] for q in P}; S = {q: P[q]["standard"] for q in both}
    loss = [q for q in P if V[q]["cat"] in "CDE"]; nl = len(loss)
    lab = {q: F[q]["final"] if q in F else None for q in loss}
    L = ["# Qwen3.5-9B on MMMU-Pro vision: where the 8-sample vote loses, and why\n",
         f"All {N} questions of the vision setting (question, options and figure in one screenshot; official cot.vision prompt), "
         f"8 samples each at the model card's thinking defaults, scored and audited exactly like the standard-setting run "
         f"(`../qwen35_9b_cot_diversity/outputs/RESULT_CARD_FAILURES_AUDIT.md`) so the two compare question by question. "
         f"{len(F)} of the {nl} vote losses are audited; {len(ver)} second-reviewed.\n",
         f"## A. Accuracy, vision vs standard (the {len(both)} questions in both runs)\n",
         "| | vision | standard | vision − standard (95% CI) |", "|---|---|---|---|"]
    for key, name in (("pass1", "pass@1"), ("vote", "maj@8"), ("pass_k", "pass@8")):
        L.append(f"| {name} | {np.mean([V[q][key] for q in both]):.4f} | {np.mean([S[q][key] for q in both]):.4f} | "
                 f"{boot([V[q][key] - S[q][key] for q in both])} |")
    L.append(f"| spoiled ballots (cut off / unparsed) | {np.mean([V[q]['spoiled'] for q in both]) / 8:.2%} | {np.mean([S[q]['spoiled'] for q in both]) / 8:.2%} | |")
    if any("vision_2k" in P[q] for q in P):
        sub = [q for q in P if "vision_2k" in P[q]]
        L.append(f"\nWith 16 samples ({len(sub)} questions): vision maj@16 {np.mean([P[q]['vision_2k']['vote'] for q in sub]):.4f}, "
                 f"pass@16 {np.mean([P[q]['vision_2k']['pass_k'] for q in sub]):.4f} (maj@8 on the same questions {np.mean([V[q]['vote'] for q in sub]):.4f}).")
    L += ["", "## B. The vote, question by question\n", "| | vision vote right | vision vote lost |", "|---|---|---|"]
    for ok, name in ((True, "standard vote right"), (False, "standard vote lost")):
        sub = [q for q in both if (S[q]["cat"] in "AB") == ok]
        L.append(f"| {name} ({len(sub)}) | {sum(V[q]['cat'] in 'AB' for q in sub)} | {sum(V[q]['cat'] in 'CDE' for q in sub)} |")
    L += ["", "| vision group | questions | share |", "|---|---|---|"]
    for c in "ABCDE":
        n = sum(V[q]["cat"] == c for q in P); L.append(f"| {c} {NAMES[c]} | {n} | {100 * n / N:.1f}% |")

    L += ["", "## C. What the second review did to the first-pass calls\n", "| reviewed as | n | confirmed | overturned | overturned to |", "|---|---|---|---|---|"]
    for rt in ("perception", "ambiguous", "control"):
        rs = [v for v in F.values() if v["review_type"] == rt]
        ov = collections.Counter((f"{v['first']}->{v['final']}" if v["first"] != v["final"] else f"{v['first']} kept, label defended")
                                 for v in rs if v["verdict"] == "refuted")
        L.append(f"| {rt} | {len(rs)} | {sum(v['verdict'] == 'confirmed' for v in rs)} | {sum(v['verdict'] == 'refuted' for v in rs)} | "
                 + (", ".join(f"{k} x{c}" for k, c in ov.most_common()) or "-") + " |")
    ctrl = [v for v in F.values() if v["review_type"] == "control"]; miss = sum(v["final"] == "perception" for v in ctrl)
    unrev = sum(1 for v in F.values() if not v["reviewed"] and v["final"] in ("knowledge", "reasoning", "calculation"))
    if ctrl: L.append(f"\nControl sample: {miss} of {len(ctrl)} turned out to be perception; applied to the {unrev} un-reviewed "
                      f"knowledge/reasoning/calculation calls, about {unrev * miss / len(ctrl):.0f} more perception errors among them.")
    missing = sorted({c["id"] for f in glob.glob(str(A / "verify_cases" / "vbatch_*.json")) for c in json.load(open(f))} - set(ver))
    if missing: L.append(f"\n**WARNING: {len(missing)} selected cases have no second review yet** (`build_verify.py --missing`).")

    L += ["", f"## D. The {nl} vision vote losses by root cause\n",
          "| root cause | losses | share of losses | share of all questions | outvoted | one consistent wrong (>=5/8) | scattered | pass@8 | distinct answers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in ORDER + [None]:
        sub = [q for q in loss if lab[q] == c]
        if not sub: continue
        k = collections.Counter(V[q]["cat"] for q in sub); f = lambda x: f"{k[x]} ({100 * k[x] / len(sub):.0f}%)"
        L.append(f"| {c or 'not audited'} | {len(sub)} | {pct(len(sub), nl)} | {100 * len(sub) / N:.1f}% | {f('C')} | {f('D')} | {f('E')} | "
                 f"{np.mean([V[q]['pass_k'] for q in sub]):.3f} | {np.mean([V[q]['distinct'] for q in sub]):.2f} |")
    P_ = [q for q in loss if lab[q] == "perception"]; kinds = collections.Counter(F[q]["perception_kind"] for q in P_)
    L.append(f"\nPerception losses by what was misread: figure {kinds['figure']}, rendered question/option text {kinds['text']}.")

    L += ["", "## E. How concentrated the wrong answers are (vision vote losses)\n",
          "| root cause | n | pass@1 | pass@8 | leading wrong answer >=5/8 | 3-4/8 | <=2/8 | P(two wrong samples agree) |", "|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        sub = [q for q in loss if lab[q] == c]
        if len(sub) < 5: continue
        t = np.array([V[q]["top_wrong_n"] for q in sub]); wa = [V[q]["wrong_agree"] for q in sub if V[q]["wrong_agree"] is not None]
        L.append(f"| {c} | {len(sub)} | {np.mean([V[q]['pass1'] for q in sub]):.3f} | {np.mean([V[q]['pass_k'] for q in sub]):.3f} | "
                 f"{np.mean(t >= 5):.0%} | {np.mean((t >= 3) & (t <= 4)):.0%} | {np.mean(t <= 2):.0%} | {np.mean(wa):.2f} |")

    L += ["", "## F. The same question in both settings\n"]
    sb = [q for q in loss if q in S and S[q]["cat"] in "CDE" and P[q].get("standard_root_cause") and lab[q]]
    L += [f"Questions lost in both settings and audited in both ({len(sb)}): vision root cause (rows) vs standard (columns).\n",
          "| vision \\ standard | " + " | ".join(ORDER[:5]) + " |", "|---|" + "---|" * 5]
    for c in ORDER:
        row = [q for q in sb if lab[q] == c]
        if row: L.append(f"| {c} | " + " | ".join(str(sum(P[q]['standard_root_cause'] == d for q in row)) for d in ORDER[:5]) + " |")
    if sb: L.append(f"\nSame root cause in both settings on {sum(lab[q] == P[q]['standard_root_cause'] for q in sb)} of {len(sb)}.")
    vo = [q for q in loss if q in S and S[q]["cat"] in "AB"]
    k = collections.Counter(lab[q] for q in vo); kk = collections.Counter(F[q]["perception_kind"] for q in vo if lab[q] == "perception")
    L.append(f"\nLost only in the vision setting (the standard vote was right): {len(vo)} questions; root causes "
             + (", ".join(f"{c} {n}" for c, n in k.most_common()) or "none") + f"; perception split text {kk['text']} / figure {kk['figure']}.")

    rd = collections.Counter(F[q]["correct_sample_reads_fact"] for q in P_ if V[q]["cat"] == "C")
    have = sum(v for kx, v in rd.items() if kx not in (None, "no_correct_sample"))
    L += ["", "## G. Outvoted perception losses: does the correct sample read the screenshot differently?\n",
          "| the correct sample... | n |", "|---|---|"] + [f"| {kx.replace('_', ' ')} | {rd[kx]} |" for kx in
                                                    ("correctly_and_differently", "same_reading_as_wrong_sample", "not_stated")] + [f"\n({have} compared.)"]
    L += ["", "## H. Confirmed perception losses\n", "| id | kind | ballots (gold) | what the model read vs what the screenshot shows |", "|---|---|---|---|"]
    for q in sorted(P_):
        L.append(f"| {q} | {F[q]['perception_kind']} | {V[q]['ballots']} ({P[q]['gold']}) | "
                 f"{(F[q]['misread_fact'] or F[q]['review_reason'] or F[q]['decisive_error'] or '').replace('|', '/').replace(chr(10), ' ')} |")
    L += ["", "## How this was made\n", "See HANDOFF.md: generate.sh -> prep.py -> build_cases.py -> first pass (audit/INSTRUCTIONS.md) -> "
          "audit/assemble.py -> build_verify.py -> second pass (audit/VERIFY_INSTRUCTIONS.md) -> report.py, charts.py."]
    (HERE / "RESULT.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
