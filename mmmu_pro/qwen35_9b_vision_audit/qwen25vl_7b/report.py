#!/usr/bin/env python
"""Report of the root-cause audit of Qwen2.5-VL-7B-Instruct's wrong answers on MMMU-Pro (vision, 200 questions, greedy).

Labels: every wrong answer judged from the model's response plus the screenshot (audit/results, first pass); every
perception call, every ambiguous / label-questionable call and a random control sample of the other calls re-examined by
an adversarial second reviewer (audit/verify_results). Cross-checks: the original notebook's self-judge labels
(src/diagnosed_wrong.json) and Qwen3.5-9B on the same questions (../standard_audit).

  python report.py   -> RESULT.md, audit/final_labels.json
"""
import collections, glob, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NINEB = HERE.parent / "standard_audit"            # the Qwen3.5-9B standard-setting audit
ORDER = ["perception", "knowledge", "reasoning", "calculation", "ambiguous", "cut_off"]

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def pct(k, n): lo, hi = wilson(k, n); return f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"

def main():
    R = json.load(open(HERE / "src" / "raw_results.json")); N = len(R); ncorrect = sum(str(r["correct"]) == "True" for r in R)
    first = json.load(open(HERE / "audit" / "labels.json"))
    cases = {c["id"]: c for f in sorted(glob.glob(str(HERE / "audit" / "cases" / "batch_*.json"))) for c in json.load(open(f))}
    ver = {r["id"]: r for f in sorted(glob.glob(str(HERE / "audit" / "verify_results" / "vbatch_*.json"))) for r in json.load(open(f))}
    final = {}
    for q, v in first.items():
        r = ver.get(q); fc = r["final_root_cause"] if r else v["root_cause"]
        kind = ((r or {}).get("perception_kind") or v.get("perception_kind") or "figure") if fc == "perception" else ""
        final[q] = {"first": v["root_cause"], "final": fc, "perception_kind": kind, "reviewed": bool(r),
                    "verdict": r["verdict"] if r else None, "review_type": r["review_type"] if r else None,
                    "gold_defensible": r.get("gold_defensible") if r else None, "confidence": (r or v).get("confidence"),
                    "decisive_error": v.get("decisive_error"), "misread_fact": v.get("misread_fact"),
                    "review_reason": r.get("reason") if r else None, "subject": cases[q]["subject"], "cut_off": cases[q]["response_cut_off"]}
    json.dump(final, open(HERE / "audit" / "final_labels.json", "w"), indent=1, ensure_ascii=False)
    F = sorted(final); n = len(F); cnt = collections.Counter(final[q]["final"] for q in F)

    L = ["# Why Qwen2.5-VL-7B fails on MMMU-Pro (vision): a two-pass root-cause audit\n",
         f"Qwen2.5-VL-7B-Instruct, MMMU-Pro **vision** setting (question, options and figure in one screenshot), a fixed random "
         f"sample of {N} test questions, one greedy response each (1,024 new tokens). Accuracy {ncorrect}/{N} = {ncorrect / N:.3f}. "
         f"Every one of the {n} wrong answers was judged from the response and the screenshot by a first auditor; {len(ver)} were "
         f"re-examined by an adversarial second reviewer (all perception and ambiguous calls, plus a random control sample).\n",
         "## A. What the second review did to the first-pass calls\n",
         "| reviewed as | n | confirmed | overturned | overturned to |", "|---|---|---|---|---|"]
    for rt in ("perception", "ambiguous", "control"):
        rs = [v for v in final.values() if v["review_type"] == rt]
        ov = collections.Counter((f"{v['first']}->{v['final']}" if v["first"] != v["final"] else f"{v['first']} kept, label defended")
                                 for v in rs if v["verdict"] == "refuted")
        L.append(f"| {rt} | {len(rs)} | {sum(v['verdict'] == 'confirmed' for v in rs)} | {sum(v['verdict'] == 'refuted' for v in rs)} | "
                 + (", ".join(f"{k} x{c}" for k, c in ov.most_common()) or "-") + " |")
    ctrl = [v for v in final.values() if v["review_type"] == "control"]
    miss = sum(v["final"] == "perception" for v in ctrl); unrev = sum(1 for v in final.values() if not v["reviewed"] and v["final"] in ("knowledge", "reasoning", "calculation"))
    if ctrl:
        L.append(f"\nControl sample: {miss} of {len(ctrl)} knowledge/reasoning/calculation calls turned out to be perception. Applied to the "
                 f"{unrev} un-reviewed calls of those kinds, that suggests about {unrev * miss / len(ctrl):.0f} more perception errors among them.")

    L += ["", "## B. Final breakdown\n",
          f"Shares of the {n} failures with 95% Wilson intervals; 'of all questions' is out of the {N} evaluated.\n",
          "| root cause | failures | share of failures | share of all questions | second-reviewed |", "|---|---|---|---|---|"]
    for c in ORDER:
        if cnt[c]: L.append(f"| {c} | {cnt[c]} | {pct(cnt[c], n)} | {100 * cnt[c] / N:.1f}% | {sum(final[q]['reviewed'] for q in F if final[q]['final'] == c)} |")
    P = [q for q in F if final[q]["final"] == "perception"]; kinds = collections.Counter(final[q]["perception_kind"] for q in P)
    L.append(f"\nPerception failures by what was misread: figure {kinds['figure']}, rendered question/option text {kinds['text']}.")
    co = [q for q in F if final[q]["cut_off"]]
    L.append(f"{len(co)} responses hit the 1,024-token limit before answering (their scored letter is an artefact of the fallback parser); "
             f"their first errors: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(final[q]['final'] for q in co).most_common()) + ".")
    amb = cnt["ambiguous"]
    flag = [q for q in F if final[q]["review_type"] == "ambiguous" and final[q]["verdict"] == "confirmed" and final[q]["final"] != "ambiguous"]
    if flag:
        L.append(f"A further {len(flag)} questions have a label both reviewers find questionable, although the model's own error is "
                 f"classified as " + ", ".join(f"{k} {v}" for k, v in collections.Counter(final[q]['final'] for q in flag).most_common()) + ".")
    L.append(f"\nCeilings: fixing every perception failure would lift accuracy from {ncorrect / N:.3f} to at most {(ncorrect + len(P)) / N:.3f} "
             f"(+{100 * len(P) / N:.1f} pp); with the {amb} defective questions set aside, accuracy on the rest is {ncorrect / (N - amb):.3f} "
             f"(an upper bound: only wrong answers were audited, so defective questions the model happened to get right stay in).")

    L += ["", "## C. Where the failures are (subjects with at least 4 failures)\n",
          "| subject | failures | perception | knowledge | reasoning | other |", "|---|---|---|---|---|---|"]
    bys = collections.defaultdict(list)
    for q in F: bys[final[q]["subject"]].append(final[q]["final"])
    for s, v in sorted(bys.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(v) < 4: continue
        c = collections.Counter(v); L.append(f"| {s} | {len(v)} | {c['perception']} | {c['knowledge']} | {c['reasoning']} | {len(v) - c['perception'] - c['knowledge'] - c['reasoning']} |")

    # D. the original notebook's self-judge
    old = {r["id"]: r for r in json.load(open(HERE / "src" / "diagnosed_wrong.json"))}
    oc = sorted({old[q]["category"] for q in F})
    L += ["", "## D. Against the original notebook's labels (the same 7B model judging its own errors)\n",
          "| self-judge category | n | " + " | ".join(ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    for c in oc:
        sub = [q for q in F if old[q]["category"] == c]; k = collections.Counter(final[q]["final"] for q in sub)
        L.append(f"| {c} | {len(sub)} | " + " | ".join(str(k[x]) for x in ORDER) + " |")
    mm = {q for q in F if str(old[q]["is_multimodal"]) == "True"}; pp = set(P)
    L.append(f"\nThe notebook flagged {len(mm)} failures as multimodal; {len(mm & pp)} of them are perception in this audit "
             f"(precision {len(mm & pp) / max(len(mm), 1):.2f}), and they cover {len(mm & pp)} of the {len(pp)} perception failures "
             f"(recall {len(mm & pp) / max(len(pp), 1):.2f}).")

    # E. Qwen3.5-9B on the same questions
    try:
        Q = json.load(open(NINEB / "outputs" / "card_failures_questions.json")); NL = json.load(open(NINEB / "audit_card" / "final_labels.json"))
        L += ["", "## E. The same questions for Qwen3.5-9B (thinking, model-card sampling, 8 samples)\n",
              "Caveat: the 9B ran the **standard** setting (question and options as text, figure as image), the 7B the vision setting.\n",
              f"On all {N} questions the 9B's maj@8 is {sum(float(Q[r['id']]['vote']) for r in R) / N:.3f} vs the 7B's greedy {ncorrect / N:.3f}.\n",
              "| 7B root cause | n | 9B maj@8 on them | 9B mean correct samples /8 | 9B also fails the vote |", "|---|---|---|---|---|"]
        for c in ORDER:
            sub = [q for q in F if final[q]["final"] == c]
            if not sub: continue
            L.append(f"| {c} | {len(sub)} | {sum(float(Q[q]['vote']) for q in sub) / len(sub):.3f} | "
                     f"{sum(float(Q[q]['k_correct']) for q in sub) / len(sub):.2f} | {sum(q in NL for q in sub)} |")
        both = [q for q in F if q in NL]
        L += ["", f"Questions both models fail ({len(both)}): the 7B's root cause (rows) against the 9B audit's (columns).\n",
              "| 7B \\ 9B | " + " | ".join(ORDER[:5]) + " |", "|---|" + "---|" * 5]
        for c in ORDER:
            row = [q for q in both if final[q]["final"] == c]
            if row: L.append(f"| {c} | " + " | ".join(str(sum(NL[q]['final'] == d for q in row)) for d in ORDER[:5]) + " |")
        agree = sum(final[q]["final"] == NL[q]["final"] for q in both)
        L.append(f"\nSame root cause for both models on {agree} of {len(both)} shared failures.")
    except FileNotFoundError as e:
        L.append(f"\n(section E skipped: {e})")

    # F. examples
    L += ["", "## F. Confirmed perception failures (all)\n", "| id | kind | what the model read vs what the screenshot shows |", "|---|---|---|"]
    for q in P:
        L.append(f"| {q} | {final[q]['perception_kind']} | {(final[q]['misread_fact'] or final[q]['review_reason'] or final[q]['decisive_error'] or '').replace('|', '/').replace(chr(10), ' ')} |")
    L += ["", "## How this was made\n",
          "- `src/`: the model's responses and the notebook's self-judge labels, recovered from commit c7e5858 "
          "(`mmmu_pro_out/raw_results.json`, `diagnosed_wrong.json`) and the notebook itself.",
          "- `build_cases.py`: the screenshot as the model saw it (Qwen2.5-VL resizing), the original figure(s) from MMMU-Pro "
          "standard (10 options) as reference, and the cases in batches of 16 (`audit/cases/`).",
          "- First pass: one Claude subagent per batch, following `audit/INSTRUCTIONS.md` (adapted from the Qwen3.5-9B audit, "
          "`../standard_audit/audit_card/`), writing `audit/results/`. `audit/assemble.py` checks ids, the schema and "
          "that quoted passages occur in the case's own trace -> `audit/labels.json`.",
          "- `build_verify.py`: all perception and ambiguous / label-questionable calls plus 25 random controls -> "
          "`audit/verify_cases/`; second pass per `audit/VERIFY_INSTRUCTIONS.md` -> `audit/verify_results/`.",
          "- `report.py`: this file and `audit/final_labels.json`."]
    txt = "\n".join(L) + "\n"; (HERE / "RESULT.md").write_text(txt); print(txt)

if __name__ == "__main__":
    main()
