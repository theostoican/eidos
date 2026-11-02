#!/usr/bin/env python
"""Where Qwen2.5-VL-7B loses the 8-sample majority vote on MMMU-Pro (vision), and why.

Every question is put in the same groups as the Qwen3.5-9B analysis (../qwen35_9b_cot_diversity/card_failures.py):
A solid right (vote right, 7-8/8 correct) | B right, contested | C outvoted (correct sampled, vote lost) |
D never right, one consistent wrong answer (>=5/8) | E never right, scattered.
The vote splits ties: a question scores 1/k when the gold answer is one of k tied leaders, and the vote counts as
right at >= 0.5, as in the 9B analysis. Cut-off samples are spoiled ballots: wrong for pass@1, not counted in the vote.
Root causes of the losses: from the greedy audit (audit/final_labels.json) where the greedy answer was also wrong,
from a new audit of one losing sample (audit_maj8/) where greedy was right.

  python maj8.py cases  [--tag t07]   -> audit_maj8/cases/batch_00.json (losses whose greedy answer was right)
  python maj8.py report [--tag t07]   -> RESULT_MAJ8.md
"""
import argparse, collections, glob, json, math, random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ["perception", "knowledge", "reasoning", "calculation", "ambiguous", "cut_off"]
LOSS = ("C", "D", "E")
NAMES = {"A": "A solid right (7-8/8)", "B": "B right, contested", "C": "C outvoted (correct sampled, vote lost)",
         "D": "D never right, one consistent wrong answer (>=5/8)", "E": "E never right, scattered"}

def load(tag):
    by = collections.defaultdict(dict); gold = {}
    for l in open(HERE / "samples" / f"{tag}.jsonl"):
        r = json.loads(l); by[r["id"]][r["sample_idx"]] = r; gold[r["id"]] = r["gold"]
    return {q: [s[i] for i in sorted(s)] for q, s in by.items()}, gold

def vote(ballots, g):
    """ties split: 1/k if gold is one of k tied leaders, else 0; spoiled ballots (None) do not vote"""
    c = collections.Counter(x for x in ballots if x is not None)
    if not c: return 0.0
    m = max(c.values()); top = [x for x, n in c.items() if n == m]
    return (g in top) / len(top)

def classify(ballots, g):
    kc = sum(x == g for x in ballots); v = vote(ballots, g)
    wrong = collections.Counter(x for x in ballots if x is not None and x != g)
    top_w, top_n = wrong.most_common(1)[0] if wrong else (None, 0)
    cat = "A" if v >= 0.5 and kc >= 7 else "B" if v >= 0.5 else "C" if kc >= 1 else "D" if top_n >= 5 else "E"
    return {"cat": cat, "vote": v, "k_correct": kc, "top_wrong": top_w, "top_wrong_n": top_n,
            "distinct": len({x for x in ballots if x is not None}), "spoiled": sum(x is None for x in ballots)}

def greedy_hf():
    return {r["id"]: r for r in json.load(open(HERE / "src" / "raw_results.json"))}

def cases(a):
    """The vote losses the greedy audit does not cover (greedy answer right): one case each, built on the first sample
    that gives the vote's leading wrong answer (or the first sample, if every ballot was spoiled)."""
    import ast, os
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
    from datasets import load_dataset
    from build_cases import save_images
    S, gold = load(a.tag); G = greedy_hf()
    new = [q for q in S if str(G[q]["correct"]) == "True" and classify([s["answer"] for s in S[q]], gold[q])["cat"] in LOSS]
    want = set(new)
    vis = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "vision", split="test") if x["id"] in want}
    std = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test") if x["id"] in want}
    D = HERE / "audit_maj8"; (D / "cases").mkdir(parents=True, exist_ok=True); out = []
    for q in new:
        b = [s["answer"] for s in S[q]]; k = classify(b, gold[q])
        lead = collections.Counter(x for x in b if x is not None).most_common()
        lead_wrong = next((x for x, _ in lead if x != gold[q]), None)
        i = next((j for j, x in enumerate(b) if x == lead_wrong), 0) if lead_wrong else 0
        shot, refs = save_images(q, vis[q], std[q], D / "images")
        opts = ast.literal_eval(vis[q]["options"])
        out.append({"id": q, "subject": G[q]["subject"], "question": std[q]["question"],
                    "options": {"ABCDEFGHIJ"[j]: o for j, o in enumerate(opts)}, "correct_answer": gold[q],
                    "model_answer": b[i] or "none", "all_8_ballots": " ".join(x or "-" for x in b), "trace_sample_idx": i,
                    "response_cut_off": S[q][i]["finish_reason"] != "stop", "screenshot": shot, "reference_images": refs,
                    "model_reasoning": S[q][i]["text"]})
    random.Random(0).shuffle(out)
    nb = max(1, math.ceil(len(out) / 16)); size = math.ceil(len(out) / nb) if out else 0
    for f in (D / "cases").glob("batch_*.json"): f.unlink()
    for j in range(nb): json.dump(out[j * size:(j + 1) * size], open(D / "cases" / f"batch_{j:02d}.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(out)} new vote losses (greedy right) in {nb} batch(es); categories:",
          dict(collections.Counter(classify([s['answer'] for s in S[q]], gold[q])["cat"] for q in new)))

def final_labels(path_first, verify_glob):
    first = json.load(open(path_first)) if Path(path_first).exists() else {}
    ver = {r["id"]: r for f in sorted(glob.glob(str(verify_glob))) for r in json.load(open(f))}
    return {q: (ver[q]["final_root_cause"] if q in ver else v["root_cause"]) for q, v in first.items()}

def boot_diff(x, y, B=4000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(x, float) - np.asarray(y, float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return f"{100 * d.mean():+.1f} pp [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]"

def report(a):
    S, gold = load(a.tag); G = greedy_hf(); qs = [q for q in G if q in S]; N = len(qs); K = len(S[qs[0]])
    B = {q: [s["answer"] for s in S[q]] for q in qs}; C = {q: classify(B[q], gold[q]) for q in qs}
    g_ok = {q: str(G[q]["correct"]) == "True" for q in qs}
    old = json.load(open(HERE / "audit" / "final_labels.json"))
    new = final_labels(HERE / "audit_maj8" / "labels.json", HERE / "audit_maj8" / "verify_results" / "vbatch_*.json")
    cause = {q: (old[q]["final"] if not g_ok[q] else new.get(q)) for q in qs}
    p1 = {q: np.mean([x == gold[q] for x in B[q]]) for q in qs}
    cfg = json.loads(open(HERE / "samples" / f"{a.tag}.jsonl").readline())
    L = [f"# Qwen2.5-VL-7B on MMMU-Pro (vision): where the {K}-sample majority vote loses, and why\n",
         f"The same {N} questions as the greedy audit (RESULT.md), {K} samples each with vLLM (`sample.py --tag {a.tag}`: temperature 0.7, "
         f"top_p 0.8, top_k 20, repetition penalty 1.05, 1,024 new tokens). Ties in the vote are split; cut-off samples are spoiled ballots.\n"]
    gv = HERE / "samples" / "greedy.jsonl"
    if gv.exists():
        R = {json.loads(l)["id"]: json.loads(l) for l in open(gv)}
        same = np.mean([R[q]["answer"] == (G[q]["pred"] if G[q]["pred"] not in (None, "None") else None) for q in qs if q in R])
        L.append(f"Setup check: greedy decoding with vLLM gives accuracy {np.mean([R[q]['answer'] == gold[q] for q in qs if q in R]):.3f} "
                 f"(the notebook's HF greedy run: {np.mean(list(g_ok.values())):.3f}) and the same answer letter on {100 * same:.0f}% of questions.\n")
    cut = np.mean([s["finish_reason"] != "stop" for q in qs for s in S[q]])
    L += ["## A. Accuracy\n", "| | value |", "|---|---|",
          f"| greedy (notebook, the audited run) | {np.mean(list(g_ok.values())):.3f} |",
          f"| pass@1 (mean over the {K} samples) | {np.mean(list(p1.values())):.3f} |",
          f"| maj@{K} | {np.mean([C[q]['vote'] for q in qs]):.3f} |",
          f"| pass@{K} (any sample correct) | {np.mean([C[q]['k_correct'] > 0 for q in qs]):.3f} |",
          f"| samples cut off at 1,024 tokens | {100 * cut:.1f}% |", "",
          f"maj@{K} − greedy: {boot_diff([C[q]['vote'] for q in qs], [g_ok[q] for q in qs])}; maj@{K} − pass@1: "
          f"{boot_diff([C[q]['vote'] for q in qs], [p1[q] for q in qs])} (95% question-bootstrap CIs).\n"]
    rep = HERE / "samples" / "single_resize" / f"{a.tag}.jsonl"
    if rep.exists():                                            # an earlier, independent run (image resized in one step)
        B2 = collections.defaultdict(list)
        for l in open(rep): r = json.loads(l); B2[r["id"]].append(r["answer"])
        C2 = {q: classify(B2[q], gold[q]) for q in qs}; k1 = collections.Counter(C[q]["cat"] for q in qs); k2 = collections.Counter(C2[q]["cat"] for q in qs)
        L.append(f"Run-to-run noise: an earlier independent run of the same sampler (image resized in one step instead of two) gives maj@{K} "
                 f"{np.mean([C2[q]['vote'] for q in qs]):.3f} and pass@{K} {np.mean([C2[q]['k_correct'] > 0 for q in qs]):.3f}; its group counts "
                 + ", ".join(f"{c} {k2[c]} (here {k1[c]})" for c in "ABCDE") + ". Differences of this size between groups are noise.\n")
    L += [
          f"## B. Greedy vs the vote, question by question\n", "| | vote right | vote lost |", "|---|---|---|"]
    for ok, name in ((True, "greedy right"), (False, "greedy wrong")):
        sub = [q for q in qs if g_ok[q] == ok]
        L.append(f"| {name} ({len(sub)}) | {sum(C[q]['cat'] not in LOSS for q in sub)} | {sum(C[q]['cat'] in LOSS for q in sub)} |")
    L += ["", "## C. All questions by vote group (as in the 9B analysis)\n", "| group | questions | share |", "|---|---|---|"]
    for c in "ABCDE":
        n = sum(C[q]["cat"] == c for q in qs); L.append(f"| {NAMES[c]} | {n} | {100 * n / N:.1f}% |")
    losses = [q for q in qs if C[q]["cat"] in LOSS]; nl = len(losses)
    L += ["", f"## D. The {nl} vote losses by root cause\n",
          "Root cause from the greedy audit where the greedy answer was also wrong (its trace may differ from the samples'), "
          "from the new audit of a losing sample where greedy was right.\n",
          "| root cause | losses | share of losses | share of all questions | outvoted (correct sampled) | one consistent wrong answer (>=5/8) | scattered | pass@8 | distinct answers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in ORDER + [None]:
        sub = [q for q in losses if cause[q] == c]
        if not sub: continue
        k = collections.Counter(C[q]["cat"] for q in sub); f = lambda x: f"{k[x]} ({100 * k[x] / len(sub):.0f}%)"
        L.append(f"| {c or 'not audited yet'} | {len(sub)} | {100 * len(sub) / nl:.0f}% | {100 * len(sub) / N:.1f}% | {f('C')} | {f('D')} | {f('E')} | "
                 f"{np.mean([C[q]['k_correct'] > 0 for q in sub]):.3f} | {np.mean([C[q]['distinct'] for q in sub]):.2f} |")
    k = collections.Counter(C[q]["cat"] for q in losses)
    L.append(f"| all | {nl} | 100% | {100 * nl / N:.1f}% | {k['C']} ({100 * k['C'] / nl:.0f}%) | {k['D']} ({100 * k['D'] / nl:.0f}%) | "
             f"{k['E']} ({100 * k['E'] / nl:.0f}%) | {np.mean([C[q]['k_correct'] > 0 for q in losses]):.3f} | {np.mean([C[q]['distinct'] for q in losses]):.2f} |")
    both = [q for q in losses if not g_ok[q]]
    same_w = sum(C[q]["top_wrong"] == G[q]["pred"] for q in both)
    L.append(f"\nOf the {len(both)} losses whose greedy answer was also wrong, the vote's leading wrong answer is the greedy answer in {same_w}.")
    L += ["", f"## E. What voting does to each kind of greedy failure ({sum(not v for v in g_ok.values())} audited)\n",
          f"| greedy root cause | n | recovered by the vote | maj@{K} | pass@1 | pass@{K} | mean correct samples /{K} |", "|---|---|---|---|---|---|---|"]
    for c in ORDER:
        sub = [q for q in qs if not g_ok[q] and cause[q] == c]
        if not sub: continue
        L.append(f"| {c} | {len(sub)} | {sum(C[q]['cat'] not in LOSS for q in sub)} | {np.mean([C[q]['vote'] for q in sub]):.3f} | "
                 f"{np.mean([p1[q] for q in sub]):.3f} | {np.mean([C[q]['k_correct'] > 0 for q in sub]):.3f} | {np.mean([C[q]['k_correct'] for q in sub]):.2f} |")
    newl = [q for q in losses if g_ok[q]]
    if newl:
        L += ["", f"## F. Questions greedy got right but the vote lost ({len(newl)})\n", "| id | group | ballots | root cause |", "|---|---|---|---|"]
        for q in newl:
            L.append(f"| {q} | {C[q]['cat']} | {' '.join(x or '-' for x in B[q])} (gold {gold[q]}) | {cause[q] or 'not audited yet'} |")
    nine = HERE.parent / "qwen35_9b_cot_diversity" / "outputs"
    Q9 = json.load(open(nine / "card_failures_questions.json")); l9 = [q for q, v in Q9.items() if v["cat"][0] in LOSS]
    k9 = collections.Counter(Q9[q]["cat"][0] for q in l9); s9 = [q for q in qs if q in Q9]
    L += ["", "## G. Against Qwen3.5-9B (standard setting, model-card sampling, 8 samples; section B of "
          "`qwen35_9b_cot_diversity/outputs/RESULT_CARD_FAILURES_AUDIT.md`)\n",
          "| | 7B, these 200 questions | 9B, these 200 questions | 9B, all questions |", "|---|---|---|---|",
          f"| maj@8 | {np.mean([C[q]['vote'] for q in qs]):.3f} | {np.mean([float(Q9[q]['vote']) for q in s9]):.3f} | "
          f"{np.mean([float(v['vote']) for v in Q9.values()]):.3f} |",
          f"| vote losses | {nl} | {sum(Q9[q]['cat'][0] in LOSS for q in s9)} | {len(l9)} |"]
    for c, nm in (("C", "outvoted"), ("D", "one consistent wrong answer"), ("E", "scattered")):
        k7 = sum(C[q]["cat"] == c for q in losses); ks = sum(Q9[q]["cat"][0] == c for q in s9); ls = sum(Q9[q]["cat"][0] in LOSS for q in s9)
        L.append(f"| share of losses: {nm} | {100 * k7 / nl:.0f}% | {100 * ks / max(ls, 1):.0f}% | {100 * k9[c] / len(l9):.0f}% |")
    L += ["",
          "", "## How this was made\n", "- `sample.py`: the samples (`samples/<tag>.jsonl`) and the vLLM greedy check (`samples/greedy.jsonl`).",
          "- `maj8.py cases`: one case per new loss in `audit_maj8/cases/`; first pass per `audit_maj8/INSTRUCTIONS.md`, `audit_maj8/assemble.py`, "
          "`build_verify.py --dir audit_maj8 --controls 99` (every case second-reviewed), then `maj8.py report`."]
    txt = "\n".join(L) + "\n"; (HERE / "RESULT_MAJ8.md").write_text(txt); print(txt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cases", "report"]); ap.add_argument("--tag", default="t07")
    a = ap.parse_args(); cases(a) if a.cmd == "cases" else report(a)
