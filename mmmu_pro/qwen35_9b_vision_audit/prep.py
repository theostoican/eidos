#!/usr/bin/env python
"""Per-question summary of Qwen3.5-9B on MMMU-Pro VISION, paired with the same model's STANDARD-setting run.

  python prep.py [--vision GLOB] [--k 8]   -> outputs/questions.json (+ a printed summary)

Vision: the rows generate.sh writes (gen/outputs/vision_card.jsonl, or the committed shards cots/vision_card*.jsonl.gz).
Standard: ../qwen35_9b_cot_diversity/cots/card_t10.shard*.jsonl.gz (on main), the model-card arm whose vote failures standard_audit/audit_card
audited (its labels are attached as standard_root_cause). Both settings are scored exactly like the 9B analysis
(card_failures.py): common/analyze.parse_answer on finished samples (cut-off or rejected samples are spoiled ballots),
the vote by analyze.majk_cell (plurality; a tie goes to the answer reached first), and the groups
A solid right (vote right, >= 7/8 of samples) | B right, contested | C outvoted (correct sampled, vote lost) |
D never right, one consistent wrong answer (>= 5/8 of samples) | E never right, scattered.
Per question: vision8 (samples 0-7, the like-for-like comparison with the 8-sample standard run), vision16 (all 16,
once generated; the primary vote) and standard8."""
import argparse, collections, glob, gzip, json, random, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; NINEB = HERE.parent / "qwen35_9b_cot_diversity"; STD = HERE / "standard_audit"
sys.path.insert(0, str(HERE.parent / "common"))
from analyze import parse_answer, majk_cell

def rows(pattern):
    for f in sorted(glob.glob(str(pattern))):
        for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            try: yield json.loads(line)
            except json.JSONDecodeError: continue          # a torn last line of a killed run

def load(pattern):
    """-> {id: {"meta": {...}, "ballots": {sample_idx: answer|None}, "tokens": {...}, "text_ok": {...}}}"""
    Q = {}; cfgs = set()
    for r in rows(pattern):
        q = Q.setdefault(r["id"], {"meta": {"subject": r.get("subject"), "gold": r["gold"], "n_options": r["n_options"]},
                                   "ballots": {}, "tokens": {}})
        q["ballots"][r["sample_idx"]] = parse_answer(r["text"], r["n_options"]) if r["finish_reason"] == "stop" else None
        q["tokens"][r["sample_idx"]] = r["out_tokens"]; cfgs.add(json.dumps(r.get("sampling_cfg"), sort_keys=True))
    if len(cfgs) > 1: raise SystemExit(f"[abort] {pattern}: rows from {len(cfgs)} different sampling configs")
    return Q

def summarize(b, g, rng):
    """the card_failures.py summary of one question's ballots; thresholds scale with K (at K=8: >=7 right, >=5 one wrong answer)"""
    K = len(b); valid = [x for x in b if x is not None]; kc = sum(x == g for x in b)
    wrong = collections.Counter(x for x in valid if x != g); top_w, top_n = wrong.most_common(1)[0] if wrong else (None, 0)
    vote = majk_cell(b, g, K, 400, rng)
    cat = ("A" if vote >= 0.5 and kc >= 7 * K / 8 else "B" if vote >= 0.5 else "C" if kc >= 1 else "D" if top_n >= 5 * K / 8 else "E")
    n_w = sum(wrong.values())
    return {"k_correct": kc, "vote": vote, "cat": cat, "distinct": len(set(valid)), "spoiled": K - len(valid),
            "top_wrong": top_w, "top_wrong_n": top_n, "pass1": kc / K, "pass_k": float(kc > 0),
            "wrong_agree": (sum(v * (v - 1) for v in wrong.values()) / (n_w * (n_w - 1))) if n_w > 1 else None,
            "ballots": " ".join(x or "-" for x in b)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", default=str(HERE / "gen" / "outputs" / "vision_card.jsonl") + "," + str(HERE / "cots" / "vision_card*.jsonl.gz"),
                    help="comma-separated globs of the vision rows")
    ap.add_argument("--standard", default=str(NINEB / "cots" / "card_t10.shard*.jsonl.gz"))
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--out", default=str(HERE / "outputs" / "questions.json"))
    a = ap.parse_args()
    V = {}
    for pat in a.vision.split(","):
        for q, v in load(pat).items():
            if q in V:
                for s in v["ballots"]:
                    if s in V[q]["ballots"]: raise SystemExit(f"[abort] {q} sample {s} appears in more than one vision file")
                V[q]["ballots"].update(v["ballots"]); V[q]["tokens"].update(v["tokens"])
            else: V[q] = v
    S = load(a.standard)
    labels = json.load(open(STD / "audit_card" / "final_labels.json"))
    rng = random.Random(0); out = {}; short = []
    for q in sorted(V):
        v = V[q]; idx = sorted(v["ballots"])
        if idx[:a.k] != list(range(a.k)): short.append(q); continue
        b = [v["ballots"][i] for i in range(a.k)]
        rec = {**v["meta"], "vision8": summarize(b, v["meta"]["gold"], rng),
               "vision_mean_tokens": float(np.mean([v["tokens"][i] for i in idx]))}
        if idx[:2 * a.k] == list(range(2 * a.k)):
            rec["vision16"] = summarize([v["ballots"][i] for i in range(2 * a.k)], v["meta"]["gold"], rng)
        if q in S and len(S[q]["ballots"]) >= a.k:
            rec["standard8"] = summarize([S[q]["ballots"][i] for i in range(a.k)], S[q]["meta"]["gold"], rng)
            if rec["standard8"]["cat"] in "CDE": rec["standard_root_cause"] = labels.get(q, {}).get("final")
        out[q] = rec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    both = [q for q in out if "standard8" in out[q]]
    print(f"{len(out)} vision questions with >= {a.k} samples ({len(short)} skipped: fewer samples so far); {len(both)} also in the standard run")
    for s in ("vision8", "standard8"):
        sub = [out[q][s] for q in both]
        print(f"  {s:9s} on the {len(both)} shared: pass@1 {np.mean([x['pass1'] for x in sub]):.4f}  maj@{a.k} {np.mean([x['vote'] for x in sub]):.4f}  "
              f"pass@{a.k} {np.mean([x['pass_k'] for x in sub]):.4f}  vote losses {sum(x['cat'] in 'CDE' for x in sub)}  "
              f"spoiled {np.mean([x['spoiled'] for x in sub]) / a.k:.3%}")
    sub = [r for r in out.values() if "vision16" in r]
    print(f"  vision16  on {len(sub)} questions with 16 samples: " + (f"maj@16 {np.mean([r['vision16']['vote'] for r in sub]):.4f}  "
          f"pass@16 {np.mean([r['vision16']['pass_k'] for r in sub]):.4f}  vote losses {sum(r['vision16']['cat'] in 'CDE' for r in sub)}"
          f"  (their maj@8 {np.mean([r['vision8']['vote'] for r in sub]):.4f})" if sub else "none yet"))
    old = json.load(open(STD / "outputs" / "card_failures_questions.json"))   # check: the standard side matches the 9B analysis
    agree = sum(float(old[q]["vote"]) == out[q]["standard8"]["vote"] for q in both if q in old)
    print(f"  check: standard-run votes agree with standard_audit/outputs/card_failures_questions.json on {agree}/{sum(q in old for q in both)}")

if __name__ == "__main__":
    main()
