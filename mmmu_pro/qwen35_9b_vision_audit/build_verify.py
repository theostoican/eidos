#!/usr/bin/env python
"""Cases for the adversarial second review (after audit/assemble.py): every perception call, every ambiguous or
label-questionable call, and a random control sample of the knowledge / reasoning / calculation calls (checked for a
missed misread); outvoted questions also carry a correct sample's reasoning (audit/correct_samples.json).

  python build_verify.py [--controls 40] [--batch 14]   -> audit/verify_cases/vbatch_XX.json
  python build_verify.py --missing                      -> audit/verify_cases/vbatch_rXX.json: the cases whose review
                                                           came back missing (reviewers occasionally skip one)
"""
import argparse, glob, json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parent; D = HERE / "audit"
FIRST = ("root_cause", "perception_kind", "confidence", "decisive_error", "misread_fact", "secondary_cause", "gold_questionable")

def write(out, prefix, batch):
    d = D / "verify_cases"; d.mkdir(exist_ok=True); (D / "verify_results").mkdir(exist_ok=True)
    nb = max(1, math.ceil(len(out) / batch)); size = math.ceil(len(out) / nb) if out else 0
    for b in range(nb): json.dump(out[b * size:(b + 1) * size], open(d / f"{prefix}{b:02d}.json", "w"), indent=1, ensure_ascii=False)
    return nb

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--controls", type=int, default=40); ap.add_argument("--batch", type=int, default=14)
    ap.add_argument("--missing", action="store_true"); a = ap.parse_args()
    if a.missing:
        cases = {c["id"]: c for f in sorted(glob.glob(str(D / "verify_cases" / "vbatch_*.json"))) for c in json.load(open(f))}
        done = {r["id"] for f in glob.glob(str(D / "verify_results" / "vbatch_*.json")) for r in json.load(open(f))}
        miss = [c for q, c in cases.items() if q not in done]
        n = len(glob.glob(str(D / "verify_cases" / "vbatch_r*.json")))
        nb = write(miss, f"vbatch_r{n:02d}_", a.batch) if miss else 0
        print(f"{len(miss)} reviewed cases have no result; {nb} new batch(es)" + (": " + ", ".join(c["id"] for c in miss) if miss else ""))
        return
    labels = json.load(open(D / "labels.json"))
    cases = {c["id"]: c for f in sorted(glob.glob(str(D / "cases" / "batch_*.json"))) for c in json.load(open(f))}
    correct = json.load(open(D / "correct_samples.json")) if (D / "correct_samples.json").exists() else {}
    review = {}
    for q, v in labels.items():
        if v["root_cause"] == "perception": review[q] = "perception"
        elif v["root_cause"] == "ambiguous" or v.get("gold_questionable"): review[q] = "ambiguous"
    pool = sorted(q for q, v in labels.items() if q not in review and v["root_cause"] in ("knowledge", "reasoning", "calculation"))
    for q in random.Random(0).sample(pool, min(a.controls, len(pool))): review[q] = "control"
    out = []
    for q, rt in review.items():
        c = {**cases[q], "first_pass": {k: labels[q].get(k) for k in FIRST}, "review_type": rt}
        if q in correct: c["correct_sample_reasoning"] = correct[q]["text"]
        out.append(c)
    random.Random(1).shuffle(out)
    for f in (D / "verify_cases").glob("vbatch_*.json") if (D / "verify_cases").exists() else []: f.unlink()
    nb = write(out, "vbatch_", a.batch)
    n = {rt: sum(r["review_type"] == rt for r in out) for rt in ("perception", "ambiguous", "control")}
    print(f"{len(out)} cases to review in {nb} batches: {n}; {sum('correct_sample_reasoning' in c for c in out)} with a correct sample; "
          f"not reviewed: {len(labels) - len(out)} (control pool left: {len(pool) - n['control']})")

if __name__ == "__main__":
    main()
