#!/usr/bin/env python
"""Cases for the adversarial second review: every perception call, every ambiguous or label-questionable call, and a
random control sample of the knowledge / reasoning / calculation calls (checked for a missed misread).

  python build_verify.py [--dir audit] [--controls 25] [--batch 14]   (after <dir>/assemble.py)  -> <dir>/verify_cases/vbatch_XX.json
"""
import argparse, glob, json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = ("root_cause", "perception_kind", "confidence", "decisive_error", "misread_fact", "secondary_cause", "gold_questionable")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--controls", type=int, default=25); ap.add_argument("--batch", type=int, default=14)
    ap.add_argument("--dir", default="audit", help="audit folder (audit, or audit_maj8 for the new vote losses)")
    a = ap.parse_args()
    D = HERE / a.dir; labels = json.load(open(D / "labels.json"))
    cases = {c["id"]: c for f in sorted(glob.glob(str(D / "cases" / "batch_*.json"))) for c in json.load(open(f))}
    review = {}
    for q, v in labels.items():
        if v["root_cause"] == "perception": review[q] = "perception"
        elif v["root_cause"] == "ambiguous" or v.get("gold_questionable"): review[q] = "ambiguous"
    pool = sorted(q for q, v in labels.items() if q not in review and v["root_cause"] in ("knowledge", "reasoning", "calculation"))
    for q in random.Random(0).sample(pool, min(a.controls, len(pool))): review[q] = "control"
    out = [{**cases[q], "first_pass": {k: labels[q].get(k) for k in FIRST}, "review_type": rt} for q, rt in review.items()]
    random.Random(1).shuffle(out)
    d = D / "verify_cases"; d.mkdir(exist_ok=True)
    for f in d.glob("vbatch_*.json"): f.unlink()
    nb = math.ceil(len(out) / a.batch); size = math.ceil(len(out) / nb)
    for b in range(nb): json.dump(out[b * size:(b + 1) * size], open(d / f"vbatch_{b:02d}.json", "w"), indent=1, ensure_ascii=False)
    n = {rt: sum(r["review_type"] == rt for r in out) for rt in ("perception", "ambiguous", "control")}
    print(f"{len(out)} cases to review in {nb} batches: {n}; not reviewed: {len(labels) - len(out)} (of which control pool left: {len(pool) - n['control']})")

if __name__ == "__main__":
    main()
