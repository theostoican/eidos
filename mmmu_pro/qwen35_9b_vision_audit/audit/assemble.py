#!/usr/bin/env python
"""Assemble the per-batch audit results into one label file and check their integrity.

Checks, per batch: the result ids equal the case ids in order; root_cause is in the schema; and
(contamination guard, because the auditors shared one scratch directory) the passages an auditor
QUOTES from the model's reasoning actually occur in THAT case's trace or question/options.

  python assemble.py            -> labels.json + a printed summary
"""
import collections, glob, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAUSES = {"perception", "reasoning", "knowledge", "calculation", "ambiguous", "cut_off"}
KINDS = {"text", "figure", ""}

def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def quotes(s):
    """passages in straight or curly double quotes, at least 4 words long"""
    out = re.findall(r'"([^"]{20,})"', s) + re.findall(r"“([^”]{20,})”", s)
    return [q for q in out if len(q.split()) >= 4]

def main():
    labels, problems, qstat = {}, [], collections.Counter()
    for cf in sorted(glob.glob(str(HERE / "cases" / "batch_*.json"))):
        b = Path(cf).stem; rf = HERE / "results" / f"{b}.json"
        cases = json.load(open(cf))
        if not rf.exists():
            problems.append(f"{b}: no results file"); continue
        try:
            res = json.load(open(rf))
        except Exception as e:
            problems.append(f"{b}: unparseable ({e})"); continue
        if [r.get("id") for r in res] != [c["id"] for c in cases]:
            problems.append(f"{b}: ids differ from the case file "
                            f"({len(res)} results vs {len(cases)} cases)")
        by = {c["id"]: c for c in cases}
        for r in res:
            c = by.get(r.get("id"))
            if c is None:
                problems.append(f"{b}: result for unknown id {r.get('id')}"); continue
            if r.get("root_cause") not in CAUSES:
                problems.append(f"{b}/{r['id']}: bad root_cause {r.get('root_cause')!r}"); continue
            if r.get("perception_kind", "") not in KINDS or (r["root_cause"] == "perception") != bool(r.get("perception_kind")):
                problems.append(f"{b}/{r['id']}: perception_kind {r.get('perception_kind')!r} with root_cause {r['root_cause']}")
            hay = norm(c["model_reasoning"] + " " + c["question"] + " " + " ".join(c["options"].values()))
            qs = quotes(r.get("decisive_error", "") + " " + r.get("misread_fact", ""))
            hit = 0
            for q in qs:
                # ellipses inside a quote split it into fragments; any fragment of >=4 words counts
                frags = [f for f in re.split(r"\.\.\.|…|\[\.\.\.\]", q) if len(f.split()) >= 4]
                if any(norm(f) in hay for f in frags):
                    hit += 1
            qstat["cases"] += 1; qstat["with_quotes"] += bool(qs); qstat["quotes"] += len(qs); qstat["quotes_found"] += hit
            r["_batch"] = b; r["_n_quotes"] = len(qs); r["_quotes_found"] = hit
            if qs and hit == 0:
                problems.append(f"{b}/{r['id']}: NONE of its {len(qs)} quoted passages occur in the case's trace")
            labels[r["id"]] = r
    json.dump(labels, open(HERE / "labels.json", "w"), indent=1)
    print(f"labels: {len(labels)} cases from {len(set(v['_batch'] for v in labels.values()))} batches")
    print("root causes:", dict(collections.Counter(v["root_cause"] for v in labels.values()).most_common()))
    print(f"gold_questionable: {sum(bool(v.get('gold_questionable')) for v in labels.values())}")
    print(f"quote check: {qstat['with_quotes']} of {qstat['cases']} cases quote the trace; "
          f"{qstat['quotes_found']} of {qstat['quotes']} quoted passages found verbatim in their own case")
    print(f"problems: {len(problems)}")
    for p in problems:
        print("  -", p)

if __name__ == "__main__":
    main()
