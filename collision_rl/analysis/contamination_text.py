#!/usr/bin/env python3
"""Text-level overlap between a training pool and the evaluation questions (stdlib only).
  python3 analysis/contamination_text.py <pool.jsonl> <mmmu_test_meta.json> <mmmu_val_meta.json> <mmstar_meta.json> <mmmu_pro_ids.json>
The meta files hold question text only (fetched from the Hugging Face datasets-server, no images). Question stems are
compared after lowercasing, dropping image tags, option lines and punctuation:
  exact      the normalised stem is identical (stems of at least 6 words);
  near       at least 60% of the evaluation stem's 8-word sequences occur in one training question (stems of 12+ words).
Generic stems ("Who created <image 1>?") match without being the same question, so every hit is printed for a manual
look; an image-level check (same picture) is the stronger test and needs the images."""
import json, re, sys, collections

def norm(s):
    s = re.sub(r"<image\s*\d*>|\[image\]", " ", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).split()

def stem_pool(q):     # pool questions carry their options as lines "A. ..." / "(A) ..."
    return " ".join(l for l in q.split("\n") if not re.match(r"\s*\(?[A-J][\.\):]\s", l))

def stem_mmstar(q):   # MMStar: "question\nOptions: A: ..., B: ..."
    return re.split(r"\n?Options:", q)[0]

def grams(t, n=8): return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}

pool_p, test_p, val_p, star_p, ids_p = sys.argv[1:6]
pool = [json.loads(l) for l in open(pool_p)]
pro_ids = set(json.load(open(ids_p)))
mm = {m["id"]: m for m in json.load(open(test_p)) + json.load(open(val_p))}
evals = [("MMMU-Pro", i, norm(mm[i]["question"]), mm[i]["question"]) for i in sorted(pro_ids) if i in mm]
evals += [("MMStar", m["index"], norm(stem_mmstar(m["question"])), m["question"]) for m in json.load(open(star_p))]

ptoks = [norm(stem_pool(x["question"])) for x in pool]
exact_ix = collections.defaultdict(list)
for j, t in enumerate(ptoks):
    if len(t) >= 6: exact_ix[" ".join(t)].append(j)
gram_ix = collections.defaultdict(set)
for j, t in enumerate(ptoks):
    for g in grams(t): gram_ix[g].add(j)

hits = []
for bench, eid, t, raw in evals:
    if len(t) >= 6 and " ".join(t) in exact_ix:
        hits.append((bench, eid, "exact", 1.0, exact_ix[" ".join(t)][0], raw)); continue
    if len(t) >= 12:
        g = grams(t); c = collections.Counter(j for x in g for j in gram_ix.get(x, ()))
        if c:
            j, k = c.most_common(1)[0]
            if k / len(g) >= 0.6: hits.append((bench, eid, "near", k / len(g), j, raw))

n = collections.Counter(b for b, *_ in evals)
print(f"pool: {pool_p} ({len(pool)} questions); evaluation questions: {dict(n)}")
for b in n:
    hb = [h for h in hits if h[0] == b]
    print(f"\n## {b}: {len(hb)} of {n[b]} match a training question "
          f"({sum(h[2] == 'exact' for h in hb)} exact, {sum(h[2] == 'near' for h in hb)} near)")
    for bench, eid, kind, s, j, raw in hb:
        print(f"- {eid} [{kind} {s:.2f}] eval: {raw[:160]!r}\n    train {pool[j].get('qid', j)}: {pool[j]['question'][:160]!r}")
