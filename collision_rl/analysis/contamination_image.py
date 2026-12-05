#!/usr/bin/env python
"""Image-level overlap between the ViRL39K training pool (data/pool.jsonl) and the evaluated MMMU-Pro and MMStar
questions (added 2026-11-21). Runs where the images are (PIL, datasets, data/virl39k/images):
  python analysis/contamination_image.py [--dist 6] > logs/contamination_image.md
Uses data_mmmu.py's 64-bit difference hash and evaluate.py's own question lists, and prints every pair within Hamming
distance --dist with both question texts, so each match can be judged by eye (a shared diagram with a different
question is a weaker overlap than the same question). Companion to the text-level check, contamination_text.py."""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
from PIL import Image
from data_mmmu import dhash
import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--dist", type=int, default=6)
ap.add_argument("--data-root", default=str(HERE / "data" / "virl39k")); a = ap.parse_args()
pool = [json.loads(l) for l in open(HERE / "data" / "pool.jsonl")]
ph = [dhash(Image.open(Path(a.data_root) / x["image"])) for x in pool]
print(f"# Image-level overlap: ViRL39K pool vs evaluation sets\n\npool: {len(pool)} questions "
      f"({sum(x['split'] == 'train' for x in pool)} train, the rest held out); difference hash, Hamming distance <= {a.dist} of 64\n")
for name, key in (("MMMU-Pro", "mmmu"), ("MMStar", "mmstar")):
    ev = evaluate.items(key, a.data_root); hits = []
    for e in ev:
        h = dhash(e["im"]()); d, j = min(((h ^ p).bit_count(), j) for j, p in enumerate(ph))
        if d <= a.dist: hits.append((d, e, j, h.bit_count()))
    tr = [x for x in hits if pool[x[2]]["split"] == "train"]
    print(f"## {name}: {len(hits)} of {len(ev)} evaluation images match a pool image ({len(tr)} of them a training question)\n")
    for d, e, j, bits in sorted(hits, key=lambda x: x[0]):
        p = pool[j]
        print(f"- {e['id']} (distance {d}, {bits} bits set) <-> {p['qid']} [{p['split']}]\n"
              f"  - eval: {e['text'].split(chr(10))[0][:150]!r}\n  - pool: {p['question'].split(chr(10))[0][:150]!r}")
    print()
