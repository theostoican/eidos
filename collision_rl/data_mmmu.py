#!/usr/bin/env python
"""MMMU test -> data/mmmu_train/{pool.jsonl, images/, dedup.json}: a college-level training pool from the same source as
MMMU-Pro (added 2026-11-21; MMMU released its test-set answers on 2026-02-12).
  python data_mmmu.py [--out data/mmmu_train] [--dist 6]
  python data_mmmu.py --keep pool.jsonl [--out ...]    (same pool again: images of the listed questions only)
Kept: multiple-choice questions with exactly one image, 2-10 text options and a letter answer among them, whose id is not
one of MMMU-Pro's 1,730 questions. Then dropped as possible duplicates of an evaluation question:
  text   same normalised question and options as an MMMU-Pro question (its original 4-option form);
  image  within Hamming distance --dist of the 64-bit difference hash of any MMMU-Pro or MMStar image.
Prompts are built as evaluate.py builds MMMU-Pro's: the question, one "A. option" line per option, <image n> -> [image].
The order is a fixed shuffle (Random(0)) and every question is split "train". dedup.json lists each drop and why."""
import argparse, ast, json, random, re
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent; LETTERS = "ABCDEFGHIJ"; IMG = re.compile(r"<image\s+(\d+)>")

def dhash(im, n=8):
    """64-bit difference hash: is each pixel of an (n+1) x n greyscale thumbnail brighter than its right neighbour."""
    g = im.convert("L").resize((n + 1, n), Image.BILINEAR); p = list(g.getdata()); h = 0
    for r in range(n):
        for c in range(n): h = (h << 1) | (p[r * (n + 1) + c] > p[r * (n + 1) + c + 1])
    return h

def norm(s): return " ".join(re.sub(r"[^a-z0-9]+", " ", IMG.sub(" ", str(s).lower())).split())
def options(r): o = r["options"]; return ast.literal_eval(o) if isinstance(o, str) else list(o)
def images(r): return [r[f"image_{k}"] for k in range(1, 8) if r.get(f"image_{k}") is not None]

def nearest(h, pool):
    """(distance, index) of the closest hash in pool."""
    return min(((h ^ e).bit_count(), i) for i, e in enumerate(pool))

if __name__ == "__main__":
    from datasets import load_dataset, get_dataset_config_names
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "data" / "mmmu_train"))
    ap.add_argument("--dist", type=int, default=6)
    ap.add_argument("--keep", help="rebuild an existing pool.jsonl exactly: fetch only its questions' images, no dedup pass")
    a = ap.parse_args()
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    if a.keep:                                                   # added 2026-11-22 for the 16k run on a fresh instance
        lines = open(a.keep).read().splitlines(); want = {json.loads(l)["qid"] for l in lines}; got = 0
        for subj in sorted(get_dataset_config_names("MMMU/MMMU")):
            for r in load_dataset("MMMU/MMMU", subj, split="test"):
                if r["id"] not in want: continue
                try: r["image_1"].save(out / "images" / f"{r['id']}.png")
                except OSError: r["image_1"].convert("RGB").save(out / "images" / f"{r['id']}.png")
                got += 1
            print(subj, "images", got, flush=True)
        assert got == len(want), f"found {got} of {len(want)} questions"
        open(out / "pool.jsonl", "w").write("\n".join(lines) + "\n"); print(f"rebuilt pool: {got} questions"); raise SystemExit

    pro_ids, pro_text, ev_hash, ev_name = set(), {}, [], []       # the evaluation side
    for r in load_dataset("MMMU/MMMU_Pro", "standard (4 options)", split="test"):
        pro_ids.add(r["id"]); pro_text[(norm(r["question"]), tuple(norm(o) for o in options(r)))] = r["id"]
        for im in images(r): ev_hash.append(dhash(im)); ev_name.append(f"MMMU-Pro {r['id']}")
    for r in load_dataset("Lin-Chen/MMStar", split="val"):
        ev_hash.append(dhash(r["image"])); ev_name.append(f"MMStar {r['index']}")
    print(f"evaluation side: {len(pro_ids)} MMMU-Pro ids, {len(ev_hash)} images", flush=True)

    kept, drops, seen = [], [], 0
    for subj in sorted(get_dataset_config_names("MMMU/MMMU")):
        for r in load_dataset("MMMU/MMMU", subj, split="test"):
            seen += 1
            if r["question_type"] != "multiple-choice" or len(images(r)) != 1 or r["id"] in pro_ids: continue
            opts = options(r)
            if not 2 <= len(opts) <= 10 or r["answer"] not in LETTERS[:len(opts)] or any(IMG.search(str(o)) for o in opts): continue
            key = (norm(r["question"]), tuple(norm(o) for o in opts))
            if key in pro_text: drops.append({"id": r["id"], "why": "text", "match": pro_text[key]}); continue
            h = dhash(r["image_1"]); d, i = nearest(h, ev_hash)
            if d <= a.dist: drops.append({"id": r["id"], "why": "image", "dist": d, "match": ev_name[i], "bits": h.bit_count()}); continue
            try: r["image_1"].save(out / "images" / f"{r['id']}.png")
            except OSError: r["image_1"].convert("RGB").save(out / "images" / f"{r['id']}.png")   # e.g. CMYK JPEGs
            text = IMG.sub("[image]", f"{r['question']}\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts)))
            kept.append({"qid": r["id"], "question": text, "gold": r["answer"], "n_options": len(opts),
                         "image": f"images/{r['id']}.png", "category": subj, "split": "train"})
        print(subj, "kept", len(kept), "dropped", len(drops), flush=True)
    random.Random(0).shuffle(kept)
    with open(out / "pool.jsonl", "w") as f:
        for x in kept: f.write(json.dumps(x) + "\n")
    json.dump(drops, open(out / "dedup.json", "w"), indent=0)
    from collections import Counter
    print(f"MMMU test rows {seen}; kept {len(kept)}; dropped {len(drops)} {dict(Counter(d['why'] for d in drops))}; "
          f"options {sorted(Counter(x['n_options'] for x in kept).items())}")
