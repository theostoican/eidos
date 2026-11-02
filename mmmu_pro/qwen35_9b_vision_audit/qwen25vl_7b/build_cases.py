#!/usr/bin/env python
"""Case files for the root-cause audit of Qwen2.5-VL-7B-Instruct's wrong answers on MMMU-Pro (vision).

Input: src/raw_results.json, the model's 200 greedy responses (git show c7e5858:mmmu_pro_out/raw_results.json).
For each of the wrong answers it writes the screenshot as the model saw it (flattened onto white and resized
with Qwen2.5-VL's smart_resize, min_pixels 256*28*28, max_pixels 1280*28*28, as in the original notebook),
the original figure(s) from MMMU-Pro standard (10 options) as reference, and batches of cases.

  python build_cases.py [--batch 16]   -> audit/images/, audit/cases/batch_XX.json
"""
import argparse, ast, json, math, os, random, re
from pathlib import Path
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
from datasets import load_dataset
from PIL import Image

HERE = Path(__file__).resolve().parent
IMG, CASES = HERE / "audit" / "images", HERE / "audit" / "cases"
FINAL = re.compile(r"Answer:\s*(?:\\\(|\(|\s)*([A-J])\b")     # also 'Answer: \( G \)', which the notebook's regex missed

def to_rgb(im):
    if im.mode == "RGB": return im
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[-1]); return bg
    return im.convert("RGB")

def smart_resize(h, w, factor=28, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28):
    """Qwen2.5-VL's input resizing (qwen_vl_utils.smart_resize)."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        b = math.sqrt(h * w / max_pixels); hb, wb = math.floor(h / b / factor) * factor, math.floor(w / b / factor) * factor
    elif hb * wb < min_pixels:
        b = math.sqrt(min_pixels / (h * w)); hb, wb = math.ceil(h * b / factor) * factor, math.ceil(w * b / factor) * factor
    return hb, wb

def save_images(q, v, s, out=IMG):
    """The screenshot as the model saw it, and the standard-set figure(s) as reference (at most 4 MP) -> (path, [paths])."""
    out.mkdir(parents=True, exist_ok=True)
    im = to_rgb(v["image"]); h, w = smart_resize(im.height, im.width)
    shot = out / f"{q}_screenshot.png"; im.resize((w, h), Image.BICUBIC).save(shot)
    refs = []
    for k in range(1, 8):
        x = s.get(f"image_{k}")
        if x is None: continue
        x = to_rgb(x)
        if x.width * x.height > 4_000_000:
            f = math.sqrt(4_000_000 / (x.width * x.height)); x = x.resize((int(x.width * f), int(x.height * f)), Image.LANCZOS)
        p = out / f"{q}_ref{k}.png"; x.save(p); refs.append(str(p))
    return str(shot), refs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=16); a = ap.parse_args()
    R = json.load(open(HERE / "src" / "raw_results.json"))
    wrong = [r for r in R if str(r["correct"]) != "True"]
    ids = {r["id"] for r in wrong}
    vis = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "vision", split="test") if x["id"] in ids}
    std = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test") if x["id"] in ids}
    assert len(vis) == len(std) == len(ids), (len(vis), len(std), len(ids))
    IMG.mkdir(parents=True, exist_ok=True); CASES.mkdir(parents=True, exist_ok=True)
    cases = []
    for r in wrong:
        q, v, s = r["id"], vis[r["id"]], std[r["id"]]
        assert v["answer"] == s["answer"] == r["gold"], q
        opts = ast.literal_eval(v["options"]); assert opts == ast.literal_eval(s["options"]), q
        shot, refs = save_images(q, v, s)
        m = FINAL.findall(r["raw"]); cut = not m
        cases.append({"id": q, "subject": r["subject"], "question": s["question"],
                      "options": {"ABCDEFGHIJ"[i]: o for i, o in enumerate(opts)},
                      "correct_answer": r["gold"], "model_answer": r["pred"] if r["pred"] not in (None, "None") else "none",
                      "response_cut_off": cut, "screenshot": shot, "reference_images": refs, "model_reasoning": r["raw"]})
    random.Random(0).shuffle(cases)                       # mix subjects across batches
    nb = math.ceil(len(cases) / a.batch); size = math.ceil(len(cases) / nb)
    for b in range(nb):
        json.dump(cases[b * size:(b + 1) * size], open(CASES / f"batch_{b:02d}.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(cases)} cases in {nb} batches of <= {size}; cut off: {sum(c['response_cut_off'] for c in cases)}; "
          f"reference images: {sum(len(c['reference_images']) for c in cases)}")

if __name__ == "__main__":
    main()
