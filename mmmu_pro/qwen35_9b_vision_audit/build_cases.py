#!/usr/bin/env python
"""Audit cases for every question the vote gets wrong in the Qwen3.5-9B MMMU-Pro VISION run (prep.py first): lost at
maj@16 (the primary vote, once 16 samples exist) or at maj@8 (samples 0-7, compared with the 8-sample standard run).

  python build_cases.py [--vision GLOB] [--batch 16]   -> audit/cases/batch_XX.json, audit/images/, audit/correct_samples.json

One case per vote loss (groups C, D, E): the screenshot the model saw (composited onto white, as the official pipeline
does; capped at 4 MP for legibility), the original figure(s) from the standard set as reference, the question and
options typed out, all the question's ballots (16, or 8 before the top-up), which vote sizes lost (`lost_at`), and the
reasoning of ONE losing sample: the first sample giving the most common wrong answer of the primary vote (16 samples if
present, else 8; the first sample if none has a parsed answer). Long traces are shortened as in the
standard-setting audit (../qwen35_9b_cot_diversity/audit_card): the first 14,000 and last 5,000 characters, with a marker.
For outvoted questions (group C of the primary vote) the first correct sample, shortened the same way, goes to audit/correct_samples.json; only the
second review sees it (build_verify.py)."""
import argparse, ast, collections, json, math, os, random, sys
from pathlib import Path
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
from PIL import Image

HERE = Path(__file__).resolve().parent; NINEB = HERE.parent / "qwen35_9b_cot_diversity"
sys.path.insert(0, str(HERE.parent / "common")); sys.path.insert(0, str(HERE))
from analyze import parse_answer
from prep import rows
HEAD, TAIL = 14000, 5000

def shorten(t):
    if len(t) <= HEAD + TAIL: return t, False
    return t[:HEAD] + f"\n\n[... {len(t) - HEAD - TAIL} characters of the middle of the reasoning omitted ...]\n\n" + t[-TAIL:], True

def white(im):
    if im.mode in ("RGBA", "LA", "P"):
        rgba = im.convert("RGBA"); bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255)); return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")

def cap(im, mp=4_000_000):
    if im.width * im.height <= mp: return im
    f = math.sqrt(mp / (im.width * im.height)); return im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", default=str(NINEB / "outputs" / "vision_card.jsonl") + "," + str(NINEB / "cots" / "vision_card*.jsonl.gz"))
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    P = json.load(open(HERE / "outputs" / "questions.json"))
    prim = lambda r: r.get("vision16") or r["vision8"]              # the primary vote of a question
    lost = {q: [k for k in ("vision8", "vision16") if k in r and r[k]["cat"] in "CDE"] for q, r in P.items()}
    loss = {q for q, v in lost.items() if v}
    T = collections.defaultdict(dict)                           # id -> sample_idx -> row (the losses only)
    for pat in a.vision.split(","):
        for r in rows(pat):
            if r["id"] in loss: T[r["id"]][r["sample_idx"]] = r
    from datasets import load_dataset
    vis = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "vision", split="test") if x["id"] in loss}
    std = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test") if x["id"] in loss}
    img = HERE / "audit" / "images"; img.mkdir(parents=True, exist_ok=True); (HERE / "audit" / "cases").mkdir(parents=True, exist_ok=True); (HERE / "audit" / "results").mkdir(exist_ok=True)
    cases, correct = [], {}
    for q in sorted(loss):
        p = P[q]; S = T[q]; v = prim(p); g = p["gold"]; K = 16 if "vision16" in p else 8
        ans = [parse_answer(S[i]["text"], S[i]["n_options"]) if S[i]["finish_reason"] == "stop" else None for i in range(K)]
        if lost[q] == ["vision8"]: v = p["vision8"]              # lost at maj@8 only: its losing answer comes from samples 0-7
        assert " ".join(x or "-" for x in ans[:len(v["ballots"].split())]) == v["ballots"], q   # same parse as prep.py
        i = next((j for j, x in enumerate(ans) if x is not None and x == v["top_wrong"]), 0)
        text, cut = shorten(S[i]["text"])
        shot = img / f"{q}_screenshot.png"; cap(white(vis[q]["image"])).save(shot); refs = []
        for k in range(1, 8):
            x = std[q].get(f"image_{k}") if q in std else None
            if x is None: continue
            pth = img / f"{q}_ref{k}.png"; cap(white(x)).save(pth); refs.append(str(pth))
        opts = ast.literal_eval(vis[q]["options"])
        cases.append({"id": q, "subject": p["subject"], "question": std[q]["question"] if q in std else "",
                      "options": {"ABCDEFGHIJ"[j]: o for j, o in enumerate(opts)}, "correct_answer": g,
                      "model_answer": ans[i] or "none", "n_samples": K, "all_ballots": " ".join(x or "-" for x in ans),
                      "lost_at": [k.replace("vision", "maj@") for k in lost[q]], "trace_sample_idx": i,
                      "trace_truncated": cut, "response_cut_off": S[i]["finish_reason"] != "stop",
                      "screenshot": str(shot), "reference_images": refs, "model_reasoning": text})
        if g in ans:                                              # outvoted at some vote size: a correct sample exists
            c = ans.index(g); correct[q] = {"sample_idx": c, "text": shorten(S[c]["text"])[0]}
    random.Random(0).shuffle(cases)
    d = HERE / "audit" / "cases"
    for f in d.glob("batch_*.json"): f.unlink()
    nb = max(1, math.ceil(len(cases) / a.batch)); size = math.ceil(len(cases) / nb) if cases else 0
    for b in range(nb): json.dump(cases[b * size:(b + 1) * size], open(d / f"batch_{b:02d}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(correct, open(HERE / "audit" / "correct_samples.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(cases)} vote losses ({sum('maj@16' in c['lost_at'] for c in cases)} at maj@16, {sum('maj@8' in c['lost_at'] for c in cases)} at maj@8) "
          f"in {nb} batches of <= {size}; shortened traces: {sum(c['trace_truncated'] for c in cases)}; "
          f"cut-off traces: {sum(c['response_cut_off'] for c in cases)}; outvoted with a correct sample saved: {len(correct)}; "
          f"no standard-set question text: {sum(not c['question'] for c in cases)}")

if __name__ == "__main__":
    main()
