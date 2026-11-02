#!/usr/bin/env python
"""Sample Qwen2.5-VL-7B-Instruct on the same 200 MMMU-Pro (vision) questions as the greedy run, with vLLM.

Same input as the original notebook (c7e5858): the screenshot flattened onto white, resized by qwen_vl_utils and then by
the processor (min_pixels 256*28*28, max_pixels 1280*28*28), image first, then the notebook's VISION_PROMPT, through the
model's own chat template; 1,024 new tokens.
  python sample.py --tag greedy --n 1 --temperature 0       # check: reproduces the notebook's greedy answers?
  python sample.py --tag t07 --n 8 --temperature 0.7        # top_p 0.8, top_k 20, repetition penalty 1.05
Writes samples/<tag>.jsonl: one row per sample (id, sample_idx, gold, n_options, answer, finish_reason, n_tokens, text).
The answer is None when the response was cut off (finish_reason != stop) or has no valid letter."""
import argparse, ast, json, os, sys, zlib
from pathlib import Path
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "common"))
from analyze import parse_answer                       # 'Answer: X', else the last bare valid letter (same as the 9B analysis)
from build_cases import to_rgb
from qwen_vl_utils import fetch_image

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
VISION_PROMPT = ("The image contains a multiple-choice question together with its answer options. "
                 "Read the question and every option carefully, then reason step by step to solve it. "
                 "The last line of your response must be exactly of the form 'Answer: $LETTER' "
                 "where $LETTER is the single letter (A, B, C, ...) of the correct option.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20); ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    ids = [r["id"] for r in json.load(open(HERE / "src" / "raw_results.json"))]
    want = set(ids); rows = {x["id"]: x for x in load_dataset("MMMU/MMMU_Pro", "vision", split="test") if x["id"] in want}
    proc = AutoProcessor.from_pretrained(MODEL)
    prompt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VISION_PROMPT}]}],
                                      tokenize=False, add_generation_prompt=True)
    reqs, meta = [], []
    for q in ids:
        # as in the notebook: qwen_vl_utils (process_vision_info -> fetch_image) first rounds the image to multiples of 28
        # with its own wide pixel limits, then the processor (min/max_pixels below) resizes it again
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": fetch_image({"image": to_rgb(rows[q]["image"])})}})
        meta.append((q, rows[q]["answer"], len(ast.literal_eval(rows[q]["options"]))))
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28}, seed=0)
    greedy = a.temperature == 0
    # HF generate(do_sample=False) in the notebook still applied the model's generation_config repetition_penalty (1.05)
    params = [SamplingParams(n=a.n, max_tokens=a.max_tokens, repetition_penalty=a.repetition_penalty,
                             temperature=a.temperature, top_p=1.0 if greedy else a.top_p, top_k=-1 if greedy else a.top_k,
                             seed=zlib.crc32(q.encode())) for q, _, _ in meta]
    outs = llm.generate(reqs, params)
    d = HERE / "samples"; d.mkdir(exist_ok=True)
    with open(d / f"{a.tag}.jsonl", "w") as f:
        for (q, gold, n), o in zip(meta, outs):
            for i, c in enumerate(o.outputs):
                ans = parse_answer(c.text, n) if c.finish_reason == "stop" else None
                f.write(json.dumps({"id": q, "sample_idx": i, "gold": gold, "n_options": n, "answer": ans, "finish_reason": c.finish_reason,
                                    "n_tokens": len(c.token_ids), "text": c.text}) + "\n")
    rs = [json.loads(l) for l in open(d / f"{a.tag}.jsonl")]
    print(f"{a.tag}: {len(rs)} samples, accuracy {sum(r['answer'] == r['gold'] for r in rs) / len(rs):.3f}, "
          f"cut off {sum(r['finish_reason'] != 'stop' for r in rs) / len(rs):.3f}")

if __name__ == "__main__":
    main()
