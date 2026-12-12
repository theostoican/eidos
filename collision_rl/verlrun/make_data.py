#!/usr/bin/env python
"""MMMU training pool (data/mmmu_train, built by data_mmmu.py) -> verl parquet files.
  python verlrun/make_data.py [--pool data/mmmu_train] [--out data/verl]
Prompt exactly as train.py sends it to vLLM: the question, "\\n", PROMPT_STANDARD, then the image (verl puts the image
where "<image>" stands). The image is capped at MAX_PIXELS as in train.py (common.cap) and stored as PNG bytes.
train.parquet holds every training question; val.parquet holds 8 of them only because verl requires a validation file
(validation is switched off in tierverl.sh; the test set is MMMU-Pro, scored by evaluate.py)."""
import argparse, io, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from PIL import Image  # noqa: E402
from common import PROMPT_STANDARD, cap  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--pool", default=str(HERE.parent / "data/mmmu_train"))
ap.add_argument("--out", default=str(HERE.parent / "data/verl")); a = ap.parse_args()
import datasets  # noqa: E402

P = Path(a.pool); rows = []
for i, x in enumerate(map(json.loads, open(P / "pool.jsonl"))):
    if x.get("split", "train") != "train": continue
    buf = io.BytesIO(); cap(Image.open(P / x["image"])).save(buf, format="PNG")
    rows.append({"data_source": "mmmu_train",
                 "prompt": [{"role": "user", "content": x["question"] + "\n" + PROMPT_STANDARD + "<image>"}],
                 "images": [{"bytes": buf.getvalue(), "path": None}],
                 "ability": "multiple_choice",
                 "reward_model": {"style": "rule", "ground_truth": x["gold"]},
                 "extra_info": {"index": i, "qid": x["qid"], "n_options": int(x["n_options"])}})
os.makedirs(a.out, exist_ok=True)
for name, part in (("train", rows), ("val", rows[:8])):
    ds = datasets.Dataset.from_list(part).cast_column("images", datasets.Sequence(datasets.Image()))
    ds.to_parquet(os.path.join(a.out, f"{name}.parquet"))
print(f"wrote {len(rows)} training questions to {a.out}")
