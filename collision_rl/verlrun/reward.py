"""verl reward function for the MMMU training pool (custom_reward_function.path=verlrun/reward.py).
Correctness reward exactly as our own loop computes it: parse with common.parse_answer (the MMMU-Pro 'Answer: $LETTER'
rule); an answer cut off at the token limit counts as unparsed (our loop: finish_reason "length" -> None); reward 1 if
the parsed letter is the gold letter, else 0. Extra fields for EDAS follow the official EDAS reward function
(examples/branch_adv/reward_function/math_no_format.py): accuracy, answer_pred ("" if nothing was parsed, so unparsed
answers form one wrong-answer class) and format (always 1.0 there, so no answer is excluded from EDAS's counts).
valid_response_length comes from the naive reward manager (verlrun/patch_verl.py, edit 4)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import parse_answer  # noqa: E402


def compute_score(data_source=None, solution_str="", ground_truth=None, extra_info=None, max_response_length=16384, **kwargs):
    info = extra_info or {}
    if "valid_response_length" not in info:
        raise ValueError("reward needs extra_info['valid_response_length']: is verl patched (verlrun/patch_verl.py)?")
    truncated = int(info["valid_response_length"]) >= int(max_response_length)
    pred = None if truncated else parse_answer(solution_str, int(info["n_options"]))
    acc = float(pred is not None and pred == ground_truth)
    return {"score": acc, "accuracy": acc, "answer_pred": pred or "", "format": 1.0, "truncated": float(truncated)}
