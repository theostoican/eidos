

# ======================================================================================================================
# Majority-voting objective of Tang, Zheng, Synnaeve & Munos, "Optimizing Language Models for Inference Time Objectives
# using Reinforcement Learning", ICML 2025 (arXiv 2503.19595). No official code is released; implemented from the paper.
# Appended to verl v0.10.0's core_algos.py by collision_rl/verlrun/patch_verl.py.
# Objective: E[ r(maj(a_1..a_k)) ] over the k answers sampled for a question (k = the group size, 8 here).
# Estimator: the paper's unbiased leave-one-out policy gradient (Eq. 2): sample i's advantage is
#     A_i = r(maj(a)) - r(maj(a_{-i})),
# the change in the vote's reward when answer i is left out (nonzero only if answer i decides the vote). The paper
# breaks ties at random; we use the exact expectation over that random tie-break (the share of tied top answers that
# are correct), which has the same expectation and less noise. Rewards r = +1 correct, -1 wrong (paper, Sec. 5), so
# r(maj) = 2 * P(vote correct) - 1 and A_i = 2 * (P(vote correct) - P(vote correct without i)).
# Unparsed or cut-off answers (answer_pred "") are one "no answer" class that can win the vote and is never correct,
# as in our maj@16 scoring (the paper does not say). No group-mean baseline and no std division (the paper's
# estimator has neither), so norm_adv_by_std_in_grpo is ignored.
# ======================================================================================================================
MAJVOTE_R_CORRECT, MAJVOTE_R_WRONG = 1.0, -1.0


def _majvote_p_correct(answers, correct):
    """P(the majority vote is correct) with uniform random tie-break; answers: list of str, correct: set of str."""
    if not answers:
        return 0.0
    c = Counter(answers); top = max(c.values()); tied = [a for a, n in c.items() if n == top]
    return sum(a in correct for a in tied) / len(tied)


@register_adv_est("majvote")
def compute_majvote_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    config: Optional[AlgoConfig] = None,
    non_tensor_batch: Optional[dict] = None,
    batch=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    nb = non_tensor_batch or {}
    missing = [k for k in ("accuracy", "answer_pred") if k not in nb or any(v is None for v in nb[k])]
    if missing:
        raise ValueError(f"majvote needs the reward fields {missing}; got {sorted(nb)}")
    acc = [float(x) for x in list(nb["accuracy"])]; ans = [str(x).strip() for x in list(nb["answer_pred"])]
    bsz = token_level_rewards.shape[0]; adv = torch.zeros(bsz, dtype=token_level_rewards.dtype)
    groups = defaultdict(list)
    for i in range(bsz):
        groups[index[i]].append(i)
    span = MAJVOTE_R_CORRECT - MAJVOTE_R_WRONG
    nonzero = vote_ok = 0
    for ix in groups.values():
        correct = {ans[i] for i in ix if acc[i] == 1.0}
        full = _majvote_p_correct([ans[i] for i in ix], correct); vote_ok += full
        for j, i in enumerate(ix):
            loo = _majvote_p_correct([ans[t] for t in ix[:j] + ix[j + 1:]], correct)
            adv[i] = span * (full - loo); nonzero += abs(full - loo) > 1e-12
    with open(os.environ.get("EDAS_METRICS", "majvote_metrics.jsonl"), "a") as f:
        f.write(_edas_json.dumps({"groups": len(groups), "answers": bsz, "nonzero_adv_frac": nonzero / max(bsz, 1),
                                  "vote_correct_frac": vote_ok / max(len(groups), 1),
                                  "mean_abs_adv": float(adv.abs().mean())}) + "\n")
    scores = adv.unsqueeze(-1).to(response_mask.device) * response_mask
    return scores, scores
