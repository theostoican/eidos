

# ======================================================================================================================
# EDAS (Liu et al., "Leveraging Error Diversity in Group Rollouts for Reinforcement Learning", NeurIPS 2026,
# arXiv 2605.17333). Appended to verl v0.10.0's core_algos.py by collision_rl/verlrun/patch_verl.py.
# _grade_answer and _apply_branch_advantage_adjustment are copied VERBATIM from the official implementation,
# https://github.com/EDAS-jd/EDAS, verl/trainer/ppo/core_algos.py (Apache-2.0, fetched 2026-12-05).
# compute_edas_outcome_advantage is ours: the group-relative advantage exactly as the official
# compute_grpo_outcome_advantage computes it (mean-centred; divided by the group std only if norm_adv_by_std_in_grpo),
# then the official adjustment, fed the reward function's per-answer accuracy / answer_pred / format exactly as the
# official ray_trainer passes them (acc_list, answer_list = str(...), format_list = float(...)).
# Hyperparameters: alpha 0.4, beta 0.2, kappa 2.0 = the official GRPO launcher (examples/branch_adv/
# run_grpo_branch_adv.sh); no warm-up (its defaults are warmup_start 0, warmup_steps 0).
# ======================================================================================================================
import json as _edas_json
import math
import os
from collections import Counter

try:
    from mathruler.grader import grade_answer as _grade_answer

    _HAS_MATHRULER = True
except ImportError:
    _HAS_MATHRULER = False

    def _grade_answer(a: str, b: str) -> bool:  # type: ignore[no-redef]
        return a.strip().lower() == b.strip().lower()


def _apply_branch_advantage_adjustment(
    scores: torch.Tensor,
    index: np.ndarray,
    acc_list: list,
    answer_list: list,
    format_list: Optional[list],
    alpha: float,
    beta: float,
    kappa: float,
    log_path: Optional[str],
    step: int,
    out_metrics: dict,
) -> None:
    """Apply branch advantage adjustment in-place on the GRPO-normalised score tensor.

    For each group (samples sharing the same prompt uid), only wrong-answer samples
    are touched:
      - Branch A (N_w <= 1): skip.
      - Branch B (K == 1, mode collapse): apply uniform extra penalty -beta * base.
      - Branch C (K > 1, healthy diversity): apply per-sample delta = alpha * base * C_i,
        where C_i = (I_i - H) / ln(N_w) is the normalised relative surprise.
    All deltas are kappa-clipped so sign(A_final) == sign(A_orig) when kappa > 1.

    Aggregate counts/sums are written to ``out_metrics`` so the caller can forward
    them to a logger.
    """
    bsz = scores.shape[0]
    id2indices: dict = defaultdict(list)
    for i in range(bsz):
        id2indices[index[i]].append(i)

    log_lines: list[str] = []
    n_groups_b = 0
    n_groups_c = 0
    n_groups_skip = 0
    sum_wrong = 0
    sum_k = 0
    sum_delta_abs = 0.0
    n_adjusted = 0

    for uid, indices in id2indices.items():
        wrong_indices = [
            i
            for i in indices
            if float(acc_list[i]) == 0.0 and (format_list is None or float(format_list[i]) >= 0.5)
        ]
        N_w = len(wrong_indices)

        if N_w <= 1:
            n_groups_skip += 1
            continue

        answers_norm = [str(answer_list[i]).strip().lower() for i in wrong_indices]

        # Step 0: canonical deduplication using math equivalence
        answer_to_canonical: dict = {}
        canonical_answers: list[str] = []
        for ans in answers_norm:
            matched = False
            for canonical in canonical_answers:
                try:
                    if _grade_answer(ans, canonical):
                        answer_to_canonical[ans] = canonical
                        matched = True
                        break
                except Exception:
                    pass
            if not matched:
                canonical_answers.append(ans)
                answer_to_canonical[ans] = ans

        canonical_counts = Counter(answer_to_canonical[ans] for ans in answers_norm)
        K = len(canonical_counts)

        # Step 1: macro base scale = mean(|A_orig|)
        orig_advs = [float(scores[i].item()) for i in wrong_indices]
        base = sum(abs(a) for a in orig_advs) / N_w

        sum_wrong += N_w
        sum_k += K

        if K == 1:
            n_groups_b += 1
            delta_desired_list = [-beta * base] * N_w
            H = 0.0
            p_list = [1.0] * N_w
            I_list = [0.0] * N_w
            C_list = [0.0] * N_w
            if log_path:
                log_lines.append(
                    f"\n[group {uid}]  N_w={N_w}  unique_answers={K}  branch=B (mode_collapse)"
                )
                log_lines.append(f"  answer_counts={dict(canonical_counts)}")
                log_lines.append(f"  H={H:.4f}  base(mean|A|)={base:.4f}")
        else:
            n_groups_c += 1
            p_list = []
            I_list = []
            for ans in answers_norm:
                k_i = canonical_counts[answer_to_canonical[ans]]
                p_i = k_i / N_w
                I_i = -math.log(p_i)
                p_list.append(p_i)
                I_list.append(I_i)

            H = sum(-p * math.log(p) for p in (k / N_w for k in canonical_counts.values()))
            log_N_w = math.log(N_w)
            C_list = [(I_i - H) / log_N_w for I_i in I_list]
            delta_desired_list = [alpha * base * C_i for C_i in C_list]

            if log_path:
                log_lines.append(
                    f"\n[group {uid}]  N_w={N_w}  unique_answers={K}  branch=C (healthy)"
                )
                log_lines.append(f"  answer_counts={dict(canonical_counts)}")
                log_lines.append(
                    f"  H={H:.4f}  ln(N_w)={math.log(N_w):.4f}  base(mean|A|)={base:.4f}"
                )

        if log_path:
            log_lines.append("  samples:")

        for j, i in enumerate(wrong_indices):
            orig_adv = orig_advs[j]
            delta_desired = delta_desired_list[j]

            max_delta = abs(orig_adv) / kappa
            delta_final = math.copysign(min(abs(delta_desired), max_delta), delta_desired)

            new_adv = orig_adv + delta_final
            scores[i] = scores[i].new_tensor(new_adv)

            sum_delta_abs += abs(delta_final)
            n_adjusted += 1

            if log_path:
                ans_disp = answers_norm[j][:20]
                if K == 1:
                    log_lines.append(
                        f"    idx={i} answer='{ans_disp}'  orig={orig_adv:.4f}"
                        f"  delta_desired={delta_desired:.4f}  delta_final={delta_final:.4f}"
                        f"  final={new_adv:.4f}"
                    )
                else:
                    log_lines.append(
                        f"    idx={i} answer='{ans_disp}'  orig={orig_adv:.4f}"
                        f"  p={p_list[j]:.4f}  I={I_list[j]:.4f}  C={C_list[j]:+.4f}"
                        f"  delta_desired={delta_desired:+.4f}  delta_final={delta_final:+.4f}"
                        f"  final={new_adv:.4f}"
                    )

    groups_processed = n_groups_b + n_groups_c
    if log_path and groups_processed > 0:
        header = [
            "=" * 60,
            f"=== step {step} (branch_adv) ===",
            f"  groups processed: {groups_processed}  (B={n_groups_b} C={n_groups_c} skip={n_groups_skip})",
            "=" * 60,
        ]
        full_log = "\n".join(header + log_lines) + "\n"
        log_dir = os.path.dirname(os.path.abspath(log_path))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(full_log)

    out_metrics["groups_b"] = n_groups_b
    out_metrics["groups_c"] = n_groups_c
    out_metrics["groups_skip"] = n_groups_skip
    out_metrics["groups_total"] = groups_processed
    out_metrics["mean_wrong_per_group"] = (sum_wrong / groups_processed) if groups_processed > 0 else 0.0
    out_metrics["mean_unique_answers"] = (sum_k / groups_processed) if groups_processed > 0 else 0.0
    out_metrics["mean_delta_abs"] = (sum_delta_abs / n_adjusted) if n_adjusted > 0 else 0.0


EDAS_ALPHA, EDAS_BETA, EDAS_KAPPA = 0.4, 0.2, 2.0
_EDAS_STEP = [0]


@register_adv_est("edas")
def compute_edas_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    config: Optional[AlgoConfig] = None,
    non_tensor_batch: Optional[dict] = None,
    batch=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-relative outcome advantage (as the official compute_grpo_outcome_advantage) plus the official EDAS
    adjustment. Fails loudly if the reward function's fields did not reach this point, so a broken pipeline can never
    silently train plain GRPO under the EDAS name."""
    nb = non_tensor_batch or {}
    missing = [k for k in ("accuracy", "answer_pred", "format") if k not in nb or any(v is None for v in nb[k])]
    if missing:
        raise ValueError(f"EDAS needs the reward fields {missing}; got {sorted(nb)}")
    norm_by_std = bool(config.get("norm_adv_by_std_in_grpo", True)) if config is not None else True
    scores = token_level_rewards.sum(dim=-1)
    id2score, id2mean, id2std = defaultdict(list), {}, {}
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            else:
                st = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(st)
                id2std[idx] = torch.std(st)
        for i in range(bsz):
            if norm_by_std:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
        metrics: dict = {}
        _apply_branch_advantage_adjustment(
            scores=scores,
            index=index,
            acc_list=[float(x) for x in list(nb["accuracy"])],
            answer_list=[str(x) for x in list(nb["answer_pred"])],
            format_list=[float(x) for x in list(nb["format"])],
            alpha=EDAS_ALPHA,
            beta=EDAS_BETA,
            kappa=EDAS_KAPPA,
            log_path=None,
            step=_EDAS_STEP[0],
            out_metrics=metrics,
        )
        _EDAS_STEP[0] += 1
        path = os.environ.get("EDAS_METRICS", "edas_metrics.jsonl")
        with open(path, "a") as f:
            f.write(_edas_json.dumps({"call": _EDAS_STEP[0], "mathruler": _HAS_MATHRULER, **metrics}) + "\n")
        scores = scores.unsqueeze(-1) * response_mask
    return scores, scores
