# Handoff: collision_rl (state on 2026-12-12)

For the next agent picking this up. Read this, then `README.md` (results table and file map). Update this file when the
state changes.

## The project

An analysis paper: does RL with "diversity-for-voting" rewards make majority voting pay off on a small VLM?
Qwen3-VL-2B-Instruct + LoRA, trained on an MMMU-derived pool, evaluated on MMMU-Pro (1,591 single-image questions,
10 options, 16 samples at 16,384 tokens). Target: a workshop at ICLR 2027 (paper deadlines late Jan to 1 Feb 2027;
notification 26 Feb 2027). No accepted-workshop list was out on 2026-12-11; re-check
`https://iclr.cc/virtual/2027/events/workshop`. Candidates so far: MMJudge (status unknown), SpaVLE (likely accepted,
weak fit, has a 2-page negative-results track).

**Main finding:** no method spreads the model's errors. Every voting gain is an accuracy gain; the wrong answers stay
largely the untrained model's. Final table: `analysis/unified.py` → `analysis/unified.md`, copied into `README.md`.

| Run | Code | Script | Notes |
|---|---|---|---|
| GRPO, collision (`--spoiled min`), D-FUSEr | ours (`train.py`) | `tierstd.sh` | 64 kept questions/step, 60 steps, model's default sampling (top-p 0.8, top-k 20) |
| GRPO, EDAS (official code), majority vote (Tang et al. 2025) | verl v0.10.0 | `tierverl.sh`, `verlrun/` | plain temperature 1.0 in training and evaluation |
| untrained at plain T 1.0 (`baseVerl`) | ours (`evaluate.py`) | `tierverl.sh majvote` | the single untrained row in the table |

Appendix runs (smaller recipe, 150-step continuation): `tier16k.sh`, `tiercm16k.sh`, `tier150.sh`, analysed in
`analysis/run150.py`. Earlier ViRL39K-pool experiments (`tier1.sh`, `run.sh`, `results/`) are superseded and must not
be re-added to the paper.

## Where things live

- **This repo, branch `collision-rl-std-recipe`:** the code, the analysis scripts and their reports
  (`analysis/*.md`), and the paper (`paper/`: `main.tex`, `refs.bib`, `figdata.py`, `data/`, `main.pdf`; build with
  `tectonic main.tex`). The paper is anonymous, but the repository is public under the owner's account, so anyone
  who finds it can link the two.
- **Not in the repo:** `remote/`, the synced outputs of the cloud runs (per-question results, logs, adapters, about
  1 GB). Every analysis script reads it. It is on the working machine under `~/eidos/collision_rl/remote/`.
- **Pages (private to the owner):** code review viewer and training curves, as claude.ai artifacts; the owner has the
  links.

## Findings from the last session (not yet in the paper)

1. **Convergence is not shown.** 60 steps is a fixed budget. In our code almost all training-accuracy gain is in steps
   1–20 (unfinished answers 29% → 0.3%); after that accuracy is flat within noise, but GRPO and D-FUSEr answers are
   still shortening in steps 41–60 (−5.3k and −4.0k chars). No held-out evaluation exists between step 0 and 60.
   Details: `analysis/train_curves.py` → `analysis/train_curves.md`.
2. **verl's training-accuracy curve cannot show progress.** verl v0.10.0 computes `critic/score/mean` after the group
   filter, i.e. only over questions with mixed answers, so it sits near 46% by construction. Our code's `acc` is over
   all ~128 sampled questions. Do not compare the two.
3. **verl runs learned little, for a real reason.** Held-out pass@1 over the untrained model at the same sampling:
   +1.4 [+0.8, +2.0] GRPO, +1.0 EDAS, +0.6 majority vote. At plain T 1.0 the untrained model already finishes 99.8% of
   answers, so the "learn to finish" gain that drives our code's runs does not exist. The final LoRA B norms are about
   0.52 in verl against about 1.0 in our code (our GRPO at step 20: 0.55), with the same lr and steps.
   Learning rate (2e-5), grad norm (~0.14, below clip 1.0) and the sampler–trainer probability gap (0.004) look normal.

## Open items (ask the owner before doing any of them)

- **Paper wording, free:**
  - Appendix E's last paragraph says "about 60 steps is near the best point for every reward". Only 60 vs 100/150 was
    compared, so change it to "60 steps beats 100 and 150 under this recipe".
  - Add "fixed 60-step budget, convergence not shown" to the limitations.
  - Optionally add finding 3 (update-size comparison) to the verl appendix.
- **Held-out curve, paid:** evaluate the saved step-20 adapters (all three runs in our code) and step-40 adapters
  (collision and D-FUSEr only; GRPO's step 40 was not synced) on a 500-question × 8-sample subset. Estimated $5–8. verl
  kept no intermediate checkpoints, so verl would need retraining.
- **Earlier offers still open:** MMStar evaluation (~$15–20); sibling-leakage check; perception-vs-reasoning error
  analysis (needs LLM labelling, so API cost); related-work paragraph (Adapter Thickets 2610.00991, Uniqueness-Aware RL
  2601.08763, DARLING, max@k 2510.23393; verify each first).
- **Push:** this machine has no GitHub credentials; the owner pushes or provides a token file.

## Rules the owner has set (follow them)

- **GPU spend needs explicit approval every time.**
  - Before any launch, list the key settings (model, steps, token budget, sampling, eval size) and a cost estimate, and
    wait for a yes.
  - If a projection exceeds the stated budget, stop and ask.
  - Credit on vast.ai was $18.81 after the verl runs.
- **vast.ai instances:**
  - Rent, test and bootstrap in one call; never leave a GPU idle; destroy or stop instances as soon as they are not
    needed.
  - Filter offers by maximum rental duration, since an expired host contract stops the instance.
  - Never touch instances you did not create.
  - The API key is read from `~/.vast_api_key`; never print it.
- **Before proposing a new method or idea**, search the literature and report the nearest prior work.
- **Papers report final results only.** No post-mortem of our own earlier claims; protocol facts stated plainly.
- **Privacy.**
  - Keep the owner's email out of anything shared or pushed (the SSH public key in `vast/launch*.sh` is redacted for
    this reason).
  - Commits use the GitHub no-reply address.
- **Git.** Commit or push only when asked; never push to `main`.
