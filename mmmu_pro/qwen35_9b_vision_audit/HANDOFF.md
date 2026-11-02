# Handoff: why Qwen3.5-9B fails on MMMU-Pro **vision**, and what majority voting can and cannot fix

**For:** the next Claude agent, on a machine with H100s (or other ≥80 GB GPUs). Everything needed is in this folder,
plus two things already on main that it only reads: `../qwen35_9b_cot_diversity/cots/card_t10.shard*.jsonl.gz` and
`../common/analyze.py`. **Keep all new work inside this folder.**
**Owner:** Theo Stoican. Ask before spending money or pushing.

## The task in one paragraph

Generate **16** thinking samples from Qwen3.5-9B for **all 1,730 questions of MMMU-Pro's vision setting**: one
screenshot holding question, options and figure, with the official `cot.vision` prompt. Use **the same model-card
sampling as the existing standard-setting run**.
- **maj@16** is the primary vote.
- **maj@8** on samples 0–7 is the like-for-like comparison with the standard run, which has 8 samples per question.

Then audit every question either vote gets wrong with the same two-pass Claude-subagent audit used before, and write
`RESULT.md` and charts. The result is a question-by-question comparison of
the same model on the same questions with typed text vs a screenshot, and a root-cause breakdown of what the vote loses.

## What already exists (read these first)

| what | where |
|---|---|
| Standard-setting run, same model and sampling (1,729 questions × 8), on main | `../qwen35_9b_cot_diversity/cots/card_t10.shard*.jsonl.gz` |
| Its audit of all 464 vote failures (two passes) | `standard_audit/outputs/RESULT_CARD_FAILURES_AUDIT.md`, labels in `standard_audit/audit_card/final_labels.json`, instructions in `standard_audit/audit_card/*.md` (see `standard_audit/README.md`) |
| The same method on Qwen2.5-VL-7B, vision setting, 200 questions, greedy + 8 samples | `qwen25vl_7b/RESULT.md`, `RESULT_MAJ8.md`, `charts/` |
| The generator: the repo's `cot_gen.py` / `cot_gen_stream.py` with `--setting vision` added | `gen/` (with `serve.sh` and the engine settings `serve_gpu*.env`) |

Findings so far that this run should confirm or refute on a strong thinking model:
- **9B, standard setting:**
  - maj@8 0.732.
  - The 464 vote failures split as perception 28%, knowledge 27%, reasoning 17%, ambiguous label 28%.
  - Perception failures were often outvoted: the correct answer was sampled in 62% of them.
- **7B, vision setting:**
  - maj@8 0.393 vs pass@8 0.685.
  - Perception errors are systematic: in 74% of perception vote losses one wrong answer got at least 5 of 8 votes, against 31% for reasoning losses.
  - Almost all of the 7B's perception errors were in the figure (31 of 33), not the rendered text.

## Questions to answer (decided before seeing the data)

1. **Accuracy:** vision vs standard for the same model on the same questions: pass@1, maj@8, pass@8, with paired
   question-bootstrap CIs. Also maj@16 and pass@16 for vision, and maj@16 − maj@8 (`report.py` section A).
2. **Root causes of the vision losses at maj@16:** perception, knowledge, reasoning, calculation, ambiguous label, and
   cut-off. For perception, split figure vs rendered text (section D).
3. **Questions lost only in the vision setting** (at maj@8, where the standard vote was right): is the cause mostly
   *text* perception, i.e. reading the screenshot (section F)?
4. **Concentration:** are perception losses concentrated (one wrong reading taking at least 5/8 of the samples) more
   than reasoning losses, as for the 7B? This is the case where more samples can't help; compare maj@8 and maj@16
   (section E, chart 2).
5. **Does a correct sample read the image differently?** On outvoted perception losses, does a correct sample read the
   decisive fact differently and correctly (section G, as in the standard audit's section D)?

## Machine and cost

- **GPU:** the standard run measured about **6,400 output tokens/s per H100** (bf16 weights, fp8 KV cache, no
  speculative decoding). At about 8,300 tokens per thinking answer, 1,730 × 16 samples is about 230M tokens: **about
  10 h on one H100, about 5 h on two** (half of it for the first 8 samples). A 24 GB RTX 4090 did about 510 tokens/s,
  which would take 5–6 days, so don't.
- **Disk:** about 30 GB for the model and data, plus about 1 GB of output.
- **Software:** Python 3.12; `vllm==0.30.0` (the standard run used 0.26; both load Qwen3.5); `datasets`, `aiohttp`,
  `numpy`, `scipy`, `pillow`, `matplotlib`. `gen/serve.sh` activates `/venv/vllm` if it exists, otherwise the current environment.
- **Audit:** each case cost about 7k subagent tokens in the first pass and about 8k in the second. The audited set is
  every question lost at maj@16 or maj@8; with accuracy around 0.6–0.7 expect 500–700 of them. That's about 35–45
  first-pass batches, about 20 review batches, about 6–8M tokens. Run
  the subagents in waves of about 10.

## Steps

All commands run from `mmmu_pro/qwen35_9b_vision_audit/` unless stated otherwise.

**0. Setup.**
```bash
pip install vllm==0.30.0 datasets aiohttp numpy scipy pillow matplotlib
export HF_HOME=/workspace/.hf_home
huggingface-cli download Qwen/Qwen3.5-9B          # about 19 GB; MMMU-Pro downloads on first use
```

**1. Smoke test (about 15 min).** Six questions, 4,096-token cap, separate output file, in the same two passes as the
real run.
```bash
ENV_FILE=serve_gpu0.env OUT=smoke_vision ./generate.sh 1 8 --limit 6 --max-tokens 4096
ENV_FILE=serve_gpu0.env OUT=smoke_vision ./generate.sh 1 16 --limit 6 --max-tokens 4096
python prep.py --vision gen/outputs/smoke_vision.jsonl --out outputs/smoke_questions.json
```
Check:
- 96 rows: the second call logs `48 samples done, 48 to generate`;
- `prep.py` prints a vision16 line;
- every row has `"setting": "vision"`;
- `text` starts with thinking and ends with `Answer: X` (or hit the cap);
- no `[reject]` or `[error]` lines in the log;
- the engine log has no `--reasoning-parser`.

Then delete the smoke files (`gen/outputs/smoke_vision*`, `gen/logs/smoke_vision*`, `outputs/smoke_questions.json`).

**2. Generate, in two passes.** The first pass leaves a complete 8-sample set, the one compared with the standard
run, even if the second pass is interrupted.
```bash
./generate.sh 2 8        # samples 0-7 for every question (two GPUs; use 1 for one)
./generate.sh 2 16       # adds samples 8-15. Re-run either command to resume after any stop.
```
Watch `gen/logs/vision_card_metrics.jsonl` (tokens/s) and the `[gen] ... eta` lines. When done:
- 27,680 rows (1,730 × 16), none duplicated (the generator refuses duplicates);
- cut-off share near the standard run's 0.2%;
- no rejected prompts.

If time runs out after the first pass, the analysis still works: `report.py` and `charts.py` fall back to maj@8 and
say so.

**3. Commit the generations.** GitHub refuses files over 100 MB, so split them into gzip shards of under 50 MB, named
like the standard run's:
```bash
mkdir -p cots && split -n l/24 -d --additional-suffix=.jsonl gen/outputs/vision_card.jsonl cots/vision_card.shard && gzip cots/vision_card.shard*.jsonl
ls -la cots/vision_card.shard*   # each < 50 MB; raise 24 if not
```
`prep.py` and `build_cases.py` read both `gen/outputs/vision_card.jsonl` and `cots/vision_card*.jsonl.gz`, and refuse a
sample present in both. So once the shards exist, move `gen/outputs/vision_card.jsonl` out of the way (it is
git-ignored).

**4. Summarise.** `python prep.py` prints maj@8 for both settings and maj@16 for vision. Its last line must say the
standard-run votes agree with `standard_audit/outputs/card_failures_questions.json` on all shared questions. If they don't, the
scoring has drifted from the standard analysis: stop and find out why.

**5. Build the cases.** `python build_cases.py` writes one case for every question lost at maj@16 or at maj@8, into
`audit/cases/batch_XX.json` (16 cases each), along with `audit/images/` and `audit/correct_samples.json`. Each case
carries all 16 answers, `lost_at`, and one losing sample's reasoning.

**6. First pass.** For every batch, one `general-purpose` subagent with this prompt (absolute paths):
> You are a first-pass auditor in a root-cause audit of a vision-language model's wrong answers. Read the instructions
> at `<ABS>/audit/INSTRUCTIONS.md` and follow them exactly. Your case file: `<ABS>/audit/cases/batch_XX.json`. Write your
> output (a JSON list, one object per case, same order, every case) to: `<ABS>/audit/results/batch_XX.json`. Open every
> case's screenshot and reference images with the Read tool before judging it. Do not read any other file, do not write
> any other file, and do not run inference or scripts other than what you need to write and validate your JSON. When
> finished, reply with only a one-line count per root_cause.

Then run `python audit/assemble.py`.
- **Missing results or id mismatches:** re-run that batch.
- **Quote-check flags:** mostly LaTeX rewritten as plain text, or text between two quotes, so they are harmless. Check
  that no flagged quote occurs in *another* case's trace, which would mean contamination; if one does, re-run that
  batch.

**7. Second pass.** Run `python build_verify.py`. It selects every perception call, every ambiguous or
label-questionable call, and 40 random controls, and attaches a correct sample to outvoted cases. Then one subagent per
`audit/verify_cases/vbatch_XX.json`:
> You are an adversarial second reviewer in a root-cause audit of a vision-language model's wrong answers. Read the
> instructions at `<ABS>/audit/VERIFY_INSTRUCTIONS.md` and follow them exactly. Your case file:
> `<ABS>/audit/verify_cases/vbatch_XX.json`. Write your output (a JSON list, one object per case, same order, every case)
> to: `<ABS>/audit/verify_results/vbatch_XX.json`. Open every case's screenshot and reference images with the Read tool
> yourself before weighing the first auditor's argument. Do not read any other file, do not write any other file, and do
> not run scripts other than what you need to validate your JSON. When finished, reply with only: counts of confirmed /
> refuted per review_type.

Reviewers sometimes skip a case. `python build_verify.py --missing` writes new batches holding only the cases that came
back without a result; review those the same way. `report.py` warns while any are missing.

**8. Report.** Run `python report.py`, then `python charts.py`. Open every PNG and look for overlaps and clipped
labels. Spot-check at least two confirmed perception cases yourself against their screenshots, and say so in the
summary.

**9. Deliver.** Commit, all inside this folder: `RESULT.md`, `charts/`, `audit/` (without `audit/images/`, already
in `.gitignore`), `outputs/questions.json` and `cots/vision_card.shard*.jsonl.gz`. Use a new branch,
`qwen35-9b-vision-results`, from main. `git diff --stat main` should list nothing outside this folder. Push and give the owner the compare link; the
owner's token can push but not open PRs.

## Pitfalls (each one cost time before)

- **Waiting on a process:** never `pkill -f` or `pgrep -f` a pattern that also matches your own shell command. Wait on a
  PID with `kill -0`.
- **Scripts that start vLLM** need an `if __name__ == "__main__":` guard, or the engine's spawned process re-runs the
  script.
- **The server must run without `--reasoning-parser`.** The generator aborts if the server splits the thinking out.
- **Don't change any sampling flag in `generate.sh`.** The comparison with the standard run depends on identical
  sampling. The resume guard refuses to mix configs, and the vision rows carry `"setting": "vision"` in their
  `sampling_cfg`.
- **The judge is never the model under test.** The original 7B notebook let the model judge itself, and that recovered
  under half the real perception errors.
- **Wrong answers, not test failures:** a sample counts as an answer only if it finished (`finish_reason == "stop"`);
  cut-off samples are spoiled ballots, wrong for pass@1 and absent from the vote.
- **Report noise honestly:** with 8 samples, group counts move by a few percent between two independent runs (for the
  7B, up to 10 of 200 questions).
