# Qwen3.5-9B, MMMU-Pro standard setting: audit of the 464 vote failures (reference data)

The two-pass root-cause audit of every question the 8-sample vote gets wrong in the standard-setting run
(model-card sampling; the answers are `../../qwen35_9b_cot_diversity/cots/card_t10.shard*.jsonl.gz` on main). The vision
analysis in `..` compares against it question by question. These files were produced in `qwen35_9b_cot_diversity/` and
are copied here unchanged, so the scripts' relative paths (`outputs/`, `audit_card/`, `../common`, `cots/`) refer to
that folder.

| file | what |
|---|---|
| `outputs/RESULT_CARD_FAILURES_AUDIT.md` | the audit's report (root-cause breakdown, second-review effect, where diversity helps) |
| `outputs/RESULT_CARD_FAILURES.md`, `outputs/RESULT_CARD_FAILURES_PERCEPTION.md` | the earlier failure reports of the same run |
| `outputs/card_failures_questions.json` | per-question summary of the run (votes, groups A-E, ...); `../prep.py` checks its scoring against it |
| `audit_card/final_labels.json` | final root cause per vote failure (second review where reviewed, else the first pass) |
| `audit_card/{cases,results,verify_cases,verify_results}/`, `labels.json` | the cases, both passes' raw outputs and the first-pass labels (the case images are not committed) |
| `audit_card/INSTRUCTIONS.md`, `VERIFY_INSTRUCTIONS.md`, `assemble.py` | the auditors' instructions and the assembly script |
| `card_failures.py`, `card_failures_audit.py`, `card_failures_perception.py` | the scripts that wrote the reports above |
