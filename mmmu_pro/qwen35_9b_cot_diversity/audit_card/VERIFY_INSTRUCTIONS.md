# Adversarial second review of root-cause calls (MMMU-Pro, Qwen3.5-9B, model-card sampling)

A first auditor classified why a vision-language model answered each question wrongly. You are
the second, **adversarial** reviewer: your job is to try to REFUTE the first auditor's call by
looking at the image yourself. Agree only if the call survives your attempt to break it.

Each case has: the question, the 10 options, the labelled correct answer, the model's majority
answer, the model's reasoning for one wrong sample (`model_reasoning`), the image paths, the
first auditor's call (`first_pass`), and a `review_type`.

## For EVERY case

1. **Open every image with the Read tool and look at it yourself** before reading the first
   auditor's argument closely. Decide what the image actually shows and what the right answer is.
2. Then test the first auditor's call according to `review_type`:

   - `perception` — the first auditor says the model misread the image. Try to refute it:
     (a) is the statement attributed to the model really in `model_reasoning`?
     (b) does the image really contradict it, or is the model's reading defensible / the auditor's
         reading wrong?
     (c) is it the DECISIVE error — with that fact read correctly, would the model's own reasoning
         plausibly reach the labelled answer — or would it still fail for a knowledge/reasoning
         reason?
     Confirm `perception` only if (a), (b) and (c) all hold.
   - `ambiguous` — the first auditor says the question or its labelled answer is defective or
     indeterminate. Try to DEFEND the labelled answer: is there a standard reading (textbook
     convention, the usual interpretation in the field, what the image shows on a careful look)
     under which the labelled answer is uniquely correct and the model is wrong? If yes, the call
     is refuted: give the model's actual root cause. Confirm `ambiguous` only if the labelled
     answer really cannot be defended, or several options are equally correct.
   - `control` — the first auditor says the error is knowledge / reasoning / calculation. Check
     specifically whether the model in fact MISREAD THE IMAGE earlier in its reasoning (a wrong
     visual fact that the later error depends on). If so, refute and call it `perception`.

3. Root-cause definitions (same as the first pass):
   `perception` = the model states something about the image that the image does not show, and the
   wrong answer follows from it; `reasoning` = visual facts right, logic/method/option-matching
   wrong; `knowledge` = sees correctly, applies a wrong or missing domain fact; `calculation` =
   arithmetic slip; `ambiguous` = defective or indeterminate question/label.

4. **Only if the case contains `correct_sample_reasoning`** (another sample of the same model, on
   the same question, that reached the labelled answer): compare the two samples on the decisive
   visual fact. Does the correct sample read that fact from the image differently — and correctly —
   or does it state the same reading and get to the right answer some other way?

Do not write temporary files anywhere. Do not consult any file other than these instructions, your
case file and its images.

## Output

Write a JSON list (one object per case, same order as the input) to the path given in your task:

```json
{
  "id": "<case id>",
  "review_type": "perception | ambiguous | control",
  "verdict": "confirmed | refuted",
  "final_root_cause": "perception | reasoning | knowledge | calculation | ambiguous",
  "confidence": 0.0-1.0,
  "what_the_image_shows": "one sentence on the decisive visual fact, from your own look",
  "reason": "one or two sentences: why the first call stands or falls",
  "gold_defensible": true/false,
  "correct_sample_reads_fact": "correctly_and_differently | same_reading_as_wrong_sample | not_stated | no_correct_sample",
  "correct_sample_note": "one sentence, or empty string"
}
```

When finished, reply with only: counts of confirmed / refuted per review_type.
