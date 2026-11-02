# Adversarial second review of root-cause calls (MMMU-Pro vision, Qwen3.5-9B, majority vote over 16 samples)

A first auditor classified why a vision-language model answered each question wrongly. You are the second,
**adversarial** reviewer: your job is to try to REFUTE the first auditor's call by looking at the images yourself.
Agree only if the call survives your attempt to break it.

Setting: MMMU-Pro **vision**. The model (a thinking model) saw ONE image, the `screenshot`, in which the question, all
options and the figure are rendered together, and was told to write out the question and then solve it. It answered
`n_samples` times; `all_ballots` lists the answers ('-' = none) and the majority vote was wrong (`lost_at`: over all
samples, over the first 8, or both). `model_reasoning` is one sample
that gave the most common wrong answer (`model_answer`); long reasoning has its middle omitted (marked).
`reference_images` are the original figure(s) at full resolution (the model did not see them separately; use them only
to check details). `question` and `options` are the text rendered in the screenshot, typed out for you. Each case also
has the labelled `correct_answer`, the first auditor's call (`first_pass`) and a `review_type`.

## For EVERY case

1. **Open the screenshot and every reference image with the Read tool and look at them yourself** before reading the
   first auditor's argument closely. Decide what the image actually shows and what the right answer is.
2. Then test the first auditor's call according to `review_type`:

   - `perception`: the first auditor says the model misread the screenshot. Try to refute it:
     (a) is the statement attributed to the model really in `model_reasoning`?
     (b) does the screenshot really contradict it, or is the model's reading defensible / the auditor's reading wrong?
     (c) is it the DECISIVE error: with that fact read correctly, would the model's own reasoning plausibly reach the
         labelled answer, or would it still fail for a knowledge or reasoning reason?
     Confirm `perception` only if (a), (b) and (c) all hold.
   - `ambiguous`: the first auditor says the question or its labelled answer is defective or indeterminate. Try to
     DEFEND the labelled answer: is there a standard reading (textbook convention, the usual interpretation in the
     field, what the image shows on a careful look) under which the labelled answer is uniquely correct and the model
     is wrong? If yes, the call is refuted: give the model's actual root cause. Confirm `ambiguous` only if the
     labelled answer really cannot be defended, or several options are equally correct.
   - `control`: the first auditor says the error is knowledge, reasoning or calculation. Check specifically whether
     the model in fact MISREAD THE SCREENSHOT earlier in its reasoning (a wrong visual fact, or a misread or
     mis-transcribed question or option, that the later error depends on). If so, refute and call it `perception`.

3. Root-cause definitions (same as the first pass): `perception` = the model states something about the screenshot
   (figure or rendered text) that it does not show, and the wrong answer follows from it; `reasoning` = visual facts
   right, logic/method/option-matching wrong; `knowledge` = reads correctly, applies a wrong or missing domain fact;
   `calculation` = arithmetic slip; `ambiguous` = defective or indeterminate question/label; `cut_off` = the sample ran
   out of tokens before any error.

4. **Only if the case contains `correct_sample_reasoning`** (another sample of the same model, on the same question,
   that reached the labelled answer): compare the two samples on the decisive visual fact. Does the correct sample read
   that fact from the screenshot differently, and correctly, or does it state the same reading and get to the right
   answer some other way?

Do not write temporary files anywhere. Do not consult any file other than these instructions, your case file and its
images.

## Output

Write a JSON list (one object per case, same order as the input) to the path given in your task:

```json
{
  "id": "<case id>",
  "review_type": "perception | ambiguous | control",
  "verdict": "confirmed | refuted",
  "final_root_cause": "perception | reasoning | knowledge | calculation | ambiguous | cut_off",
  "perception_kind": "text | figure | (empty string unless final_root_cause is perception)",
  "confidence": 0.0-1.0,
  "what_the_image_shows": "one sentence on the decisive visual fact, from your own look",
  "reason": "one or two sentences: why the first call stands or falls",
  "gold_defensible": true/false,
  "correct_sample_reads_fact": "correctly_and_differently | same_reading_as_wrong_sample | not_stated | no_correct_sample",
  "correct_sample_note": "one sentence, or empty string"
}
```

When finished, reply with only: counts of confirmed / refuted per review_type.
