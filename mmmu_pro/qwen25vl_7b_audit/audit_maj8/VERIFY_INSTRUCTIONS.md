# Adversarial second review of root-cause calls (MMMU-Pro vision, Qwen2.5-VL-7B-Instruct, 8-sample vote)

A first auditor classified why a vision-language model answered each question wrongly. You are
the second, **adversarial** reviewer: your job is to try to REFUTE the first auditor's call by
looking at the images yourself. Agree only if the call survives your attempt to break it.

Setting: MMMU-Pro **vision**. The model saw ONE image, the `screenshot`, in which the question,
all options and the figure are rendered together.
The response shown is ONE of 8 responses the model sampled for this question (temperature 0.7): the first one
giving the most common wrong answer among the 8, which beat the correct answer in the vote (or the first response, if none of the 8 gave an answer).
`all_8_ballots` lists the 8 sampled answers ('-' = no answer); the model's greedy answer to this question was correct.
`reference_images` are the original figure(s) at full resolution (the model did not see them
separately; use them only to check details). `question` and `options` are the text rendered in
the screenshot, typed out for you. Each case also has the labelled `correct_answer`, the
`model_answer`, the model's full response (`model_reasoning`), the first auditor's call
(`first_pass`) and a `review_type`.

## For EVERY case

1. **Open the screenshot and every reference image with the Read tool and look at them
   yourself** before reading the first auditor's argument closely. Decide what the image
   actually shows and what the right answer is.
2. Then test the first auditor's call according to `review_type`:

   - `perception`: the first auditor says the model misread the screenshot. Try to refute it:
     (a) is the statement attributed to the model really in `model_reasoning`?
     (b) does the screenshot really contradict it, or is the model's reading defensible / the
         auditor's reading wrong?
     (c) is it the DECISIVE error: with that fact read correctly, would the model's own
         reasoning plausibly reach the labelled answer, or would it still fail for a knowledge or
         reasoning reason?
     Confirm `perception` only if (a), (b) and (c) all hold.
   - `ambiguous`: the first auditor says the question or its labelled answer is defective or
     indeterminate. Try to DEFEND the labelled answer: is there a standard reading (textbook
     convention, the usual interpretation in the field, what the image shows on a careful look)
     under which the labelled answer is uniquely correct and the model is wrong? If yes, the
     call is refuted: give the model's actual root cause. Confirm `ambiguous` only if the
     labelled answer really cannot be defended, or several options are equally correct.
   - `control`: the first auditor says the error is knowledge, reasoning or calculation. Check
     specifically whether the model in fact MISREAD THE SCREENSHOT earlier in its reasoning (a
     wrong visual fact, or a misread question or option text, that the later error depends on).
     If so, refute and call it `perception`.

3. Root-cause definitions (same as the first pass):
   `perception` = the model states something about the screenshot (figure or rendered text) that
   it does not show, and the wrong answer follows from it; `reasoning` = visual facts right,
   logic/method/option-matching wrong; `knowledge` = reads correctly, applies a wrong or missing
   domain fact; `calculation` = arithmetic slip; `ambiguous` = defective or indeterminate
   question/label.

Do not write temporary files anywhere. Do not consult any file other than these instructions,
your case file and its images.

## Output

Write a JSON list (one object per case, same order as the input) to the path given in your task:

```json
{
  "id": "<case id>",
  "review_type": "perception | ambiguous | control",
  "verdict": "confirmed | refuted",
  "final_root_cause": "perception | reasoning | knowledge | calculation | ambiguous",
  "perception_kind": "text | figure | (empty string unless final_root_cause is perception)",
  "confidence": 0.0-1.0,
  "what_the_image_shows": "one sentence on the decisive visual fact, from your own look",
  "reason": "one or two sentences: why the first call stands or falls",
  "gold_defensible": true/false
}
```

When finished, reply with only: counts of confirmed / refuted per review_type.
