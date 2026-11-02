# Root-cause audit of wrong answers (MMMU-Pro vision, Qwen3.5-9B, majority vote over 16 samples)

You are auditing why a vision-language model answered multiple-choice questions wrongly. This is MMMU-Pro's
**vision** setting: the model received ONE image, a screenshot in which the question, all answer options and the
figure are rendered together, plus only this instruction: "Write out the multiple-choice question in the image and
then solve it. The last line of your response should be of the following format: 'Answer: $LETTER' ... Think step by
step before answering." It is a thinking model; it answered `n_samples` times (16, or 8 for a few cases; temperature
1.0) and the majority vote was wrong (`lost_at` says whether over all samples, over the first 8, or both).

Each case gives you:
- `screenshot`: the image the model saw;
- `reference_images`: the original figure(s) of the same question at full resolution, from MMMU-Pro's standard set.
  The model did NOT see these separately; use them only to check fine details. Judge the model against the screenshot;
- `question` and `options`: the text rendered in the screenshot, typed out for you (the model had to read it);
- `correct_answer` (the dataset label), `all_ballots` (the sampled answers in order, '-' = none), `model_answer` (the
  most common wrong answer of the lost vote) and `model_reasoning`: ONE sample that gave `model_answer`, including its
  thinking.
  Long reasoning has its middle omitted (marked); `trace_truncated` says so. `response_cut_off` is true when that
  sample hit the 40,960-token limit without answering.

## What to do for EVERY case

1. **Open the screenshot with the Read tool and look at it yourself**, then the reference image(s). Do not judge a case
   without having looked. Work out what a correct solver needs to see.
2. Read the model's reasoning. Find the **first point where it goes wrong**: the earliest statement that, once made,
   leads to the wrong answer. The model was asked to write out the question first; a wrong transcription of the
   question or an option is a statement about the screenshot like any other.
3. Classify that first error into exactly one `root_cause`:
   - `perception`: the model states something about the screenshot that is not what it shows. This covers the figure
     (misread number, label, symbol, axis or table cell; wrong count; wrong spatial relation or direction; wrong colour,
     shape or texture; wrong identification of what is depicted; missed a visible element the answer depends on) AND
     the rendered text (misread or mis-transcribed the question or an option, attached an option to the wrong letter,
     missed an option). The test: with the screenshot read correctly, would the model's own subsequent reasoning
     plausibly have reached the correct answer?
   - `reasoning`: the visual facts it states are right (or irrelevant), but the logic, inference, method or
     option-matching built on them is wrong.
   - `knowledge`: it reads the screenshot correctly and reasons validly from what it believes, but the domain fact,
     rule or convention it applies is wrong or missing.
   - `calculation`: set-up and readings are right; an arithmetic or algebra slip gives the wrong value.
   - `ambiguous`: the question or the labelled answer is itself defective or genuinely indeterminate from the image,
     or you cannot tell which of the above applies.
   - `cut_off`: only if `response_cut_off` is true and there is no error before the sample ran out of tokens.
   Recognising WHAT is depicted (which artwork, organism, pathology pattern, chord) counts as `perception` when the
   distinguishing visual features are visible and the model describes them wrongly, and as `knowledge` when it
   describes the visible features correctly but maps them to the wrong name or concept.
4. Be conservative with `perception`: call it only when you can point to a specific statement in the model's reasoning
   that contradicts what you see. Quote that statement exactly.
5. If the decisive step is in the omitted middle and cannot be inferred, lower your confidence rather than guessing.

## Output

Write a JSON file (path given in your task) containing a list with one object per case, in the same order as the
input, with exactly these fields:

```json
{
  "id": "<case id>",
  "root_cause": "perception | reasoning | knowledge | calculation | ambiguous | cut_off",
  "perception_kind": "text | figure | (empty string unless root_cause is perception)",
  "confidence": 0.0-1.0,
  "decisive_error": "one or two sentences: the first wrong step, quoting the model where possible",
  "misread_fact": "for perception only: what the model said vs what the screenshot shows; else empty string",
  "visual_info_required": "one sentence: what must be read from the screenshot to answer correctly",
  "secondary_cause": "another root_cause that also contributed, or empty string",
  "gold_questionable": true/false
}
```

`perception_kind` is `text` when the misread is of the rendered question or option text, and `figure` when it is of
the figure, chart, table or diagram.

Do not skip cases. Do not use any information other than the case file and its images, and do not write any file
other than your output file. When finished, reply with only a one-line count per root_cause.
