# Root-cause audit of wrong answers (MMMU-Pro, Qwen3.5-9B at its model-card sampling defaults)

You are auditing why a vision-language model answered multiple-choice questions wrongly. Each
case gives you the question, the 10 options, the correct answer, the answer the model's
majority chose, the model's reasoning for one of its wrong samples, and the image file(s).

## What to do for EVERY case

1. **Open every image of the case with the Read tool and look at it yourself.** Do not judge a
   case without having looked at its image(s). Work out, from the image, what a correct solver
   needs to see.
2. Read the model's reasoning. Find the **first point where it goes wrong** — the earliest
   statement that, once made, leads to the wrong answer.
3. Classify that first error into exactly one `root_cause`:
   - `perception` — the model states something about the image that is not what the image
     shows (misread number/label/symbol, wrong count, wrong spatial relation or direction, wrong
     colour/shape/texture, wrong identification of what is depicted, missed a visible element
     that the answer depends on). The test: with the image read correctly, would the model's
     own subsequent reasoning plausibly have reached the correct answer?
   - `reasoning` — the visual facts it states are right (or irrelevant), but the logic,
     inference, method, or option-matching built on them is wrong.
   - `knowledge` — it sees the image correctly and reasons validly from what it believes, but
     the needed domain fact/rule/convention it applies is wrong or missing (e.g. recognises the
     structures correctly but attributes the wrong disease, misremembers a formula or a
     historical fact).
   - `calculation` — set-up and readings are right; an arithmetic/algebra slip produces the
     wrong value.
   - `ambiguous` — the question or the labelled answer is itself defective or genuinely
     indeterminate from the image, or you cannot tell which of the above applies.
   Recognising WHAT is depicted (which artwork, organism, pathology pattern, chord) counts as
   `perception` when the distinguishing visual features are visible and the model describes
   them wrongly; it counts as `knowledge` when the model describes the visible features
   correctly but maps them to the wrong name/concept.
4. Be conservative with `perception`: call it only when you can point to a specific statement
   in the model's reasoning that contradicts what you see in the image. Quote that statement.
5. The reasoning shown may have its middle omitted (marked). If the decisive step is in the
   omitted part and cannot be inferred, lower your confidence rather than guessing.

## Output

Write a JSON file (path given in your task) containing a list with one object per case, in the
same order as the input, with exactly these fields:

```json
{
  "id": "<case id>",
  "root_cause": "perception | reasoning | knowledge | calculation | ambiguous",
  "confidence": 0.0-1.0,
  "decisive_error": "one or two sentences: the first wrong step, quoting the model where possible",
  "misread_fact": "for perception only: what the model said vs what the image shows; else empty string",
  "visual_info_required": "one sentence: what must be read from the image to answer correctly",
  "secondary_cause": "another root_cause that also contributed, or empty string",
  "gold_questionable": true/false
}
```

Do not skip cases. Do not use any information other than the case file and the images. When
finished, reply with only a one-line count per root_cause.
