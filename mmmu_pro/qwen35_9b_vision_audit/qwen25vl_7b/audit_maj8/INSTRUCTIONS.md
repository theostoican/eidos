# Root-cause audit of wrong answers (MMMU-Pro vision, Qwen2.5-VL-7B-Instruct, 8-sample vote)

You are auditing why a vision-language model answered multiple-choice questions wrongly. This is
MMMU-Pro's **vision** setting: the model received ONE image, a screenshot in which the question,
all answer options and the figure are rendered together, plus only this text instruction:
"Read the question and every option carefully, then reason step by step to solve it. The last
line of your response must be exactly of the form 'Answer: $LETTER'."
The response shown is ONE of 8 responses the model sampled for this question (temperature 0.7): the first one
giving the most common wrong answer among the 8, which beat the correct answer in the vote (or the first response, if none of the 8 gave an answer).
`all_8_ballots` lists the 8 sampled answers ('-' = no answer); the model's greedy answer to this question was correct.

Each case gives you:
- `screenshot`: the image exactly as the model saw it (already resized to the model's input size);
- `reference_images`: the original figure(s) of the same question at full resolution, from the
  standard MMMU-Pro set. The model did NOT see these separately; they only help you check fine
  details. Judge the model against what the screenshot shows;
- `question` and `options`: the text that is rendered in the screenshot (typed out for you; the
  model had to read it from the screenshot);
- `correct_answer` (the dataset label), `model_answer` (the letter it was scored with), and
  `model_reasoning`, its full response. `response_cut_off` is true when the response hit the
  1,024-token limit before its final answer line; the scored letter is then just the last option
  letter the scoring script found in the unfinished text (or none), not a choice the model made.

## What to do for EVERY case

1. **Open the screenshot with the Read tool and look at it yourself**, then the reference
   image(s). Do not judge a case without having looked. Work out what a correct solver needs to
   see.
2. Read the model's reasoning. Find the **first point where it goes wrong**: the earliest
   statement that, once made, leads to the wrong answer.
3. Classify that first error into exactly one `root_cause`:
   - `perception`: the model states something about the screenshot that is not what it shows.
     This covers the figure (misread number, label, symbol, axis or table cell; wrong count;
     wrong spatial relation or direction; wrong colour, shape or texture; wrong identification of
     what is depicted; missed a visible element the answer depends on) AND the rendered text
     (misread the question or an option, attached an option to the wrong letter, missed an
     option). The test: with the screenshot read correctly, would the model's own subsequent
     reasoning plausibly have reached the correct answer?
   - `reasoning`: the visual facts it states are right (or irrelevant), but the logic,
     inference, method or option-matching built on them is wrong.
   - `knowledge`: it reads the screenshot correctly and reasons validly from what it believes,
     but the domain fact, rule or convention it applies is wrong or missing.
   - `calculation`: set-up and readings are right; an arithmetic or algebra slip gives the wrong
     value.
   - `ambiguous`: the question or the labelled answer is itself defective or genuinely
     indeterminate from the image, or you cannot tell which of the above applies.
   Recognising WHAT is depicted (which artwork, organism, pathology pattern, chord) counts as
   `perception` when the distinguishing visual features are visible and the model describes them
   wrongly, and as `knowledge` when it describes the visible features correctly but maps them to
   the wrong name or concept.
4. Be conservative with `perception`: call it only when you can point to a specific statement in
   the model's reasoning that contradicts what you see. Quote that statement exactly.
5. If `response_cut_off` is true, classify the first error in the text that is there. Use
   `cut_off` only if there is no error before the response ran out of tokens.

## Output

Write a JSON file (path given in your task) containing a list with one object per case, in the
same order as the input, with exactly these fields:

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

`perception_kind` is `text` when the misread is of the rendered question or option text, and
`figure` when it is of the figure, chart, table or diagram.

Do not skip cases. Do not use any information other than the case file and its images, and do
not write any file other than your output file. When finished, reply with only a one-line count
per root_cause.
