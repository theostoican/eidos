# Why Qwen2.5-VL-7B fails on MMMU-Pro (vision): a two-pass root-cause audit

Qwen2.5-VL-7B-Instruct, MMMU-Pro **vision** setting (question, options and figure in one screenshot), a fixed random sample of 200 test questions, one greedy response each (1,024 new tokens). Accuracy 64/200 = 0.320. Every one of the 136 wrong answers was judged from the response and the screenshot by a first auditor; 91 were re-examined by an adversarial second reviewer (all perception and ambiguous calls, plus a random control sample).

## A. What the second review did to the first-pass calls

| reviewed as | n | confirmed | overturned | overturned to |
|---|---|---|---|---|
| perception | 45 | 32 | 13 | perception->reasoning x7, perception->knowledge x6 |
| ambiguous | 21 | 20 | 1 | knowledge kept, label defended x1 |
| control | 25 | 24 | 1 | reasoning->perception x1 |

Control sample: 1 of 25 knowledge/reasoning/calculation calls turned out to be perception. Applied to the 44 un-reviewed calls of those kinds, that suggests about 2 more perception errors among them.

## B. Final breakdown

Shares of the 136 failures with 95% Wilson intervals; 'of all questions' is out of the 200 evaluated.

| root cause | failures | share of failures | share of all questions | second-reviewed |
|---|---|---|---|---|
| perception | 33 | 24% [18, 32] | 16.5% | 33 |
| knowledge | 36 | 26% [20, 34] | 18.0% | 19 |
| reasoning | 41 | 30% [23, 38] | 20.5% | 17 |
| calculation | 6 | 4% [2, 9] | 3.0% | 3 |
| ambiguous | 19 | 14% [9, 21] | 9.5% | 19 |
| cut_off | 1 | 1% [0, 4] | 0.5% | 0 |

Perception failures by what was misread: figure 31, rendered question/option text 2.
8 responses hit the 1,024-token limit before answering (their scored letter is an artefact of the fallback parser); their first errors: reasoning 4, perception 1, cut_off 1, ambiguous 1, knowledge 1.
A further 1 questions have a label both reviewers find questionable, although the model's own error is classified as reasoning 1.

Ceilings: fixing every perception failure would lift accuracy from 0.320 to at most 0.485 (+16.5 pp); with the 19 defective questions set aside, accuracy on the rest is 0.354 (an upper bound: only wrong answers were audited, so defective questions the model happened to get right stay in).

## C. Where the failures are (subjects with at least 4 failures)

| subject | failures | perception | knowledge | reasoning | other |
|---|---|---|---|---|---|
| Agriculture | 9 | 3 | 3 | 1 | 2 |
| Marketing | 8 | 2 | 1 | 3 | 2 |
| Biology | 7 | 2 | 0 | 5 | 0 |
| Clinical_Medicine | 6 | 2 | 1 | 2 | 1 |
| Diagnostics_and_Laboratory_Medicine | 6 | 2 | 4 | 0 | 0 |
| Pharmacy | 6 | 3 | 0 | 2 | 1 |
| Sociology | 6 | 0 | 5 | 0 | 1 |
| Art_Theory | 5 | 0 | 3 | 0 | 2 |
| History | 5 | 0 | 0 | 2 | 3 |
| Math | 5 | 2 | 0 | 2 | 1 |
| Mechanical_Engineering | 5 | 1 | 1 | 3 | 0 |
| Music | 5 | 1 | 4 | 0 | 0 |
| Physics | 5 | 1 | 0 | 0 | 4 |
| Psychology | 5 | 2 | 1 | 1 | 1 |
| Art | 4 | 0 | 4 | 0 | 0 |
| Electronics | 4 | 2 | 0 | 2 | 0 |
| Energy_and_Power | 4 | 0 | 1 | 3 | 0 |
| Finance | 4 | 0 | 0 | 1 | 3 |
| Manage | 4 | 1 | 0 | 2 | 1 |
| Materials | 4 | 0 | 1 | 3 | 0 |

## D. Against the original notebook's labels (the same 7B model judging its own errors)

| self-judge category | n | perception | knowledge | reasoning | calculation | ambiguous | cut_off |
|---|---|---|---|---|---|---|---|
| CHART_PLOT | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| COUNTING | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| DIAGRAM_SPATIAL | 13 | 8 | 2 | 3 | 0 | 0 | 0 |
| FORMAT_PARSING | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| REASONING | 114 | 21 | 34 | 34 | 6 | 18 | 1 |
| TABLE | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| UNKNOWN | 2 | 0 | 0 | 1 | 0 | 1 | 0 |

The notebook flagged 24 failures as multimodal; 15 of them are perception in this audit (precision 0.62), and they cover 15 of the 33 perception failures (recall 0.45).

## E. The same questions for Qwen3.5-9B (thinking, model-card sampling, 8 samples)

Caveat: the 9B ran the **standard** setting (question and options as text, figure as image), the 7B the vision setting.

On all 200 questions the 9B's maj@8 is 0.720 vs the 7B's greedy 0.320.

| 7B root cause | n | 9B maj@8 on them | 9B mean correct samples /8 | 9B also fails the vote |
|---|---|---|---|---|
| perception | 33 | 0.697 | 5.00 | 10 |
| knowledge | 36 | 0.611 | 4.56 | 14 |
| reasoning | 41 | 0.780 | 6.05 | 9 |
| calculation | 6 | 1.000 | 8.00 | 0 |
| ambiguous | 19 | 0.053 | 0.58 | 18 |
| cut_off | 1 | 1.000 | 8.00 | 0 |

Questions both models fail (51): the 7B's root cause (rows) against the 9B audit's (columns).

| 7B \ 9B | perception | knowledge | reasoning | calculation | ambiguous |
|---|---|---|---|---|---|
| perception | 5 | 3 | 2 | 0 | 0 |
| knowledge | 2 | 5 | 5 | 0 | 2 |
| reasoning | 4 | 0 | 4 | 0 | 1 |
| ambiguous | 0 | 1 | 1 | 0 | 16 |

Same root cause for both models on 30 of 51 shared failures.

## F. Confirmed perception failures (all)

| id | kind | what the model read vs what the screenshot shows |
|---|---|---|
| test_Agriculture_195 | figure | Model: leaves 'yellowish or pale' with uniform yellowing. Screenshot: a seedling with a strongly purple stem and petioles, purple-tinged veins and a fully purple small leaf. Only one leaf is pale yellow-green. |
| test_Agriculture_262 | figure | Model: leaf A healthy, C shows concentric-ring lesion, E healthy; screenshot: A has a large brown necrotic lesion, C is shriveled and curled with no ring pattern, E has a brown necrotic patch at its margin. |
| test_Basic_Medical_Science_218 | figure | Model: surface cells are flat; image: surface cells are large, rounded, dome-shaped (umbrella) cells bulging into the lumen, typical of transitional epithelium. |
| test_Basic_Medical_Science_24 | figure | Model: arrow points to the parietal lobe; screenshot: posterior view with the cerebellum below, arrow at the occipital pole / medial occipital cortex. |
| test_Biology_132 | figure | Model: 107 is a small pear-shaped organ. Screenshot: 107's leader line ends on a cut, hollow tube passing through the diaphragm at the top of the field, beside the aorta. That is the oesophagus at the hiatus, not a solid gland. |
| test_Clinical_Medicine_147 | figure | Model says no lines or streaks and no processing artefact. The radiograph shows faint regular horizontal striations/marks across its upper part, consistent with roller marks from a dirty automatic processor. |
| test_Clinical_Medicine_172 | figure | Model: dilated left ventricle. Screenshot: a concentrically hypertrophied left ventricle with a very thick wall and a small, non-dilated cavity. |
| test_Design_168 | figure | Model: no princess seam is visible, but a flat-fell seam is. Screenshot: curved princess seams run from the armhole over the bust down the bodice of the lace dress, with no visible flat-fell topstitching. |
| test_Design_56 | figure | Model: 3 plants, pendant light closer to left, no plant left of fireplace; image: 4 plants (palm at left, flowers on mantel, bowl of greenery on the hearth left of the firebox, orange flowers on right side table), the white pendant hangs right of centre, and the hearth bowl sits directly left of the fireplace. |
| test_Diagnostics_and_Laboratory_Medicine_78 | text | Model: considers only options A, B, C, D, E, G, I, J; screenshot: ten options including F and H in the right column. |
| test_Diagnostics_and_Laboratory_Medicine_93 | figure | Model: ring-enhancing lesion in the left temporal lobe; image: a solid, homogeneously and intensely enhancing midline mass at the foramen of Monro/lateral ventricles with ventricular dilatation. |
| test_Electronics_137 | figure | Model: elements of 600, 3100, 3300 and 1200 Ohm (all real), with the source at node 1. Screenshot: 60 Ohm, j20 Ohm, -j30 Ohm, j30 Ohm, -j20 Ohm and 60 Ohm, plus a 60 Ohm resistor across the top from V1 to V3, and the 3+j4 A source feeding node V2. |
| test_Electronics_72 | figure | Model: AND, AND, then NOT gate; screenshot: three cascaded 2-input NAND gates (X=(AB)', Y=(XC)', F=(YD)'). |
| test_Geography_301 | figure | Model: point lies between 30-40° N and between 90-105° W; screenshot: horizontal arrow follows the line labelled 30° and vertical arrow follows the meridian labelled 90°, meeting at 30° N, 90° W. |
| test_Marketing_108 | figure | Model: shaded region from 3 to 5; figure: shaded region spans from 2.5 to 5.5 (width 3) under height 1/10. |
| test_Math_16 | figure | The decisive step depends on a false claim about the figure. The model treats the shaded region as the sector minus 'the triangle formed within that sector' (a segment) and invents an 'isosceles right triangle' that is not drawn. With the shading read correctly, its own sector computation (2pi) already matches E. The later arbitrary pick of G is downstream of this misreading. |
| test_Pharmacy_210 | figure | Model: position a is a tetrahedral carbon bearing two benzene rings, O and an Al-H group. Screenshot: a, b and c are all ring carbons of fused aromatic naphthalene rings; Al is bonded only to the two O atoms, OR and H. |
| test_Pharmacy_414 | figure | Model: the 24.1% and 52.4% isotopes have masses 207.976 and 208.980 amu; screenshot: 24.1% is 82p+/124n0 (mass number 206) and 52.4% is 82p+/126n0 (mass number 208). |
| test_Physics_161 | figure | Model: diagram A shows lines radiating outward from the inner sphere and ending on the shell. Screenshot: diagram A's arrows all point inward, and the lines continue outside the shell. Diagram C, which is option D, shows lines radiating outward both inside and outside the shell. |
| test_Psychology_233 | text | Model: the question is about the adolescent finding of no core group. Screenshot: the final sentences, in small cursive text, ask about a core that infects outsiders but not its own members. |
| test_Public_Health_295 | figure | Model: no-alcohol cases = 48, no-alcohol controls = 354. Screenshot: the No row shows 23(47.9) cases and 224(63.3) controls; 48 and 354 are the Total row. |
| validation_Agriculture_4 | figure | Model: roots are dry and brittle and nothing else is wrong with them. Screenshot: a washed bare-root seedling with healthy-looking fibrous roots whose main taproot curls into a closed loop at the bottom, as it does in a container. |
| validation_Architecture_and_Engineering_28 | figure | Model: flat roof with a cross on top. Screenshot: a building topped by one large central dome flanked by two smaller domes, with no cross (the drafting symbol for a mosque). |
| validation_Basic_Medical_Science_17 | figure | Model: D = the bilayer as a whole, E = cholesterol. Screenshot: E's leader line ends in the fatty-acid tail layer between the two rows of heads, which is the hydrophobic region. D points to a small black dot (a molecule embedded in the lower leaflet). A points to the phosphate heads, not a protein. |
| validation_Biology_1 | figure | Model: 170 is in the posterior compartment; figure: 170 points to the muscle mass lateral to the fibula, bounded by the anterior and posterior intermuscular septa (the lateral compartment), away from the posterior muscle mass. |
| validation_Manage_24 | figure | Model: 6 points on y = x. Screenshot: only the point at about (11, 11) lies on the dashed y = x line; the other 14 points are off it. |
| validation_Marketing_14 | figure | Model: 2 yellow sections; screenshot: 1 yellow section (left, just below the horizontal), with 4 red, 2 blue and 1 green. |
| validation_Math_26 | figure | Model: the shaded region is the area between f(x) and g(x). Screenshot: the area between the curves is white; the shading fills the rectangle [0,a]x[0,b] outside that lens (below f and above g). |
| validation_Mechanical_Engineering_12 | figure | Model: given view is a rectangle containing a smaller rectangle, and only a) shows the circle as a dashed line; screenshot: given view is a square with a single vertical line, and every option has the same dash-dot centerline; a) adds a solid line at the plate/cylinder junction, which should be absent for a tangent transition (as in c). |
| validation_Music_5 | figure | Model: a G♭-major key signature and an A♭ note. Screenshot: a treble clef with no key signature and an A with no flat sign. |
| validation_Pharmacy_11 | figure | Model: A has low peaks, C the highest peaks; screenshot: wave (A) has the tallest oscillation (about 75 px peak-to-trough vs about 50 px for B and 40 px for C); C only has the highest frequency. |
| validation_Psychology_6 | figure | Model: option D's curve (A) shows sharp increases followed by plateaus, like the fixed-ratio staircase. Screenshot: curve A is the steepest, steady straight line with no pauses, and its dashes are irregularly spaced. The model may also have described curve D instead of curve A, confusing the letter remapping. |
| validation_Public_Health_25 | figure | Model: cell B = without disease and tested negative; table: B = Positive row x Group without disease (false positives), D = Negative row x Group without disease (true negatives). |

## How this was made

- `src/`: the model's responses and the notebook's self-judge labels, recovered from commit c7e5858 (`mmmu_pro_out/raw_results.json`, `diagnosed_wrong.json`) and the notebook itself.
- `build_cases.py`: the screenshot as the model saw it (Qwen2.5-VL resizing), the original figure(s) from MMMU-Pro standard (10 options) as reference, and the cases in batches of 16 (`audit/cases/`).
- First pass: one Claude subagent per batch, following `audit/INSTRUCTIONS.md` (adapted from the Qwen3.5-9B audit, `../qwen35_9b_cot_diversity/audit_card/`), writing `audit/results/`. `audit/assemble.py` checks ids, the schema and that quoted passages occur in the case's own trace -> `audit/labels.json`.
- `build_verify.py`: all perception and ambiguous / label-questionable calls plus 25 random controls -> `audit/verify_cases/`; second pass per `audit/VERIFY_INSTRUCTIONS.md` -> `audit/verify_results/`.
- `report.py`: this file and `audit/final_labels.json`.
