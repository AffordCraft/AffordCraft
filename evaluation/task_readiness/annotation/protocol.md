# Annotation protocol

The human labels of task readiness cover the 200-input subset and every asset delivered for it. Three annotators who are
not authors (`annotator_1`, `annotator_2`, `annotator_3`) label each item, two of them independently; a separate
`adjudicator` resolves disagreements. Items reach the annotators in packages of an offline web page, one package per
labelling round and annotator with the items in a random order of its own, and the answers come back as the page's own
export. The page never shows which method delivered an asset and never shows a category default reading. The page
presented the questions and category names in the annotators' native language; this protocol and the published items
give them in English. Every item, with the photograph, renderings and measured motion shown for it, is in
`analysis/results/task_readiness/items/` (images in `analysis/results/task_readiness/media/`); the page itself is not
part of this repository. Stored answer values are given in brackets; the file format is in `README.md`.

## Rules for the annotators

- Work independently: no discussion with the other annotators, no look-ups, no AI or other automatic tools.
- Answer every question, also when unsure, and write a note.
- Judge only what is asked; surface detail, colour and mesh resolution are not judged.
- The same photograph appears with several assets; each item is judged on its own.
- Questions about the instructions go into the notes, not to the authors.

## Order

1. Photographs, before any asset is shown.
2. Assets.
3. Pairwise comparison.
4. Source guess.
5. Range, once the actuation test has recorded the measured motion.

Adjudication follows each stage.

## Stage 1: photographs

Item: one photograph and one category. Only the photograph is judged.

1. Target: visible and of this category (`ok`); visible but clearly not of this category (`wrong`); not visible, too
   small or cannot tell (`unclear`). With several objects of the category, the largest and most complete one counts. The
   last two answers skip the next two questions (`na`).
2. The part a robot must move relative to the rest of the object to use it for its usual purpose, as seen in the
   photograph: door, drawer, lid (or flap), screen (on a hinge), sash, button, knob (or dial), wheel, handle (or lever),
   other (with the part's name), or none (the object is used by picking it up, pushing or placing it whole). With
   several kinds of movable parts, the most visible and most used one; the others go into the note.
3. How that part moves: revolute (turns about an axis), prismatic (slides along a line or is pressed), none (filled in
   when the part is none), cannot tell whether it turns or slides (`unsure`).

## Stage 2: assets

Item: the photograph and one accepted asset rendered from four views. Grey parts are fixed; each movable part has its
own colour (colours repeat when there are many parts). A legend under the rendering lists every colour, its joint type
(revolute or prismatic) and the keyboard key that selects it. The rendering alternates between the rest pose and every
movable part driven to one end of its range ("at the limit"); the annotator can also switch by hand. An all-grey asset
has no movable part.

1. Category: is the asset the same kind of thing as the target in the photograph? Style and proportions may differ:
   another cabinet still counts, a table in place of a cabinet does not (`yes`, `no`, `unsure`). `no` skips the rest.
2. Which coloured part is the [part]? Up to three parts are asked per item: the part labelled in the photograph, the
   part a part-specified instruction names, and the parts of the category's default reading, each asked once; an item
   without such a part asks only questions 1 and 4. The answer is the part's colour (`L<i>`: entry i of the legend);
   `none` when the part is grey (fixed), absent, or only the whole object moves; `unsure` when the colours cannot be
   told apart or it cannot be seen which part it is. When there are several copies (several doors, a row of buttons),
   any one of them. On an all-grey asset the page fills in `none`. The joint type of the chosen part is read from the
   legend; for an external asset the chosen colour also names the joint the actuation test scores.
3. Does the chosen part move plausibly? In the "at the limit" view: do the position of the axis and the direction of
   opening match the object in the photograph (a door turns about a vertical axis at its edge, a drawer pulls out to the
   front, a flip lid turns about its back edge)? A wrong axis, a part that sinks inward or passes through other parts is
   not plausible. Only the way it moves is judged, not how far (`yes`, `no`, `unsure`). Skipped when question 2 is
   `none` or `unsure` (`skip`); a part given the same colour as an earlier part of the item takes over that part's
   answer unless the annotator changes it.
4. Structure: number and arrangement of the movable parts against the photograph: the same (two doors for two doors,
   three drawers for three drawers; `same`), one or two more or fewer in a similar arrangement (`similar`), clearly
   different (`different`), neither the object nor the asset has movable parts (`na`).

## Stage 3: pairwise comparison

Shown where two conditions both pass on an input but deliver different entries. Item: the photograph and the task on the
left (in the comparisons of runs with part-specified instructions the instruction's task, otherwise "the usual use of
the object in the photograph"), the two assets on the right in random order, A on the left and B on the right, source
hidden, rendered as in stage 2. Question: which asset fits the photograph and the task better, judged in this order:
the category; whether the part the task moves is there and moves the right way; the number and arrangement of movable
parts; whether the task can be done. Answers: A or B when it is clearly better (stored as the condition of that asset),
both right and neither better (`both`), both wrong (`neither`).

## Stage 4: source guess

Checks how well the source is hidden; the answers change no other label. Item: a photograph and an asset the annotator
judged in stage 2 (50 assets sampled for both annotators). Question, by first impression: was the asset taken from an
existing model library (a hand-built 3D model; `library`) or generated from the photograph by a program (`generated`)?
`unsure` instead of a forced guess. The asset packages are not consulted again.

## Stage 5: range

Asked for every labelled part whose category, part and joint type are right. Item: the photograph, the part (its colour
and joint type as in the legend) and, by default, the measured motion: an animation recorded in the physics simulation
while the actuation test drives the movable parts one after another to both ends of their range. The part being moved is
cyan, the top-left corner names the frame (`part 1`, `part 1: limit 1`, ...), and the item names the segment to watch.
The rest pose and the "at the limit" rendering can be shown for comparison, but the answer follows the measured motion
only, not the joint limits. Question: does the part move far enough for the task?

- sufficient (`yes`): a door opens far enough to reach in, a drawer comes out more than halfway, a lid lifts far enough
  to put something in, a button presses down, a wheel turns;
- insufficient (`no`): it moves only a little, sticks, springs back halfway, or locks against another part;
- cannot tell (`unsure`): the part cannot be seen in the animation.

A part whose joint limits span less than 0.5 deg or 0.5 mm shows no measured motion; it is not shown and counts as an
insufficient range (three buttons in the paper's data; `score.py ready --no-gif ... --no-gif-as-insufficient`).

## Adjudication

The adjudicator receives only the items on which the two annotators differ, sees both answers above each question with
the differing ones highlighted, and chooses the final answer by the same instructions; it may equal either answer or
neither. Where the structure question leaves open whether a small part counts as movable (caps, buttons, wheels, lids),
the adjudicator fixes one reading at the first such item, writes it in that item's note and applies it to every later
item. Items both annotators answered alike keep their answer. Agreement is reported before adjudication
(`score.py agreement`).

## Re-asked items

Assets labelled in a second round are mixed with repeats of 10 % of the first-round items, drawn at random; an item is
repeated at most once, and the page does not mark repeats. A repeated item is compared with the same annotator's earlier
answer (per question, and on task correctness); it is never adjudicated and never used as a label.

## Readings

Which part an input needs:

- photo: the adjudicated photograph label (target visible and of the category, the part, its motion); the reading of
  Table 1 and of the task-readiness table;
- instruction: the part a part-specified instruction names, for the inputs that have one;
- default: one default reading per category, written before any label existed and never shown to the annotators; a
  second criterion only.

Under a reading, an asset is task-correct when its category is right and, if the reading needs a part, the annotators
found a coloured part for it whose joint type is one the reading accepts (a photograph whose motion is `unsure` accepts
either type). Ready adds a sufficient range and the actuation test (`score.py`, module docstring).
