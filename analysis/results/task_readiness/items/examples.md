# Examples of annotation items

Two items per stage with the images the annotators saw, the questions and the answers. The questions in full are in
`evaluation/task_readiness/annotation/protocol.md`; the answers of every item are in `../<stage>_merged.json` under the
same item id. Images are linked from `../media/`.

## Stage 1: photographs

### `openimages_001bdfc9d80eead2` (category StorageFurniture)

![photograph](../media/photos/openimages_001bdfc9d80eead2.jpg)

Questions: is the target visible and of this category; which part must a robot move to use the object; how does
that part move.

| | target | part | motion |
|---|---|---|---|
| annotator_1 | `ok` | `door` | `revolute` |
| annotator_2 | `ok` | `door` | `revolute` |
| final (agree) | `ok` | `door` | `revolute` |

### `openimages_02186ead21c0e55a` (category CoffeeMachine)

![photograph](../media/photos/openimages_02186ead21c0e55a.jpg)

Questions: is the target visible and of this category; which part must a robot move to use the object; how does
that part move.

| | target | part | motion |
|---|---|---|---|
| annotator_1 | `ok` | `handle` | `revolute` |
| annotator_2 | `ok` | `none` | `none` |
| final (adjudicated) | `ok` | `handle` | `revolute` |

## Stage 2: assets

### `a_1389b8995f42` (category WashingMachine, asset `lib:103490:4331d776`, round `asset-01`)

Photograph; rendering at rest; every movable part at one end of its range (the page alternates the two).

![photograph](../media/photos/openimages_c6d29ba9e0714789.jpg)

![rest](../media/renders/a0/a0bb5bbb944b42/rest.jpg)

![at the limit](../media/renders/a0/a0bb5bbb944b42/moved.jpg)

Legend: `L0` #E69F00 revolute; `L1` #56B4E9 prismatic; `L2` #009E73 prismatic; `L3` #D55E00 prismatic; `L4` #0072B2
prismatic.

Parts asked: `p1` lid; `p2` door.

Questions: same kind of thing as the photographed target; which coloured part is each asked part (`L<i>`: entry
i of the legend); does it move plausibly; number and arrangement of the movable parts.

| | category | part_p1 | motion_p1 | part_p2 | motion_p2 | structure |
|---|---|---|---|---|---|---|
| annotator_1 | `yes` | `L0` | `yes` | `none` | `skip` | `same` |
| annotator_3 | `yes` | `L0` | `yes` | `none` | `skip` | `similar` |
| final (agree) | `yes` | `L0` | `yes` | `none` | `skip` | `similar` |

### `a_02e2b685b727` (category Phone, asset `lib:103916:fc10f607`, round `asset-01`)

Photograph; rendering at rest; every movable part at one end of its range (the page alternates the two).

![photograph](../media/photos/openimages_023d647cfdaca6d1.jpg)

![rest](../media/renders/12/12fdb81e3493d6/rest.jpg)

![at the limit](../media/renders/12/12fdb81e3493d6/moved.jpg)

Legend: `L0` #E69F00 prismatic; `L1` #56B4E9 prismatic; `L2` #009E73 prismatic; `L3` #D55E00 prismatic.

Parts asked: `p1` button.

Questions: same kind of thing as the photographed target; which coloured part is each asked part (`L<i>`: entry
i of the legend); does it move plausibly; number and arrangement of the movable parts.

| | category | part_p1 | motion_p1 | structure |
|---|---|---|---|---|
| annotator_1 | `unsure` | `L0` | `yes` | `different` |
| annotator_3 | `yes` | `L3` | `yes` | `different` |
| final (adjudicated) | `yes` | `L3` | `yes` | `different` |

## Stage 3: pairwise comparison

### `g_03263c9ad4ee` (category StorageFurniture, module_study)

Task shown: the usual use of the object in the photograph (no part-specified task).

![photograph](../media/photos/openimages_05042cfa44abe4f6.jpg)

Asset `a`: `affordcraft-abl-full` (`lib:47088:f61a10a2`). Legend: `L0` #E69F00 revolute; `L1` #56B4E9 revolute; `L2`
#009E73 prismatic.

![a rest](../media/renders/82/82899c250fda92/rest.jpg)

![a at the limit](../media/renders/82/82899c250fda92/moved.jpg)

Asset `b`: `affordcraft-abl-no-selector` (`lib:46481:d0639252`). Legend: `L0` #E69F00 revolute; `L1` #56B4E9 revolute.

![b rest](../media/renders/f5/f58342f50a08ef/rest.jpg)

![b at the limit](../media/renders/f5/f58342f50a08ef/moved.jpg)

Sides: annotator_1 saw `b` on the left; annotator_2 saw `b` on the left.

Question: which asset fits the photograph and the task better (category; the part the task moves and how it
moves; number and arrangement of movable parts; whether the task can be done).

| | pref |
|---|---|
| annotator_1 | `affordcraft-abl-full (a)` |
| annotator_2 | `affordcraft-abl-full (a)` |
| final (agree) | `affordcraft-abl-full (a)` |

### `g_0f1a25937fbe` (category Cart, selection_study_part_specified_118_rtx5090)

Task shown: "roll it on its wheels".

![photograph](../media/photos/openimages_58ed56842aedd9c7.jpg)

Asset `a`: `affordcraft-part_specified_118-rtx5090-main-full` (`lib:101102:d5e77f61`). Legend: `L0` #E69F00 revolute.

![a rest](../media/renders/32/326f0e14274385/rest.jpg)

![a at the limit](../media/renders/32/326f0e14274385/moved.jpg)

Asset `b`: `affordcraft-part_specified_118-rtx5090-main-retrieval_order_verified` (`lib:100509:d5e77f61`). Legend: `L0`
#E69F00 revolute.

![b rest](../media/renders/77/77b126d0e10b7c/rest.jpg)

![b at the limit](../media/renders/77/77b126d0e10b7c/moved.jpg)

Sides: annotator_1 saw `b` on the left; annotator_3 saw `a` on the left; adjudicator saw `b` on the left.

Question: which asset fits the photograph and the task better (category; the part the task moves and how it
moves; number and arrangement of movable parts; whether the task can be done).

| | pref |
|---|---|
| annotator_1 | `both` |
| annotator_3 | `affordcraft-part_specified_118-rtx5090-main-retrieval_order_verified (b)` |
| final (adjudicated) | `both` |

## Stage 4: source guess

Source guesses are not adjudicated; `final` is set where the two annotators agree.

### `s_0433c931fbef` (category Table)

![photograph](../media/photos/openimages_3fbb97a48e7c2327.jpg)

![rest](../media/renders/0f/0f933bbd456449/rest.jpg)

![at the limit](../media/renders/0f/0f933bbd456449/moved.jpg)

Question: taken from an existing model library or generated from the photograph by a program?

| | guess |
|---|---|
| annotator_1 | `generated` |
| annotator_3 | `generated` |
| final (agree) | `generated` |

Source: generated (`gen:articulate-anything:openimages_3fbb97a48e7c2327`), delivered by `articulate-anything`.

### `s_089484fe2188` (category Cart)

![photograph](../media/photos/openimages_032779c7949fd4ab.jpg)

![rest](../media/renders/39/3906a5e86bbe19/rest.jpg)

![at the limit](../media/renders/39/3906a5e86bbe19/moved.jpg)

Question: taken from an existing model library or generated from the photograph by a program?

| | guess |
|---|---|
| annotator_1 | `generated` |
| annotator_3 | `unsure` |

Source: generated (`gen:physx-anything:openimages_032779c7949fd4ab`), delivered by `physx-anything`.

## Stage 5: range

### `r_028272a2d154` (category StorageFurniture, asset `lib:45271:7f700146`, round `range-02`)

Asked part: door, legend entry `L2` (#009E73, revolute), segment `part 1` of the measured motion.

![photograph](../media/photos/openimages_0c3acdb5c51c9dab.jpg)

![measured motion](../media/motion/4e969e5a7775.gif)

Rest pose and "at the limit", shown for comparison:

![rest](../media/renders/64/640d2dba61355c/rest.jpg)

![at the limit](../media/renders/64/640d2dba61355c/moved.jpg)

Legend: `L0` #E69F00 prismatic; `L1` #56B4E9 prismatic; `L2` #009E73 revolute; `L3` #D55E00 revolute; `L4` #0072B2
revolute; `L5` #CC79A7 revolute.

Question: does the part move far enough for the task (judged on the measured motion)?

| | range |
|---|---|
| annotator_1 | `yes` |
| annotator_3 | `yes` |
| final (agree) | `yes` |

### `r_0a611c817b80` (category StorageFurniture, asset `lib:47443:5eb47c77`, round `range-01`)

Asked part: door, legend entry `L0` (#E69F00, revolute), segment `part 2` of the measured motion.

![photograph](../media/photos/openimages_2b65dab8d38362f5.jpg)

![measured motion](../media/motion/9ba2b290726f.gif)

Rest pose and "at the limit", shown for comparison:

![rest](../media/renders/2d/2d6201dcca87e0/rest.jpg)

![at the limit](../media/renders/2d/2d6201dcca87e0/moved.jpg)

Legend: `L0` #E69F00 revolute; `L1` #56B4E9 revolute.

Question: does the part move far enough for the task (judged on the measured motion)?

| | range |
|---|---|
| annotator_1 | `no` |
| annotator_3 | `unsure` |
| final (adjudicated) | `unsure` |
