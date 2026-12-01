# analysis/results/task_readiness/items/ -- the annotation items and what the annotators saw

Every item of the human annotation of task readiness, with the photograph, renderings and measured motion shown for it.
The answers are in `../<stage>_merged.json` under the same item id; the questions and rules are in
`evaluation/task_readiness/annotation/protocol.md`; `examples.md` shows two items per stage. The annotation page
presented the questions and category names in the annotators' native language; this repository gives them in English:
categories as `target_noun` (`../inputs.json`), parts by the part keys of the labels. The page itself is not included.
Paths in the items files are relative to `analysis/results/task_readiness/`.

Check, from the repository root: `python evaluation/task_readiness/annotation/check_items.py` (every labelled item has
one item line, every image it names exists, every image is named by an item, the items agree with the label keys).

## Items

| Stage | File | Items | Labelled in (package: items; annotators) |
|---|---|---|---|
| photo | `photo_items.jsonl` | 200 | `photo-01` (annotator_1, annotator_2) |
| asset | `asset_items.jsonl` | 1,485 | `asset-01`: 1,344 (annotator_1, annotator_3); `asset-02`: 141, of them 135 re-asked items (annotator_1, annotator_3) |
| pair | `pair_items.jsonl` | 103 | `pair-01`: 61 (annotator_1, annotator_2); `pair-02`: 42 (annotator_1, annotator_3) |
| guess | `guess_items.jsonl` | 50 | `guess-01` (annotator_1, annotator_3) |
| range | `range_items.jsonl` | 325 | `range-01`: 260, `range-02`: 65 (annotator_1, annotator_3) |

The adjudicator labelled exactly the items with status `adjudicated`, in the packages `photo-adj-01` (100),
`asset-adj-01` (340), `asset-adj-02` (418), `asset-adj-03` (6), `pair-adj-01` (35), `pair-adj-02` (30) and
`range-adj-01` (54). Source guesses are not adjudicated.

One JSON line per item. Fields of every stage:

- `id`: the item id of the labels; `input_id`; `target_noun`: the category asked about; `photo`:
  `media/photos/<input_id>.jpg`.
- `labelled_in`: every package copy in which the item was labelled, `{package, annotator}`; for pairs also `left` and
  `right`, the asset (`a` or `b`) shown on each side in that copy. Every copy lists its items in its own random order.
  The adjudicator saw the same images with both annotators' answers above each question.

Renderings (asset, pair, guess, range):

- `render_key`: the asset, as in the labels and in `../deliveries.jsonl`.
- `rest`: the asset rendered from four views at rest. Grey parts are fixed; each movable part has its own colour.
- `moved`: the same views with every movable part at one end of its range ("at the limit"); null when the asset has no
  movable part. The page alternated `rest` and `moved`.
- `legend`: the legend under the rendering, one entry per coloured part: `colour` and joint `type` (`revolute`,
  `prismatic`). Entry i is the answer `L<i>`.

Per stage:

- asset: `checks`, the parts asked: `k` (the answers `part_<k>`, `motion_<k>`) and `part` (the part key); empty when no
  part was asked (then only the category and the structure were asked). `round`: the labelling round of the labels
  (`key.package_id`). `anchor_of`: on a re-asked item, the first-round item it repeats.
- pair: `pair_source`; `task`: the part-specified task shown with the item (`instruction_part.phrase` of the pair); null
  where the page showed "the usual use of the object in the photograph" as the task. `a`, `b`: `condition`,
  `render_key`, `rest`, `moved`, `legend` of the two assets; the answer `pref` names the condition of the preferred
  asset.
- range: `part` (the part key), `legend_index`, `colour`, `type`: the asked part and its legend entry; `motion`: the
  measured motion; `motion_segment`: the segment of the asked part in the animation (`part N`, the animation's own
  numbering); `rest`, `moved`, `legend`: the renderings, shown for comparison; `round`.

Re-asked items: the 135 items of `asset-02` with `anchor_of` repeat first-round items (`protocol.md`, "Re-asked items");
annotator_3 received 134 of them. 23 first-round items were also in annotator_3's copy of `asset-02` as ordinary items;
the labels keep annotator_3's first-round answers for them. One of the 23 is the first-round item of the re-asked item
with status `anchor_incomplete`, which annotator_3 did not receive as a re-asked item.

## Images

| Folder | Files | MB | Content |
|---|---|---|---|
| `media/photos/` | 200 | 16.1 | `<input_id>.jpg`: the photographs as the page showed them, JPEG copies of the input images, at most 1,024 pixels on the longer side |
| `media/renders/<xx>/<folder>/` | 1,574 | 55.7 | `rest.jpg`, `moved.jpg` (724 x 724 pixels); one folder per asset, 1,060 folders, grouped by the first two characters of the folder name |
| `media/motion/` | 225 | 89.4 | `<name>.gif`: measured motion (480 x 360 pixels, 6 to 14 frames) |

Measured motion: recorded in the physics simulation while the actuation test drives the movable parts one after another
to both ends of their range. The part being moved is cyan; the top-left corner names each frame (`rest`, `part N`,
`part N: limit 1`, `part N: limit 2`). Parts whose joint limits span less than 0.5 deg or 0.5 mm have no measured motion
and no range item (`../parts_without_motion.jsonl`).

Every image is the file the annotators received, byte for byte; none was re-rendered, resized or re-encoded for this
repository. No file carries metadata, so nothing was removed: every JPEG holds only the JFIF header (without thumbnail)
and the segments needed for decoding, every GIF only image data, graphic control extensions and the NETSCAPE2.0 loop
extension (checked by parsing every file).

## Licenses

- Photographs: each photograph is a third-party work from Open Images V7 under CC BY 2.0
  (`https://creativecommons.org/licenses/by/2.0/`). `../PHOTO_ATTRIBUTION.csv` gives, per photograph (`input_id`), its
  Open Images id and split (`open_images_id`, `split`), the license (`License`) and the source page
  (`OriginalLandingURL`); the author and the title of each photograph are given on that page and in the Open Images
  image metadata. The files here are JPEG copies at most 1,024 pixels on the longer side.
- Renderings and measured motion: ours, rendered from the library assets and from the assets the methods delivered; the
  meshes themselves are not redistributed.
- The repository license (`LICENSE`) covers our code and files, not the photographs.
