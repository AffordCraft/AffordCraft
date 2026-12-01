# analysis/results/task_readiness/ -- human labels of task readiness

The annotation set (the 200-input subset and every asset delivered for it) and the merged human labels, read by
`evaluation/task_readiness/annotation/score.py` (formats and commands in its `README.md`), the per-input readiness of
Table 1, and every annotation item with the images shown to the annotators (`items/README.md`).

| File | Content |
|---|---|
| `inputs.json` | the 2,000 inputs: `input_id`, `target_noun`, `subset200`, `pi118` (one of the 118 part-specified inputs), `instruction` |
| `subset200_ids.txt` | the 200 input ids of the subset |
| `deliveries.jsonl` | one row per accepted asset of every labelled method and condition: `method`, `track`, `input_id`, `render_key`, `instruction_part`, `up_rule_sha256` (PAct, TRELLIS.2, PartCrafter) |
| `g_pairs.jsonl` | the pairwise comparisons: `pair_source`, `input_id`, `a`, `b` (`condition`, `render_key`), `instruction_part` |
| `photo_merged.json`, `asset_merged.json`, `range_merged.json`, `pair_merged.json`, `guess_merged.json` | merged labels per stage and item: `key` (what was shown), the answers of `annotator_1` to `annotator_3`, `pair`, `final`, `status` |
| `default_reading.json` | the category default reading: `categories.<target noun>.options` |
| `parts_without_motion.jsonl` | the three labelled parts without a measured motion: `input_id`, `render_key`, `check_key` |
| `per_input.jsonl` | `score.py per-input`: per method and input of the subset `accepted`, `task_correct`, `task_ready` (read by `analysis/tables/tables_main.py`) |
| `items/` | per stage one line per item (`photo_items.jsonl`, `asset_items.jsonl`, `pair_items.jsonl`, `guess_items.jsonl`, `range_items.jsonl`): what the annotation page showed, the image files, the package copies in which it was labelled; `README.md`, `examples.md` |
| `media/` | the images shown to the annotators: `photos/` (200), `renders/` (1,574 renderings of 1,060 assets), `motion/` (225 animations of the measured motion) |
| `PHOTO_ATTRIBUTION.csv` | per photograph: `input_id`, `open_images_id`, `split`, `License` (CC BY 2.0), `OriginalLandingURL` (the source page, with the author and the title) |

`per_input.jsonl`, from the repository root:

```bash
T=analysis/results/task_readiness
python evaluation/task_readiness/annotation/score.py per-input --master $T --photo $T/photo_merged.json \
    --asset $T/asset_merged.json --range $T/range_merged.json --actuation analysis/results/actuation/table1_actuation.jsonl \
    --no-gif $T/parts_without_motion.jsonl --no-gif-as-insufficient --out $T/per_input.jsonl
```
