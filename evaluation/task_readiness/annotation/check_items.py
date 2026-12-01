#!/usr/bin/env python3
"""Check the published annotation items against the merged labels. Standard library only.

  check_items.py [--dir analysis/results/task_readiness]

For every stage (photo, asset, pair, guess, range):
  - the item ids of items/<stage>_items.jsonl and of <stage>_merged.json are the same, each once;
  - what an item shows agrees with the label key: input id, category, asset (render_key), parts asked (asset), the asked
    part and its legend entry (range), the two assets and the task (pair), labelling round, re-asked item;
  - the annotators in `labelled_in` are those with an answer in the labels, and the adjudicator is there exactly for the
    adjudicated items;
  - one rendering folder per asset;
and over all stages:
  - every image an item names exists under media/, and every file under media/ is named by an item;
  - PHOTO_ATTRIBUTION.csv has one row per photograph.
Prints the counts; exits with status 1 on any mismatch.
"""
import argparse
import collections
import csv
import json
import os
import sys

STAGES = ("photo", "asset", "pair", "guess", "range")
ANNOTATOR_PACKAGES = {
    "photo": {"photo-01"},
    "asset": {"asset-01", "asset-02"},
    "pair": {"pair-01", "pair-02"},
    "guess": {"guess-01"},
    "range": {"range-01", "range-02"},
}
ADJUDICATION_PACKAGES = {
    "photo": {"photo-adj-01"},
    "asset": {"asset-adj-01", "asset-adj-02", "asset-adj-03"},
    "pair": {"pair-adj-01", "pair-adj-02"},
    "guess": set(),
    "range": {"range-adj-01"},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="analysis/results/task_readiness")
    a = ap.parse_args()
    d = a.dir
    problems = []

    def bad(msg):
        problems.append(msg)

    inputs = {x["input_id"]: x for x in json.load(open(os.path.join(d, "inputs.json"), encoding="utf-8"))["inputs"]}
    referenced = set()
    folder_of_key = collections.defaultdict(set)
    key_of_folder = collections.defaultdict(set)

    def image(path, it, what):
        if path is None:
            return
        referenced.add(path)
        if not os.path.isfile(os.path.join(d, path)):
            bad("%s: %s %s missing" % (it["id"], what, path))

    def rendering(r, it, render_key):
        image(r["rest"], it, "rest")
        image(r["moved"], it, "moved")
        folder = os.path.dirname(r["rest"])
        if r["moved"] is not None and os.path.dirname(r["moved"]) != folder:
            bad("%s: rest and moved in different folders" % it["id"])
        if (r["moved"] is None) != (len(r["legend"]) == 0):
            bad("%s: moved rendering without movable parts or the reverse" % it["id"])
        folder_of_key[render_key].add(folder)
        key_of_folder[folder].add(render_key)

    counts = {}
    for st in STAGES:
        merged = json.load(open(os.path.join(d, "%s_merged.json" % st), encoding="utf-8"))
        labels = merged["items"]
        items = [json.loads(l) for l in open(os.path.join(d, "items", "%s_items.jsonl" % st), encoding="utf-8")]
        ids = [it["id"] for it in items]
        if len(ids) != len(set(ids)):
            bad("%s: duplicate item ids" % st)
        for i in sorted(set(labels) - set(ids)):
            bad("%s: %s has labels but no item" % (st, i))
        for i in sorted(set(ids) - set(labels)):
            bad("%s: %s is not in %s_merged.json" % (st, i, st))
        by_package = collections.Counter()
        for it in items:
            if it["id"] not in labels:
                continue
            lab = labels[it["id"]]
            key = lab["key"]
            if it["input_id"] != key["input_id"] or it["input_id"] not in inputs:
                bad("%s: input id" % it["id"])
                continue
            if it["target_noun"] != inputs[it["input_id"]]["target_noun"]:
                bad("%s: category" % it["id"])
            if it["photo"] != "media/photos/%s.jpg" % it["input_id"]:
                bad("%s: photo path" % it["id"])
            image(it["photo"], it, "photo")
            if st == "photo" and it["id"] != it["input_id"]:
                bad("%s: photo item id is not the input id" % it["id"])
            if st in ("asset", "guess", "range"):
                if it["render_key"] != key["render_key"]:
                    bad("%s: render_key" % it["id"])
                rendering(it, it, it["render_key"])
            if st == "asset":
                if [(c["k"], c["part"]) for c in it["checks"]] != [(c["k"], c["key"]) for c in key["checks"]]:
                    bad("%s: parts asked" % it["id"])
                if [e["type"] for e in it["legend"]] != [e["type"] for e in key["legend"]]:
                    bad("%s: legend" % it["id"])
                if it["round"] != key["package_id"] or it.get("anchor_of") != key.get("anchor_of"):
                    bad("%s: round or re-asked item" % it["id"])
            if st == "range":
                li = key["legend_index"]
                if it["part"] != key["check_key"] or it["legend_index"] != li or it["round"] != key["package_id"]:
                    bad("%s: asked part or round" % it["id"])
                elif it["legend"][li] != {"colour": it["colour"], "type": it["type"]}:
                    bad("%s: colour or joint type of the asked part" % it["id"])
                image(it["motion"], it, "motion")
                if not it["motion_segment"].startswith("part "):
                    bad("%s: motion segment" % it["id"])
            if st == "pair":
                ip = key["instruction_part"]
                if it["pair_source"] != key["pair_source"] or it["task"] != (ip["phrase"] if ip else None):
                    bad("%s: pair source or task" % it["id"])
                for ab in ("a", "b"):
                    if (it[ab]["condition"], it[ab]["render_key"]) != (key[ab]["condition"], key[ab]["render_key"]):
                        bad("%s: asset %s" % (it["id"], ab))
                    rendering(it[ab], it, it[ab]["render_key"])
            labelled_by = set()
            for e in it["labelled_in"]:
                by_package[e["package"]] += 1
                labelled_by.add(e["annotator"])
                if e["annotator"] == "adjudicator":
                    if e["package"] not in ADJUDICATION_PACKAGES[st]:
                        bad("%s: package %s" % (it["id"], e["package"]))
                elif e["package"] not in ANNOTATOR_PACKAGES[st] or e["annotator"] not in merged["annotators"]:
                    bad("%s: package %s or annotator %s" % (it["id"], e["package"], e["annotator"]))
                if st == "pair" and sorted((e["left"], e["right"])) != ["a", "b"]:
                    bad("%s: left and right" % it["id"])
            for ann in merged["annotators"]:
                if (lab.get(ann) is not None) != (ann in labelled_by):
                    bad("%s: answer of %s and labelled_in disagree" % (it["id"], ann))
            if ("adjudicator" in labelled_by) != (lab["status"] == "adjudicated"):
                bad("%s: adjudicator and status %s" % (it["id"], lab["status"]))
        counts[st] = (len(items), dict(sorted(by_package.items())))

    for k, v in folder_of_key.items():
        if len(v) != 1:
            bad("render_key %s in %d folders" % (k, len(v)))
    for k, v in key_of_folder.items():
        if len(v) != 1:
            bad("folder %s holds %d assets" % (k, len(v)))

    on_disk = set()
    for root, _, files in os.walk(os.path.join(d, "media")):
        for f in files:
            on_disk.add(os.path.relpath(os.path.join(root, f), d).replace(os.sep, "/"))
    for p in sorted(on_disk - referenced):
        bad("%s is not named by any item" % p)

    photos = {p for p in on_disk if p.startswith("media/photos/")}
    rows = list(csv.DictReader(open(os.path.join(d, "PHOTO_ATTRIBUTION.csv"), encoding="utf-8", newline="")))
    credited = ["media/photos/%s.jpg" % r["input_id"] for r in rows]
    if len(credited) != len(set(credited)) or set(credited) != photos:
        bad("PHOTO_ATTRIBUTION.csv: %d rows for %d photographs" % (len(rows), len(photos)))

    for st in STAGES:
        n, by_package = counts[st]
        print(
            "%-6s %5d items; labelled per package: %s" % (st, n, ", ".join("%s %d" % kv for kv in by_package.items()))
        )
    kinds = collections.Counter(p.split("/")[1] for p in on_disk)
    print("media: %s; %d assets with a rendering folder" % (dict(sorted(kinds.items())), len(key_of_folder)))
    print("PHOTO_ATTRIBUTION.csv: %d rows" % len(rows))
    for p in problems[:50]:
        print("MISMATCH", p)
    print("%d mismatches" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
