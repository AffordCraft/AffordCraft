"""Reworded part instructions of the structure comparison: the vocabulary check and the input list (CPU, reads only).

Rewordings (data/inputs/structure_rewordings.json): for each main-part key '<class>:<motion>' three phrasings of the part
phrase; an object gets template int(sha256(REWORDING_SALT + cid), 16) % 3 within its key, REWORDING_SALT being a fixed
salt of the assignment. The reworded instruction is the object's part instruction with only the phrase after "so that a
robot can" replaced.
Modes
  check: every reworded instruction must name nothing task verification can read, and the original part instructions
    must all be read (positive control). Checks on the reworded task clause (text after "so that a robot can" up to the
    first period):
      1. affordcraft.mechanism.requirement(instruction, vocab) is None (vocab = vocabulary(catalog));
      2. word level: no token, raw or with the plural 's' stripped as words() does, is in V = library moving-part
         vocabulary, synonym keys and values, revolute and prismatic words, hinge/slider, and the content words of
         GENERIC (the function words the, a, an, of, its, and, or, with, to are allowed);
      3. stem level: no token whose stem (-ing, -ed, -es, -s, -d removed, doubled final consonant undone) is in V;
      4. listed for review only: tokens sharing a prefix of >= 4 letters with a word of V, or containing one (>= 4
         letters).
    Positive control: requirement() of every original part instruction is not None, with the main part's class among its
    part words. Also listed: categories whose catalog name contains a word of V (the category noun lies outside the task
    clause; task verification never reads it, the model does). The rows of structure_rewordings.json are the rows of this
    check without its check fields (requirement, word_hits, stem_hits).
  inputs: every part-naming input of render_objects.py (inputs_part.json) with the reworded instruction; image,
    target_noun, heldout_exclude and every other field unchanged, input_id 'reworded_' + cid. Refuses when an input
    differs from the object list (instruction, target_noun, heldout_exclude) or a reworded instruction differs from the
    object's row in the rewordings file.
usage: make_reworded_inputs.py check --objects O --rewordings R (--catalog C | --vocab-json V) --out check.json
       make_reworded_inputs.py inputs --objects O --rewordings R --part-inputs inputs_part.json --out inputs_reworded.json
"""

import argparse, collections, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordcraft import mechanism as M  # noqa: E402

REWORDING_SALT = "S7:"  # fixed salt of the template assignment
INPUT_PREFIX = "reworded_"
PART_INPUT_PREFIX = "object_"
FUNCTION = {"the", "a", "an", "of", "its", "and", "or", "with", "to"}


def pick(cid):
    return int(hashlib.sha256((REWORDING_SALT + cid).encode()).hexdigest(), 16) % 3


def toks(text):
    return "".join(c if c.isalpha() else " " for c in text.lower()).split()


def plural(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def stems(w):
    out = {w}
    for suf in ("ing", "ed", "es", "s", "d"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            s = w[: -len(suf)]
            out.add(s)
            if len(s) >= 2 and s[-1] == s[-2]:
                out.add(s[:-1])
            out.add(s + "e")
    return out


def clause(instr):
    return instr.split(M.TASK_CLAUSE, 1)[1].split(".")[0].strip()


def check(O, T, vocab, vsrc="", sha=None):
    """The vocabulary check of the reworded instructions (see the module docstring); returns the result dict."""
    sha = sha or {}
    V = (
        set(vocab)
        | set(M.SYNONYMS)
        | set(M.SYNONYMS.values())
        | set(M.REVOLUTE_WORDS)
        | set(M.PRISMATIC_WORDS)
        | set(M.MOVING_SEMANTICS)
        | (set(M.GENERIC) - FUNCTION)
    )
    rows = []
    bad = []
    review = collections.defaultdict(set)
    ctrl = collections.Counter()
    ctrl_bad = []
    for o in O:
        cid = o["cid"]
        key = f"{o['main_part']['part_class']}:{o['main_part']['motion']}"
        t = T["templates"][key]
        j = pick(cid)
        phrase = t["phrases"][j]
        original = o["instruction_part"]
        reworded = T["instruction"].format(category=o["category"], phrase=phrase)
        if original != T["instruction"].format(category=o["category"], phrase=t["original_phrase"]):
            ctrl_bad.append((cid, "original instruction is not the original template"))
        r3 = M.requirement(original, vocab)
        if r3 is None or o["main_part"]["part_class"] not in r3["part_words"]:
            ctrl_bad.append((cid, "original instruction not read", r3))
        else:
            ctrl[o["main_part"]["part_class"]] += 1
        req = M.requirement(reworded, vocab)
        tk = toks(clause(reworded))
        hits = sorted({w for w in tk if w in V or plural(w) in V})
        stem_hits = sorted({w for w in tk if stems(w) & V and w not in hits})
        for w in tk:
            for v in V:
                if len(v) >= 4 and len(w) >= 4 and w != v and (w[:4] == v[:4] or v in w):
                    review[w].add(v)
        row = dict(
            cid=cid,
            category=o["category"],
            key=key,
            template=j,
            phrase=phrase,
            instruction=reworded,
            original_phrase=t["original_phrase"],
            requirement=req,
            word_hits=hits,
            stem_hits=stem_hits,
        )
        rows.append(row)
        if req is not None or hits or stem_hits:
            bad.append(row)
    per = collections.Counter((r["key"], r["template"]) for r in rows)
    cat_words = {
        c: sorted(set(toks(c)) & V | {v for v in V if len(v) >= 4 and v in c.lower()})
        for c in sorted({o["category"] for o in O})
    }
    return dict(
        vocab_source=vsrc,
        vocab_size=len(vocab),
        checked_words=len(V),
        objects=len(rows),
        reworded_requirement_none=sum(r["requirement"] is None for r in rows),
        reworded_word_hits=sum(bool(r["word_hits"]) for r in rows),
        reworded_stem_hits=sum(bool(r["stem_hits"]) for r in rows),
        failures=bad,
        passed=not bad and not ctrl_bad,
        positive_control=dict(read=sum(ctrl.values()), by_class=dict(ctrl), failures=ctrl_bad),
        per_template={
            f"{k} #{j}": dict(phrase=T["templates"][k]["phrases"][j], objects=n) for (k, j), n in sorted(per.items())
        },
        per_key=dict(collections.Counter(r["key"] for r in rows)),
        review_only=dict(sorted((w, sorted(v)) for w, v in review.items())),
        category_names_with_rule_words={c: w for c, w in cat_words.items() if w},
        rewordings_sha256=sha.get("rewordings"),
        objects_sha256=sha.get("objects"),
        mechanism_sha256=hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest(),
        rows=rows,
    )


def make_inputs(O, T, rows, expected=565):
    """The reworded inputs, one per part-naming input, in object order."""
    by = {r["input_id"]: r for r in rows}
    assert len(by) == len(rows) == len(O) == expected, (len(by), len(rows), len(O))
    listed = {x["cid"]: x for x in T.get("rows", [])}
    out = []
    for o in O:
        cid = o["cid"]
        r = by[PART_INPUT_PREFIX + cid]
        key = f"{o['main_part']['part_class']}:{o['main_part']['motion']}"
        t = T["templates"][key]
        j = pick(cid)
        assert (
            r["instruction"]
            == o["instruction_part"]
            == T["instruction"].format(category=o["category"], phrase=t["original_phrase"])
        ), cid
        assert r.get("target_noun") == o["category"], cid
        assert sorted(map(str, r.get("heldout_exclude", []))) == sorted(map(str, o["heldout_exclude"])), cid
        new = json.loads(json.dumps(r))
        new["input_id"] = INPUT_PREFIX + cid
        new["instruction"] = T["instruction"].format(category=o["category"], phrase=t["phrases"][j])
        assert set(new) == set(r) and all(new[k] == r[k] for k in r if k not in ("input_id", "instruction")), cid
        if cid in listed:
            assert (listed[cid]["template"], listed[cid]["instruction"]) == (j, new["instruction"]), cid
        out.append(new)
    return out


def main():
    A = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = A.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("check")
    c.add_argument("--objects", required=True)
    c.add_argument("--rewordings", required=True)
    c.add_argument("--catalog")
    c.add_argument("--vocab-json", help='{"vocab": [...]}: the vocabulary instead of the catalog')
    c.add_argument("--out", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--objects", required=True)
    i.add_argument("--rewordings", required=True)
    i.add_argument("--part-inputs", required=True, help="inputs_part.json of render_objects.py")
    i.add_argument("--out", required=True)
    a = A.parse_args()
    O = json.load(open(a.objects))["objects"]
    T = json.load(open(a.rewordings))
    if a.mode == "check":
        if a.catalog:
            entries = json.load(open(a.catalog))["entries"]
            vocab = M.vocabulary(entries)
            vsrc = "vocabulary(catalog) " + hashlib.sha256(Path(a.catalog).read_bytes()).hexdigest()
        elif a.vocab_json:
            vocab = set(json.load(open(a.vocab_json))["vocab"])
            vsrc = "vocab json " + hashlib.sha256(Path(a.vocab_json).read_bytes()).hexdigest()
        else:
            A.error("check needs --catalog or --vocab-json")
        sha = {
            k: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for k, p in (("rewordings", a.rewordings), ("objects", a.objects))
        }
        res = check(O, T, vocab, vsrc, sha)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "failures")}, indent=1, default=str))
        bad = res["failures"]
        print(
            "FAILURES",
            len(bad),
            [(r["cid"], r["phrase"], r["requirement"], r["word_hits"], r["stem_hits"]) for r in bad[:10]],
        )
        return
    rows = json.load(open(a.part_inputs))
    rows = rows["inputs"] if isinstance(rows, dict) else rows
    out = make_inputs(O, T, rows)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(inputs=out), indent=1))
    print(json.dumps(dict(inputs=len(out), sha256=hashlib.sha256(p.read_bytes()).hexdigest()), indent=1))


if __name__ == "__main__":
    main()
