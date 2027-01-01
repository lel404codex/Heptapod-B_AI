"""Synthetic corpus builder for Heptapod-B_AI (Phase 3).

Builds paired (human phrase -> semantic blueprint -> logogram image) examples
for training / evaluation. Two tiers are produced:

  1. canonical - all 22 verified canonical phrases, rendered through the
     template renderer (exact canonical structure + slight style variation).
  2. synthetic - deterministic generated phrases + blueprints drawn from a
     small lexicon and ALL 25 codex rules, rendered through the generic
     renderer (seeded, reproducible).
  3. reference - the 16 Reference_Style images, kept as an UNVERIFIED tier
     (grammar authority remains the 22 canonicals only; flagged verified=False).

Every pair is quality-filtered before it is written: valid concept weights
(1..3), rule ids in 1..25, at least one concept, no duplicate phrases.

Output layout:
    Dataset/
        pairs.jsonl          one JSON record per line
        images/<id>.png      rendered logogram (lossless PNG)

Usage:
    python corpus_builder.py                 # default: 22 canonical + 120 synthetic @1024
    python corpus_builder.py --count 200 --size 1024
    python corpus_builder.py --canonical-only
"""
import os
import json
import random
import shutil
import argparse

import heptapod_renderer as hr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
REFERENCE_FILE = os.path.join(BASE_DIR, "reference_360.json")
REFERENCE_DIR = os.path.join(BASE_DIR, "Reference_Style")

# ---------------------------------------------------------------- lexicon
NOUNS = ["human", "time", "weapon", "language", "ship", "earth", "life", "water",
         "fire", "stone", "child", "friend", "world", "memory", "question", "answer",
         "message", "door", "light", "hand", "tree", "river", "mountain", "voice"]
VERBS = ["see", "learn", "give", "take", "write", "speak", "find", "choose", "help",
         "save", "build", "break", "remember", "forget", "follow", "leave", "open",
         "close", "wait", "arrive", "change", "solve", "offer", "reach"]
ADJECTIVES = ["big", "small", "new", "old", "dark", "bright", "long", "short", "heavy",
              "light", "cold", "warm", "true", "false", "beautiful", "strange", "silent"]
ADVERBS = ["slowly", "quickly", "quietly", "always", "never", "again", "alone", "then"]
NUMBERS = ["one", "two", "three", "five", "seven", "many"]


def _concept(word, weight=1, rules=None, role=""):
    return {"root_word": word, "weight": weight, "rule_ids": list(rules or []), "role": role}


def _pick_distinct_nouns(r, k):
    pool = list(NOUNS)
    out = []
    for _ in range(k):
        w = r.choice(pool)
        pool.remove(w)
        out.append(w)
    return out


# ---------------------------------------------------------------- templates
# Every builder returns (phrase, concepts). Covered rule ids: all 1..25.

def _svo(r, tense=False, negate=False, adjective=None, adverb=None,
         plurality=False, imperative=False, question=None):
    subj, obj = _pick_distinct_nouns(r, 2)
    verb = r.choice(VERBS)
    obj_rules = []
    obj_word = obj
    if adjective is not None:
        obj_rules.append(11)
        obj_word = adjective + " " + obj
    if adverb is not None and not tense:
        obj_rules.append(12)
        obj_word = obj_word + " " + adverb

    if imperative:
        # Command: verb-first, no subject, exclamation mark.
        phrase = f"{verb} {obj_word}!"
        return phrase, [_concept(verb, 2, [19]), _concept(obj, 1, obj_rules, "object")]

    subj_rules = []
    if plurality:
        subj_rules.append(3)
    concepts = [_concept(subj, 2, subj_rules, "subject")]
    verb_rules = []
    if tense:
        verb_rules.append(1)
    if negate:
        verb_rules.append(2)
    if question == "yesno":
        verb_rules.append(4)
    elif question == "wh":
        verb_rules.append(5)
    concepts.append(_concept(verb, 2, verb_rules))
    concepts.append(_concept(obj, 1, obj_rules, "object"))
    if tense and negate:
        verb_word = "will not " + verb
    elif tense:
        verb_word = "will " + verb
    elif negate:
        verb_word = "do not " + verb
    else:
        verb_word = verb
    phrase = f"{subj}{'s' if plurality else ''} {verb_word} {obj_word}"
    if question == "yesno":
        phrase = "is " + phrase + "?"
    elif question == "wh":
        phrase = "what " + phrase + "?"
    return phrase, concepts


def _possession(r):
    a, b = _pick_distinct_nouns(r, 2)
    phrase = f"{a}'s {b}"
    return phrase, [_concept(a, 1, [10], "subject"), _concept(b, 2, [10], "object")]


def _conditional(r):
    s, o, o2 = _pick_distinct_nouns(r, 3)
    v1, v2 = r.choice(VERBS), r.choice(VERBS)
    phrase = f"if {s} {v1} {o} then {o2} {v2}"
    concepts = [_concept(s, 2, [], "subject"), _concept(v1, 2, [6]),
                _concept(o, 1, [], "object"), _concept(o2, 1, [], "object"),
                _concept(v2, 1, [6])]
    return phrase, concepts


def _conjunction(r):
    a, b = _pick_distinct_nouns(r, 2)
    phrase = f"{a} and {b}"
    return phrase, [_concept(a, 1, [7]), _concept(b, 1, [7])]


def _disjunction(r):
    a, b = _pick_distinct_nouns(r, 2)
    phrase = f"{a} or {b}"
    return phrase, [_concept(a, 1, [8]), _concept(b, 1, [8])]


def _causal(r):
    s, o, o2 = _pick_distinct_nouns(r, 3)
    v1, v2 = r.choice(VERBS), r.choice(VERBS)
    phrase = f"{s} {v1} {o} because {o2} {v2}"
    concepts = [_concept(s, 2, [], "subject"), _concept(v1, 2, [9]),
                _concept(o, 1, [], "object"), _concept(o2, 1, [], "object"),
                _concept(v2, 1, [9])]
    return phrase, concepts


def _spatial(r):
    a, b = _pick_distinct_nouns(r, 2)
    phrase = f"{a} is in {b}"
    return phrase, [_concept(a, 1, [], "subject"), _concept(b, 1, [13], "object")]


def _motion(r):
    s, o = _pick_distinct_nouns(r, 2)
    phrase = f"{s} goes to {o}"
    return phrase, [_concept(s, 1, [], "subject"), _concept(o, 1, [14], "object")]


def _numbers(r):
    n = r.choice(NUMBERS)
    w = r.choice(NOUNS)
    phrase = f"{n} {w}"
    return phrase, [_concept(w, 1, [15])]


def _comparison(r):
    a, b = _pick_distinct_nouns(r, 2)
    phrase = f"{a} is bigger than {b}"
    return phrase, [_concept(a, 1, [16], "subject"), _concept(b, 1, [], "object")]


def _necessity(r):
    s, o = _pick_distinct_nouns(r, 2)
    v = r.choice(VERBS)
    phrase = f"{s} must {v} {o}"
    return phrase, [_concept(s, 1, [17], "subject"), _concept(v, 2, [17]),
                    _concept(o, 1, [], "object")]


def _possibility(r):
    s, o = _pick_distinct_nouns(r, 2)
    v = r.choice(VERBS)
    phrase = f"{s} might {v} {o}"
    return phrase, [_concept(s, 1, [18], "subject"), _concept(v, 2, [18]),
                    _concept(o, 1, [], "object")]


def _quotation(r):
    s = r.choice(NOUNS)
    phrase = f"{s} says hello"
    return phrase, [_concept(s, 1, [20], "subject"), _concept("say", 2, [20])]


def _reflexive(r):
    s = r.choice(NOUNS)
    v = r.choice(VERBS)
    phrase = f"{s} {v} itself"
    return phrase, [_concept(s, 1, [21], "subject"), _concept(v, 2, [21]),
                    _concept(s, 1, [21], "object")]


def _existential(r):
    w = r.choice(NOUNS)
    phrase = f"there is {w}"
    return phrase, [_concept(w, 2, [22])]


def _change(r):
    s, o = _pick_distinct_nouns(r, 2)
    phrase = f"{s} becomes {o}"
    return phrase, [_concept(s, 1, [23], "subject"), _concept(o, 1, [23], "object")]


def _uncertain(r):
    s, o = _pick_distinct_nouns(r, 2)
    v = r.choice(VERBS)
    phrase = f"maybe {s} {v} {o}"
    return phrase, [_concept(s, 1, [24], "subject"), _concept(v, 2, [24]),
                    _concept(o, 1, [], "object")]


def _focus(r):
    s, o = _pick_distinct_nouns(r, 2)
    v = r.choice(VERBS)
    phrase = f"{s} really {v} {o}"
    return phrase, [_concept(s, 1, [25], "subject"), _concept(v, 2, [25]),
                    _concept(o, 1, [], "object")]


TEMPLATES = [
    lambda r: _svo(r, tense=r.random() < 0.5),
    lambda r: _svo(r, negate=r.random() < 0.5, tense=r.random() < 0.5),
    lambda r: _svo(r, adjective=r.choice(ADJECTIVES)),
    lambda r: _svo(r, adverb=r.choice(ADVERBS)),
    lambda r: _svo(r, plurality=r.random() < 0.5),
    lambda r: _svo(r, imperative=r.random() < 0.5),
    lambda r: _svo(r, question=r.choice(["yesno", "wh"])),
    _possession,
    _conditional, _conjunction, _disjunction, _causal, _spatial, _motion,
    _numbers, _comparison, _necessity, _possibility, _quotation,
    _reflexive, _existential, _change, _uncertain, _focus,
]


def _synthetic_samples(rng, count):
    """Deterministic generated phrases + blueprints."""
    seen = set()
    out = []
    tries = 0
    while len(out) < count and tries < count * 20:
        tries += 1
        tmpl = rng.choice(TEMPLATES)
        phrase, concepts = tmpl(rng)
        key = hr._canonical_key(phrase)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append({"phrase": phrase, "concepts": concepts, "source": "synthetic"})
    return out


# ---------------------------------------------------------------- curation
def is_valid_blueprint(bp):
    """Quality gate: at least one concept, valid weights and rule ids."""
    if not isinstance(bp, dict):
        return False
    concepts = bp.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        return False
    for c in concepts:
        if not isinstance(c, dict):
            return False
        if not str(c.get("root_word", "")).strip():
            return False
        w = c.get("weight", 0)
        if not isinstance(w, (int, float)) or not (1 <= w <= 3):
            return False
        for rid in c.get("rule_ids", []) or []:
            if not isinstance(rid, int) or not (1 <= rid <= 25):
                return False
    return True


# ---------------------------------------------------------------- rendering
def build(limit_batch=None, count=120, size=1024, canonical_only=False, seed=1234,
          include_reference=True):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    records = []

    # 1) canonical tier ------------------------------------------------------
    if limit_batch != "synthetic":
        for i, tpl in enumerate(hr.list_canonicals()):
            phrase = tpl["phrase"]
            bp = {"canonical": tpl["file"], "concepts": []}
            img = hr.render_from_blueprint(bp, phrase, size=size, variation_seed=seed + i)
            rec = {
                "id": f"canon_{i:03d}",
                "phrase": phrase,
                "blueprint": bp,
                "source": "canonical",
                "verified": True,
                "template": tpl["file"],
                "seed": seed + i,
                "size": size,
                "image": f"images/canon_{i:03d}.png",
            }
            records.append(rec)
            img.save(os.path.join(IMAGES_DIR, rec["id"] + ".png"))

    # 2) synthetic tier ------------------------------------------------------
    if not canonical_only:
        rng = random.Random(seed)
        samples = _synthetic_samples(rng, count)
        kept = 0
        for s in samples:
            bp = {"concepts": s["concepts"]}
            if not is_valid_blueprint(bp):
                continue
            phrase = s["phrase"]
            if hr.find_canonical(phrase) is not None:
                continue  # canonical phrases belong to the canonical tier
            rec = {
                "id": f"synth_{kept:03d}",
                "phrase": phrase,
                "blueprint": bp,
                "source": "synthetic",
                "verified": True,
                "seed": seed + 10000 + kept,
                "size": size,
                "image": f"images/synth_{kept:03d}.png",
            }
            try:
                img = hr.render_from_blueprint(bp, phrase, size=size,
                                               variation_seed=rec["seed"])
            except Exception as exc:  # noqa: BLE001 - skip broken samples
                print("skip", phrase, type(exc).__name__, exc)
                continue
            img.save(os.path.join(IMAGES_DIR, rec["id"] + ".png"))
            records.append(rec)
            kept += 1

    # 2b) reference tier (unverified grammar - kept separate by `verified`) --
    if include_reference and os.path.exists(REFERENCE_FILE):
        refs = json.load(open(REFERENCE_FILE, encoding="utf-8"))
        for i, tpl in enumerate(refs):
            src_img = os.path.join(REFERENCE_DIR, tpl["file"])
            if not os.path.exists(src_img):
                continue
            rec = {
                "id": f"ref_{i:03d}",
                "phrase": tpl["phrase"],
                "blueprint": {"concepts": []},
                "source": "reference",
                "verified": False,
                "template": tpl["file"],
                "size": size,
            }
            ext = os.path.splitext(tpl["file"])[1].lower()
            dst_img = os.path.join(IMAGES_DIR, rec["id"] + ext)
            shutil.copyfile(src_img, dst_img)
            rec["image"] = f"images/{rec['id']}{ext}"
            records.append(rec)

    # 3) write manifest ------------------------------------------------------
    manifest = os.path.join(DATASET_DIR, "pairs.jsonl")
    with open(manifest, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} pairs -> {manifest}")
    canon = sum(1 for r in records if r["source"] == "canonical")
    synth = sum(1 for r in records if r["source"] == "synthetic")
    ref = sum(1 for r in records if r["source"] == "reference")
    print(f"  canonical: {canon}  synthetic: {synth}  reference(unverified): {ref}")
    return records


def main():
    ap = argparse.ArgumentParser(description="Build the Heptapod-B paired corpus.")
    ap.add_argument("--count", type=int, default=120, help="synthetic samples to attempt")
    ap.add_argument("--size", type=int, default=1024, help="image size (px square)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--canonical-only", action="store_true")
    ap.add_argument("--no-reference", action="store_true",
                    help="exclude the unverified Reference_Style tier")
    args = ap.parse_args()
    build(count=args.count, size=args.size, canonical_only=args.canonical_only, seed=args.seed,
          include_reference=not args.no_reference)


if __name__ == "__main__":
    main()
