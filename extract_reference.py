"""Extract polar templates from Reference_Style/ (unverified grammar tier).

The 16 images in Reference_Style/ (also present in ScriptLogoJpegs/) look like
authentic Heptapod B but their grammar is NOT verified against the film's
authoritative logograms. They are therefore kept in a SEPARATE file
(reference_360.json) with verified=False and never used as grammar authority
by the canonical template renderer.

Usage:  python extract_reference.py
"""
import os
import re
import json

from extract_canonicals import extract, key, RAYS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "Reference_Style")
OUTPUT = os.path.join(BASE_DIR, "reference_360.json")

# Phrase labels inferred from the production file names (unverified).
PHRASES = {
    "CowrittenLogogram1": "cowritten logogram",
    "HepPurpEarth_1": "heptapod purple earth",
    "HepWritesRealTime1": "heptapod writes real time",
    "IanLouiseEatApple1": "ian louise eat apple",
    "IanLouiseMustGo1": "ian louise must go",
    "ItWasntUs1": "it was not us",
    "LouiseHasQuestion1": "louise has question",
    "LouiseHasWeapon1": "louise has weapon",
    "LouiseWritesHepto1": "louise writes heptapod",
    "MessageHereLouiseHasWeapon1": "message here louise has weapon",
    "MustLearnIanLouise1": "must learn ian louise",
    "SendHeptaMessage1": "send heptapod message",
    "ShipGrounded_1": "ship grounded",
    "UseMarkerWrite1": "use marker write",
    "Walk1": "walk",
    "WhereIsAbbott1": "where is abbott",
}


def main():
    templates = []
    for name in sorted(os.listdir(REF_DIR)):
        if not name.lower().endswith(".jpg"):
            continue
        stem = os.path.splitext(name)[0]
        phrase = PHRASES.get(stem, stem)
        keys = []
        for f in [phrase, re.sub(r"\d+$", "", stem)]:
            k = key(f)
            if k and k not in keys:
                keys.append(k)
        t = extract(os.path.join(REF_DIR, name))
        stats = t.pop("_stats")
        t.update({
            "file": name,
            "phrase": phrase,
            "keys": keys,
            "verified": False,
            "source": "reference_style",
        })
        templates.append(t)
        print(f"{name:36s} phrase={phrase!r:34s} R_frac={t['R_frac']:.4f} "
              f"runs={stats['runs']} r_min={stats['r_min']}")
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(templates, f, separators=(",", ":"))
    print(f"\n{len(templates)} reference templates -> {OUTPUT} "
          f"({os.path.getsize(OUTPUT)//1024} KB)")


if __name__ == "__main__":
    main()
