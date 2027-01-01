"""Synthetic word lexicon for the generic Heptapod renderer (Phase 4, v2 / P0).

word -> 4 ternary slots, 3^4 = 81 codes (+ OOV), drawn in a RESERVED lane at
r = LANE_R * R = 0.775 R (inside the 0.72R-0.82R band that inner-zone rule
features no longer enter: see apply_polar_rule; the center sweep is at 0.72R).

States are polar-native so that in an unwrapped (radius, angle) strip they are
maximally distinct:
    0: dot            solid disc radius DOT_R * R
    1: radial tick    vertical bar in the strip: half-length 0.042 R, width 0.027 R
    2: tangential bar horizontal bar in the strip: half-length 0.042 R arc, width 0.027 R

Slot k sits at angle theta_center + SLOT_OFFSETS[k] (radians), pitch 0.17 rad
(= 0.132 R of arc at the lane).  Codes are assigned by deterministic greedy
farthest-point insertion over the 81 ternary 4-tuples to avoid the Hamming-1
cluster pairs of the old alphabetical base-3 encoding.
"""
import math

# The 49 concept root words of the corpus (nouns + verbs + 'say' from R20).
LEXICON = [
    "answer", "arrive", "break", "build", "change", "child", "choose", "close",
    "door", "earth", "find", "fire", "follow", "forget", "friend", "give", "hand",
    "help", "human", "language", "learn", "leave", "life", "light", "memory",
    "message", "mountain", "offer", "open", "question", "reach", "remember",
    "river", "save", "say", "see", "ship", "solve", "speak", "stone", "take",
    "time", "tree", "voice", "wait", "water", "weapon", "world", "write",
]

SLOT_OFFSETS = (-0.255, -0.085, 0.085, 0.255)   # radians from the arc midpoint
LANE_R = 0.775                                  # lane radius as fraction of R
DOT_R = 0.042                                   # dot radius (R units)
HALF_LEN = 0.042                                # tick / bar half-length (R units)
STROKE_W = 0.027                                # tick / bar stroke width (R units)
BAR_HALF_ANG = HALF_LEN / LANE_R                # tangential bar half-angle (rad)


def _hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def _make_codebook(n_words):
    """Deterministic greedy farthest-point codebook over all 81 ternary 4-tuples."""
    def digits(v):
        d = [0, 0, 0, 0]
        for i in range(3, -1, -1):
            d[i] = v % 3
            v //= 3
        return tuple(d)

    candidates = [digits(v) for v in range(81)]
    chosen = [candidates[0]]
    remaining = candidates[1:]
    while len(chosen) < n_words + 1:  # + OOV code
        best, best_d = None, -1
        for c in remaining:
            d = min(_hamming(c, ch) for ch in chosen)
            if d > best_d:
                best, best_d = c, d
        chosen.append(best)
        remaining.remove(best)
    return {w: list(chosen[i]) for i, w in enumerate(LEXICON)}, list(chosen[n_words])


_CODES, OOV_CODE = _make_codebook(len(LEXICON))


def permute_codebook(seed=0):
    """Control experiment: reassign the used codes to words/OOV by a deterministic
    shuffle. With the same word codes permuted, a reader that truly reads glyphs
    must follow the NEW codes, not the original words."""
    global _CODES, OOV_CODE
    import random
    codes = [tuple(v) for v in _CODES.values()] + [tuple(OOV_CODE)]
    random.Random(seed).shuffle(codes)
    _CODES = {w: list(codes[i]) for i, w in enumerate(LEXICON)}
    OOV_CODE = list(codes[len(LEXICON)])


def word_code(word):
    """4 ternary slot states for a word (OOV -> dedicated code)."""
    w = str(word or "").strip().lower()
    if w in _CODES:
        return list(_CODES[w])
    if w.endswith("s") and w[:-1] in _CODES:
        return list(_CODES[w[:-1]])
    return list(OOV_CODE)


def _hamming1_pairs():
    codes = [tuple(v) for v in _CODES.values()] + [tuple(OOV_CODE)]
    return sum(1 for i in range(len(codes)) for j in range(i + 1, len(codes))
               if _hamming(codes[i], codes[j]) == 1)


def draw_word_glyph(draw, cx, cy, R, theta_center, word, seed=0):
    """Draw the 4-slot word glyph along the reserved lane of a concept arc."""
    import heptapod_renderer as hr
    code = word_code(word)
    lane = LANE_R * R
    for k, (off, state) in enumerate(zip(SLOT_OFFSETS, code)):
        a = theta_center + off
        ca, sa = math.cos(a), math.sin(a)
        x, y = cx + lane * ca, cy + lane * sa
        if state == 0:      # dot
            hr._ink_stamp(draw, x, y, DOT_R * R)
        elif state == 1:    # radial tick (vertical bar in the unwrapped strip)
            r0, r1 = (LANE_R - HALF_LEN) * R, (LANE_R + HALF_LEN) * R
            p0 = (cx + r0 * ca, cy + r0 * sa)
            p1 = (cx + r1 * ca, cy + r1 * sa)
            hr.draw_brush_stroke(draw, [p0, p1], [STROKE_W * R, STROKE_W * R],
                                 seed=int(seed) + 17 * k + 5, jitter=0.05)
        else:               # tangential bar (horizontal bar in the strip)
            pts = []
            for t in range(9):
                aa = a - BAR_HALF_ANG + (2.0 * BAR_HALF_ANG) * t / 8.0
                pts.append((cx + lane * math.cos(aa), cy + lane * math.sin(aa)))
            hr.draw_brush_stroke(draw, pts, [STROKE_W * R] * len(pts),
                                 seed=int(seed) + 29 * k + 11, jitter=0.05)
