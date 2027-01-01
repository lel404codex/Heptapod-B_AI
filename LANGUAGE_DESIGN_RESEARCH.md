# Heptapod B (*Arrival*, 2016): Language-Design Research Notes

Compiled 2026-12-31 for `Heptapod-B_AI`. Scope: how the film's circular logograms were imagined, painted, assembled, analysed, and explained — and what that means for a renderer.
Labels used below: **[V] verified** by a credited creator, crew interview, production draft, or official dataset; **[M] measured** by this research pass over the 38 official Wolfram-released JPEGs; **[F] fan/speculation/analogy**, not documented by the filmmakers.

---

## 1. Bottom line

1. Heptapod B in the film is a **designed visual art language**, not a complete expressive conlang. Jessica Coon (linguist consultant) says the ~100 signs are "just art and not a real expressive rule-governed language," and "nobody will be learning Heptapod B the way they work to learn Klingon, Elvish, or Na'vi" [S18]. Christopher Wolfram says he does not think anyone "sat down and made a proper language out of this" [S16].
2. It began as **circular ink paintings** by artist Martine Bertrand: 15 original artworks made in one night, from which a team reverse-engineered a bank of parts and a dictionary of roughly 100 meanings [S1][S4][S7][S10][S11].
3. **No official public dictionary or "quick guide" was located.** Wolfram Research published 38 high-resolution logogram images plus Mathematica notebooks and a live-coding video [S13][S15][S16]. The 38 image *filenames* are the closest thing to a public gloss list. A Wolfram Blog editor stated in 2024 that Wolfram does not have a direct dictionary [S13].
4. The **"12 sectors" are not 12 sentences or 12 grammatical slots.** The final shooting draft makes the 12-part division Louise's human analytical imposition — "It's in twelve parts because I separated their first symbol into twelve segments — and they knew I would" [S22]. Wolfram treated 12-fold symmetry as a hypothesis to test, then moved to shape comparison and difference maps [S16].
5. The **strongest empirical regularities** are visual: an open-centered annulus of ink with 1–4 heavy knot/blot clusters, radial splatter tendrils, broken or doubled arcs, and additive modification of a shared base ring [M].
6. **"Coffee-ring watercolor" and "ink-spray painting" are not documented production techniques.** "Coffee stain" is a metaphor used by the crew; Bertrand's own account is Chinese ink on paper, made by instinct [S10][S11][S25]. Ink spraying is diegetic/VFX: the heptapods spit ink from their palms, and the film's fluid simulation was inspired by cloud-tank work [S24][S25].

---

## 2. People and what each contributed

- **Ted Chiang** — author of the 1998 novella "Story of Your Life," the source of Heptapod A/B and the two-dimensional grammar idea. He was not actively involved in the adaptation and says he had "little involvement" [S21][S23].
- **Eric Heisserer** — screenwriter. He made Heptapod B circular after looking at the One Ring etchings/Tengwar, to support the non-linear-time reveal; the script specified circles and the 12-slice analysis [S3][S22].
- **Denis Villeneuve** — director. Wanted "no relation to any human language," approved Bertrand's 15 designs, and describes the brief as "circular language that has no beginning and no end… organic and nightmarish" [S26]. He also wanted ink to come out of the heptapods' bodies [S26].
- **Patrice Vermette** — production designer. Ran research, rejected "too human" proposals, brought in Bertrand, then reverse-engineered the art into a usable system with graphic designer Aaron Morrison [S1][S4][S7][S8][S12].
- **Martine Bertrand** — Montreal painter/artist; creator of the actual logogram look. Painted 15 designs with ink on paper overnight; later made costumes and paintings, and her son Arnaud's drawing appears as Hannah's art [S1][S10][S11].
- **Aaron Morrison** — Toronto graphic designer. With Vermette, "coded and played with" Bertrand's 15 artworks, isolated parts, built the bank of ink blobs, and produced the logogram artwork/keys seen on screen [S7][S10][S12].
- **Stephen Wolfram** — science consultant (interstellar-travel theory, dialogue, whiteboards, set visit); brought in his son Christopher [S14].
- **Christopher Wolfram** — wrote Wolfram Language analysis code for the computer screens; received 38 logograms from production and built section-breaking, unwrapping, feature/nearest-shape comparison, difference maps, and cellular-automata visuals [S13][S14][S15][S16].
- **Jessica Coon** — McGill linguist; annotated logogram printouts "as a linguist would," advised on the depiction of fieldwork, and coached Amy Adams. Her real annotations and McGill office helped populate Louise's workspace [S6][S18][S20].
- **Morgan Sonderegger** — McGill phonetician; helped design Heptapod A sounds and spectrograms [S6][S18].
- **Louis Morin / Hybride / Oblique FX et al.** — VFX supervisor and vendors. Morin says Hybride handled "aliens mist & logograms, CG hair"; the on-screen ink was a fluid simulation [S24][S25].
- **Art/prop departments** — printed logograms on paper for the shoot and tents; the prop master coached Amy Adams in their use; a PDF "bible"/dictionary was printed and circulated to keep the screen language consistent [S8][S24][S25].

---

## 3. How the look was made, step by step

1. **Brief.** "NO HUMAN, IN A CIRCLE, CURSIVE, WE DON'T KNOW AT BEGINNING IF IT'S A LANGUAGE OR THREAT" — Bertrand's summary of Vermette's brief [S10]. Earlier pitches from linguists/graphic designers resembled hieroglyphs, Arabic, ancient Asian scripts, or code; Vermette rejected them as "always very human-like" [S4][S8][S12].
2. **The eureka.** Bertrand offered to try; the next day Vermette found 15 inky circular logograms on the kitchen/dining table. Villeneuve's reaction: "This is it, this is it!" [S1][S4][S5][S10].
3. **Ink on paper, by instinct.** "I used ink on paper to create the logograms… by instinct, like the way I create costumes and paintings… not too much thinking, like Sumi painting" [S10]. Bertrand says the brief demanded circular, frightening, ambiguous marks — possibly an insult, possibly a threat [S11].
4. **Reverse engineering.** Vermette and Morrison isolated parts of the 15 originals they liked, treated them as "a bank of ink blobs," assigned words/ideas/plots to blobs, and assembled new logograms from them [S4][S7]. Vermette: "We started from there… we created a dictionary with those inkblots, and we started assembling them according to what we wanted the logogram to mean" [S4].
5. **The 12-part bank.** "Louise deciphers the language in 12 parts. We started isolating parts of the circular logograms and attributed the meanings to some of them — made a bank of ink blobs… We did a bit of reverse engineering and made it work" [S7]. Bertrand: the drawings were deconstructed and "divided into twelve" to create about a hundred variations; "It became a kind of dictionary. Some signs corresponded to certain words" [S11]. Space.com's description: the symbols "all start with a black circle, which then has loose tendrils and splotches branching out from the solid ring," with their own index of about 100 words [S9].
6. **Production bible.** "We created a dictionary so if we wanted them to be able to say something… we could easily adapt. The bible sits in my external drive. We printed it but it's a PDF document that everybody could have access to during production" [S8].
7. **Counts differ by what is counted.** Roughly **100** words/concepts in the production dictionary; **71** complete logograms used in the film; "nearly **200**" shapes/images printed for the shoot and VFX per VFX supervisor Louis Morin; **38** logograms delivered to Christopher Wolfram and released in his GitHub repo [S4][S5][S15][S25].

---

## 4. The "12 sectors" question — resolved

- **In the script:** Louise divides a circular logogram into twelve slices with a straight edge, labels them 1–12, and annotates fragments in red pen ("curling ascender = proper noun?") [S22]. Mid-film voiceover: "their logograms are made of twelve compartments" [S22].
- **The later reveal:** "It's their language. They gave it all to us. It's in twelve parts because I separated their first symbol into twelve segments — and they knew I would." [S22]. The 12-part structure is therefore a **human analytic grid that the aliens anticipated**, not an intrinsic 12-slot grammar. It also mirrors the 12 ships/12 sites and the 12 chapters of Louise's book.
- **In production:** the team literally used a 12-way division to build the bank of parts [S7][S11]. The visual 12-fold symmetry was a design/analysis conceit.
- **In Wolfram's analysis:** the "12-fold symmetry" came from the story's 12 ships/12 landing sites; Christopher wrote `sectionCount = 12` and `breakLogogram`, which cuts the image with 12 wedges of 30° (`CirclePoints` → adjacent pairs → polygons with center {0,0}), crops each wedge, and alpha-masks it [S15][S16]. In the live coding he says the wedges do not "seem immediately super useful," then moves to unwrapping, edge detection, alignment, and nearest-shape comparison [S16].
- **Conclusion:** **[V]** 12 sectors were a production/analysis device tied to the film's 12 motif. They are **not** a documented semantic or syntactic law. Any renderer that samples in 12 sectors should treat the sector lines as invisible math, never as visible seams or as 12 sentence slots.

---

## 5. What the symbols mean, and what the "dictionary" actually is

- **No official lexicon.** Wolfram's 2024 blog reply: "while we do not have a direct 'dictionary,' you may be interested in… Christopher Wolfram's developmental process" [S13].
- **The public dataset.** `WolframResearch/Arrival-Movie-Live-Coding` contains `ScriptLogoJpegs/` — 38 3300×3300 JPEGs, black ink on white — plus notebooks (`sectionBreaking-01.nb`, `featureDetection-01.nb`, `unwrapping-01.nb`, `arrivalLiveCoding.nb`, `ca-01.nb`, etc.) and a readme [S15].
- **Glosses are mostly filenames, not a table.** In the video Christopher notes that many images originally had translations attached or remembered, but most are not printed on the files; he recalls "Where is Abbott" as the one with its translation written directly on the image [S16]. Filenames include single words (`Time`, `Human`, `Humanity`, `Earth`, `Weapon`, `Walk`, `Solve`, `Louise`, `Ian`, `Abbott`, `Costello`, `Heptapod`), clauses (`LouiseHasWeapon`, `IanLouiseEatApple`, `ThereIsNoLinearTime`, `YouHaveChooseLife`, `AbbottChoosesSaveLouiseIan`), and dialogue replies (`HepReply`, `HepWritesRealTime`) [S15].
- **Scope maps to complexity.** "A single logogram can express a simple thought ('Hi') or a complex one ('Hi Louise, I'm an alien but I come in peace'). The difference lies in the complexity of the shape" [S1]. Wired's gallery caption: each section contributes to "a simple sentence, or a complex one" [S2]. Business Insider calls the dictionary "about 100 different words, different expressions, different meanings, different concepts or sentences or words" [S5].
- **How words attach (the practical model).** Start from a base sign, then add/merge blobs, thicken or thin an arc, rotate/reposition, or attach a modifier. Example from Christopher's video: "Where is Abbott" looks like the Abbott sign with added bits plus the question hook; the "where" blob is guessed from the difference [S16]. Script examples: Costello modifies a previous logogram into "Message here. Louise has weapon"; the data package ends with "1 / 12" in Arabic numerals; Louise and Abbott co-author a logogram from opposite sides of the wall [S22].
- **One logogram ≠ one word.** The 38 filenames range from one word to a full proposition. A phrase's "number of parts" increases the number of ink features / spatial extent, not the number of separate circular glyphs. In the novella, sentence vs paragraph vs page differs only by size [S21].

---

## 6. Is there a real grammar? Film vs novella

**Film (verified):**
- Coon: "the filmmakers did work to be consistent in their use of the roughly 100 Heptapod 'logograms' created for the movie, [but] in the end these symbols are just art and not a real expressive rule-governed language" [S18]. She adds that, to her knowledge, no conlangers were consulted [S18].
- Christopher Wolfram: "this blob seems to mean 'where,' this blob seems to mean 'Abbott,' and if we want to say 'where is Abbott' we just sort of somewhat randomly combine those blobs together to make something that kind of looks like both of them" [S16].
- **Only a few modifiers are explicitly attested:** the small **hook = question** ("one of the only things that had a well-defined meaning"; also stated in Wired [S1] and in the film), and **ink weight = tone/urgency/loudness** — thicker = louder, faster, more urgent; thinner = quieter [S1][S4][S16].
- **No published subject/object or tense morphology for the film signs.** Thematic time is non-linear; the script has Louise say Heptapod B is "nonlinear orthography" and "Imagine trying to write a long sentence with two hands, starting at either end… you'd have to know every single word you're going to write, and the space all of it occupies" [S22]. That is a design idea, not a parsing algorithm.
- **Project note:** `Heptapod-B_AI`'s 25-rule codex and its "subject = tangential / object = radial" convention are the project's invented formal grammar, inspired by the novella; they should not be presented as film canon.

**Novella (verified as Chiang's text; not necessarily implemented in the film):**
- A sentence is built by **melting logograms together**, rotating and modifying them; no word dividers; no punctuation; a "sentence" is however many semagrams the heptapod joins; only size distinguishes sentence from paragraph/page [S21].
- **Subject vs object:** subject = noun strokes/strokes **parallel** to the verb; object = **perpendicular** [S21].
- **Inflections:** vary a stroke's curvature, thickness, manner of undulation, relative size of two radicals, or relative distance/orientation of radicals. These are non-segmental and have "no parallel" in Heptapod A speech [S21].
- The writing is **semasiographic** — meaning without reference to speech — and a full visual grammar "in two dimensions" [S21]. The film kept the circular, holistic aesthetic, not this full system. Coon's chapter uses Louise's decipherment to compare real field-linguistic method with the film; it does not supply a film grammar [S19].

---

## 7. Making the moving ink (VFX, not the painting technique)

- Diegetically, heptapods **spit ink from their palms/limbs**; the script describes "INK GLOBULES float[ing] from the mist. Like oil in glycerine. Thousands of drops; horizontal black rain… A brilliant LOGOGRAM. An inkblot coffee-cup stain with mesmerizing fractal embellishments" [S22][S25][S26].
- Morin: "the execution of the different shapes nearly 200. All this had to be printed on paper for the shoot… The CG version was a long study of fluid simulations inspired by some cloud tank work I did on Mr. Nobody. Took us a long time to nail down, forcing sims to look organic, alive and stay away from retargeting" [S25].
- Morin elsewhere: "I wanted to go liquid… to get that feel of liquid that remains in movement constantly. Even though the logogram is fixed there's still organic movement" [S24]. He also wanted it to travel through mist and not look CG [S24].
- Vermette says he gave the VFX team reference videos of **flies over Lake Victoria** for the movement of the forming logograms [S4]. Script: "It pulses when she completes the action"; "a new logogram forms" from shifted ink [S22].
- **[F] "Ink-spray technique":** not documented as a physical painting method. It is a reasonable description of the diegetic/VFX behaviour (ink ejected, streams, condenses, keeps shimmering), not of Bertrand's artwork.

---

## 8. "Coffee-ring watercolor" and the Empty Center Law — use carefully

- **Coffee-ring [V as metaphor, F as method].** Producer Dan Levine called it "the inky, smoky, what we often refer to as the coffee stain version of the language" [S3]. Morin: shapes "looking a bit like 'coffee stains'" [S25]. That is a resemblance, not a recipe. Bertrand's only stated materials are **ink on paper**, by instinct [S10][S11]. No source found says she used coffee, watercolor, salt, or spray paint.
- **Empty Center Law [F term, V/M pattern].** This is the project's term (see `AGENTS.md`/`README.md`), not a filmmakers' rule. It is empirically well supported by the official 38: every image is an **annulus**, not a filled disk.
- **[M] Measurements on the 38 official JPEGs** (luminance < 0.45 = ink; radius normalized to half the image width, 3300 px square):
  - mean ink coverage **10.5%** of the canvas (range 3.7–19.8%); the darkest pixels are essentially pure black on white; all 38 are effectively monochrome.
  - **0.00%** of pixels are ink inside `r < 0.12`; only **0.62%** of all ink lies inside `r < 0.40`; **2.07%** inside `r < 0.48`; **97.9%** lies outside `r = 0.48`.
  - radial ink mass peaks at **0.55–0.75**: 16.3% of ink in 0.55–0.60, 26.3% in 0.60–0.65, 23.1% in 0.65–0.70, 12.4% in 0.70–0.75; only 0.39% is beyond 0.90.
  - closest ink pixel per image (minimum radius): median 0.385, min 0.120, max 0.589; 99th percentile radius: median 0.918. Inward tendrils do intrude, but the dense ring body is a true donut.
  - in ring-radius terms (if main ring R ≈ 0.65 half-width), the project's `r < 0.72R` blank zone corresponds to `r < 0.47` half-width, which contains only ~2% of ink. The rule is a good approximation; allow occasional fine inward tendrils.

---

## 9. Recurring shapes and composition, from the official set [M]

- **One dominant ring, rarely a perfect circle.** Most signs are a single irregular loop with a thin hairline arc on one side and heavy wet blots on the other; several are open arcs or double-stroked/crossing loops (e.g. `BeforeAndAfter`, `IanLouiseEatApple`, `Time`).
- **Heavy knots carry the ink.** Typically **1–4 large blot clusters** sit on the ring at roughly 0.6–0.75 radius. Blots have a dense core, feathered dry-brush edges, and **radial tendrils**: some point outward like tarantula legs, some curl inward toward the empty center. Splatter dots and thin satellite arcs surround the knots.
- **Asymmetry is the default; symmetry is occasional.** `Time` and `ThereIsNoLinearTime` are built around a three-fold rhythm: angular-harmonic analysis of the annulus gives n=3 amplitudes of 0.47 and 0.34, far above their other harmonics. Many other signs have one dominant cluster. Do not force rotational symmetry.
- **Composition by base reuse is measurable.** Correlating 96×96 thumbnails of the 38 images gives near-neighbour pairs: `ThereIsNoLinearTime`↔`Time` 0.91, `OfferWeapon`↔`Weapon` 0.89, `Abbott`↔`WhereIsAbbott` 0.85, `OfferWeapon`↔`OfferWeapon_` 0.85, `LouiseHasWeapon`↔`MessageHereLouiseHasWeapon` 0.84, `Earth`↔`HepPurpEarth_` 0.81, `AbbotIsDead`↔`Abbott` 0.72, `Abbott`↔`WhereIsAbbott` 0.65. This is exactly what "take the base sign and add/merge a blob or hook" should produce.
- **Why Wolfram's code needed alignment.** Christopher found raw pixel differences produced edge ghosts from tiny misalignments; he used edge maps and feature/nearest-shape alignment to isolate changes such as the hook [S16]. His notebooks include unwrapping (rotating the image and extracting an angular/radial slice), 3-D relief, feature detection, nearest-neighbour graph, difference maps, and cellular automata seeded by logograms [S15][S16].
- **No semantic colour system is public.** The official images are black on white; any coloured "type" or "role" palette is a later/design addition, not film canon.

---

## 10. Practical takeaways for the renderer

### Geometry and ink distribution
- Draw in a square normalized canvas centered on the origin; treat the **main ring radius R** as the unit. Keep the dense ink body in roughly **0.95R–1.15R**; let thin arcs and splatter reach **1.2–1.4R**, and allow rare fine tendrils to ~1.6R. This reproduces the measured peak and the project's existing base/outer zones.
- Enforce the empty center as a soft-hard rule: **nothing inside ~0.70R** except occasional thin inward-curling tendrils (≤ ~1–2% of ink), and a hard kill disk around **0.35–0.45R**.
- Target **~10% ink coverage**, with per-sign variation roughly 5–18%. More/clause-heavy signs should be denser and wider (compare `ThereIsNoLinearTime` 17.2% vs `Ian` 3.7%).
- Build each sign as a **broken ring skeleton** (one or two loops, slight radial noise, gaps at 0–15% of circumference), then add **1–4 wet knot clusters** at irregular angles (not evenly spaced), then add radial tendrils from knot boundaries, then satellite droplets and hairline arcs.

### Stroke and ink style
- Keep pure black ink on white; no fills inside the ring except at knot cores. Use variable-width strokes: thin hairline arcs (1–3 px at 1024) and thick blots (20–60 px equivalent), with feathered/dry-brush edges and occasional overspray dots.
- Simulate the *look* of a coffee-ring/bloom without claiming it is the film's method: darker edges where ink pins, lighter/greyer wash interiors, small backruns, uneven density, occasional tiny holes. Layer 2–3 octaves of low-frequency wobble + high-frequency edge noise so the result is not vector-clean.
- Avoid perfect mirror symmetry. Symmetric-looking signs (e.g. `Time`) should still have asymmetric micro-noise, breaks, and splatter.

### Composition and semantics (if the project wants a usable grammar)
- Use **base sign + modifier layers** rather than drawing each phrase from scratch. Modifiers: add/merge a blob; attach/detach a hook; rotate a component; thicken (urgency/loudness) or thin (quiet); increase separation; add/remove satellite arc. This matches both the production method and the measured nearest-neighbour pairs [S4][S7][S16][M].
- A **question hook** may be a small inward/outward curl or hanging drop attached to the ring; keep it visually distinct and reusable. An exclamation burst (outward splash) is a reasonable project extension, but it is **[F]**, not film-attested.
- Keep the **12-sector grid internal** for deterministic sampling/feature extraction; never render sector boundaries, spokes, or 12 evenly spaced blobs. If the project uses 12 sectors, use them as a hash/encoding/analysis grid, not as visible syntax.
- Reading order: no left-to-right, clockwise-only, or start-at-top rule. If the project defines one for decoding, label it as project convention. A sign should be recognizable after rotation (novella rule) — train/teach the renderer to be rotation-tolerant rather than encoding meaning in absolute orientation, unless deliberately using the project's own orientation rule.
- For subject/object, curvature/thickness/undulation/size/distance/orientation, the **only detailed published rules are Chiang's novella** [S21]. Adopting them is defensible and richer than the film's ad hoc system; cite them as novella-derived, not as what *Arrival*'s art department implemented.

### Animation / "writing"
- Write the whole ring at once: **ink streams in from the mist/edges and condenses simultaneously**, with the ring closing last at the "far side"; no left-to-right pen stroke. This matches "two hands from either end" and the aliens' simultaneous ink emission [S22][S24][S25].
- After forming, keep a subtle perpetual micro-motion (flow along tendrils, small density shifts), because Morin wanted liquid that "remains in movement constantly" [S24]. When meaning changes, **morph the existing ink mass** (add/withdraw blobs, shift arcs, pulse) rather than fading one glyph to another [S22].
- Soft glow/fog integration: the film's ink sits in white mist behind/on glass and is lit as much as drawn [S24][S25]. For a plain white-background renderer, a faint grey halo/bloom around thick blots plus a crisp black core will feel more film-like than hard vector edges.

### What to avoid
- Do not call the output "translation into the film's own symbols" unless the project uses only film-attested glosses; there is no public film dictionary [S13]. The existing `Heptapod-B_AI` grammar is a creative/derived system and should be labelled as such.
- Do not claim 12 sectors = 12 sentences, or that each blob is one word. Both are contradicted by the production evidence [S16][S22].
- Do not treat the 38 released logograms as all 71 used in the film; 38 is the subset delivered to Wolfram, not the complete on-screen inventory [S15][S16][S4].

---

## 11. Verifiable vs speculation — quick audit

| Claim | Status | Evidence |
|---|---|---|
| Bertrand painted the look as ink on paper; 15 originals in one night | **[V]** | Her own words [S10][S11]; Vermette [S1][S4] |
| Look approved by Villeneuve; he wanted "no relation to any human language" | **[V]** | [S4][S10][S26] |
| Circular form was in Heisserer's script; One Ring/Tengwar influence | **[V]** | [S3][S22]; production design interviews [S26] |
| Roughly 100 dictionary entries; 71 used; ~200 images printed; 38 given to Wolfram | **[V]** | [S4][S5][S7][S15][S16][S25] |
| Production bible was a PDF; printed and shared | **[V]** | Vermette [S8] |
| 12-part division was Louise's human analysis, anticipated by the aliens | **[V]** | Final shooting draft [S22] |
| Wolfram tested 12 wedges and found them not immediately useful; moved to alignment/similarity | **[V]** | Live-coding transcript [S16]; notebooks [S15] |
| Hook = question; thickness = urgency/loudness | **[V]** | Wired [S1]; Thrillist [S4]; Wolfram transcript [S16] |
| A real rule-governed grammar / public dictionary exists | **[V: false]** | Coon [S18]; Wolfram [S13][S16] |
| 12 sectors are 12 semantic slots/sentences | **[V: false]** | Script [S22]; Wolfram [S16] |
| Subject = parallel, object = perpendicular, etc. | **[V] in novella; not shown for film** | Chiang [S21] |
| Coffee-ring watercolor technique | **[F]** | "Coffee stain" is a metaphor [S3][S25]; only ink-on-paper attested [S10] |
| Ink-spray painting technique | **[F as art method; V as VFX/plot]** | Script [S22]; VFX interviews [S24][S25] |
| Blank center "law" | **[F term; V/M pattern]** | Project docs; measured 0% ink inside 0.12 half-width, 0.62% inside 0.40 [M] |
| Radial annulus, 1–4 knots, base-reuse pairs, ~10.5% coverage | **[M]** | This pass over [S15]'s 38 JPEGs |
| Subject=tangential / object=radial, 25-rule codex, colour roles | **[F: project convention]** | Project README/AGENTS; not film sources |

---

## 12. Sources

- [S1] Margaret Rhodes, "How *Arrival*'s Designers Crafted a Mesmerizing Alien Alphabet," *Wired*, 16 Nov 2016. https://www.wired.com/2016/11/arrivals-designers-crafted-mesmerizing-alien-alphabet/
- [S2] "Gallery: How *Arrival*'s Designers Crafted a Mesmerizing Alien Alphabet," *Wired* (image captions by Aaron Morrison). https://www.wired.com/gallery/arrivals-designers-crafted-mesmerizing-alien-alphabet-1/
- [S3] Emily Rome, "How *Arrival* Turned Linguistics Into One of the Most Gripping Dramas of the Year," *Gizmodo/io9*, 15 Nov 2016. https://gizmodo.com/how-arrival-turned-linguistics-into-one-of-the-most-gri-1789009881
- [S4] Ian Failes, "How Designers Created the Stunning Alien Language in *Arrival*," *Thrillist*, 11 Nov 2016. https://www.thrillist.com/entertainment/nation/arrival-movie-alien-language
- [S5] Kirsten Acuna, "A massive 100-word dictionary was made to create the alien language in *Arrival*," *Business Insider*, 11 Nov 2016. https://www.businessinsider.com/arrival-how-alien-language-was-made-2016-11
- [S6] Gus Lubin, "'Arrival' nails how humans might actually talk to aliens, a linguist says," *Business Insider*, 21 Nov 2016. https://www.businessinsider.com/alien-language-in-arrival-linguist-2016-11
- [S7] Scott Essman, "Contender – The Production Design of *Arrival*," *Below the Line / M&E*, 23 Jan 2017. https://mande.net/btl/awards/contender-production-design-arrival
- [S8] Alicia M. Cohn, "How *Arrival*'s Production Designer Created an Alien Language," *The Credits / Motion Picture Association*, 7 Nov 2016. https://www.motionpictures.org/2016/11/how-arrivals-production-designer-created-alien-language/
- [S9] Calla Cofield, "Talking in Circles: Creating the Alien Language of *Arrival*," *Space.com*, 14 Feb 2017. https://www.space.com/35696-arrival-movie-alien-language-explained.html
- [S10] "Martine Bertrand – 'The costumes have a meaning when they are in motion'," *Creative Chair*, Apr 2017. https://creativechair.org/martine-bertrand/
- [S11] Ali Dostie, "De la haute couture au langage extraterrestre: l'audace de Martine Bertrand," *Le Courrier du Sud*, 10 Jan 2020 (French). https://lecourrierdusud.ca/de-la-haute-couture-au-langage-extraterrestre-laudace-de-martine-bertrand/
- [S12] Victoria Ahearn (Canadian Press), "Canadian production designer on *Arrival* eager for second shot at Oscar red carpet," *CTV News*, 23 Feb 2017. https://www.ctvnews.ca/lifestyle/entertainment/article/canadian-production-designer-on-arrival-eager-for-second-shot-at-oscar-red-carpet/
- [S13] Michael Gammon, "Analyzing and Translating an Alien Language: *Arrival*, Logograms and the Wolfram Language," *Wolfram Blog*, 31 Jan 2017 (see also Wolfram Blog Team comment, 23 May 2024). https://blog.wolfram.com/2017/01/31/analyzing-and-translating-an-alien-language-arrival-logograms-and-the-wolfram-language/
- [S14] Stephen Wolfram, "Quick, How Might the Alien Spacecraft Work?," *Stephen Wolfram Writings*, 10 Nov 2016. https://writings.stephenwolfram.com/2016/11/quick-how-might-the-alien-spacecraft-work/
- [S15] Wolfram Research, `Arrival-Movie-Live-Coding` GitHub repository: 38 `ScriptLogoJpegs/` JPEGs, `sectionBreaking-01.nb`, `featureDetection-01.nb`, `unwrapping-01.nb`, `3d-01.nb`, `arrivalLiveCoding.nb`, `ca-01.nb`, `Readme.md`. https://github.com/WolframResearch/Arrival-Movie-Live-Coding
- [S16] Christopher Wolfram, "The Code Behind *Arrival*" (live-coding video, 31 Jan 2017), YouTube https://www.youtube.com/watch?v=r8nTifCIr0c ; Wolfram U course page https://www.wolfram.com/wolfram-u/courses/image-signal-processing/the-code-behind-arrival/ ; auto-transcript used for quotes.
- [S17] Brad Klee, "[GIF] Elaborating on *Arrival*'s Alien Language, Part I., II. & III.," *Wolfram Community*, 18–29 Mar 2017 (fan/community mathematical elaborations, not production canon). https://community.wolfram.com/t/gif-elaborating-on-arrivals-alien-language-part-i-ii-iii/10179
- [S18] "Jessica Coon: Linguistic consultant on *Arrival*," *Babel: The Language Magazine* No. 21, Nov 2017, pp. 18–21 (PDF). https://media.babelzine.co.uk/wp-content/uploads/2018/05/No21-Meet-the-professionals-Linguistic-consultant-on-Arrival.pdf
- [S19] Jessica Coon, "The linguistics of *Arrival*: Heptapods, field linguistics, and Universal Grammar," in *Language Invention in Linguistics Pedagogy* (OUP, 2020), preprint https://lingbuzz.net/lingbuzz/007255 ; readable copy https://docslib.org/doc/9020843/the-linguistics-of-arrival
- [S20] Jessica Coon, "Arrival: Linguistic fieldwork on the big screen" (consulting page and talk/news links). https://jessica.lingspace.org/arrival ; The Ling Space interview, "The Linguistics of *Arrival*," https://www.youtube.com/watch?v=AkZzUWSiyn8
- [S21] Ted Chiang, "Story of Your Life" (1998), full text used for orthography/grammar passages. https://waldyrious.neocities.org/ted_chiang/story-of-your-life
- [S22] Eric Heisserer, *Arrival* — Final Shooting Draft, 20 Aug 2015, readable copy on Scriptools (12 slices, "two hands," "It's in twelve parts…", ink globules, co-written logogram, "1 / 12"). https://scriptools.app/reader/arrival
- [S23] Maddie Crum, "'Arrival' Author Thinks The Film's Written Alien Language 'Ought To Be Possible'," *HuffPost*, 16 Feb 2017. https://www.huffpost.com/entry/arrival-alien-language-ought-to-be-possible_n_58a21306e4b03df370d9115e
- [S24] Ian Failes, "Arrival effects supe on holding back on vfx," *vfxblog*, 15 Nov 2016. https://vfxblog.com/2016/11/15/arrival-vfx-supe-louis-morin-breaks-down-the-films-key-shots/
- [S25] Vincent Frei, "ARRIVAL: Louis Morin – Production VFX Supervisor," *The Art of VFX*, 12 Dec 2016. https://www.artofvfx.com/arrival-louis-morin-production-vfx-supervisor/
- [S26] Anne Thompson, "'Arrival': How DGA Nominee Denis Villeneuve Shaped His Unique Oscar Contender," *IndieWire*, 12 Jan 2017. https://www.indiewire.com/awards/industry/arrival-director-denis-villeneuve-interview-oscar-contender-1201763183/2/
- [S27] Wikipedia, "Heptapod languages" (secondary overview; useful bibliography, not primary for production claims). https://en.wikipedia.org/wiki/Heptapod_languages

### Measurement notes for [M]
- Dataset: all 38 JPEGs in [S15]'s `ScriptLogoJpegs/`, each 3300×3300. Ink = luminance < 0.45 after conversion to 8-bit greyscale; radius normalized by half the image width; center = image center. Coverage/radial histograms are on this threshold. "Nearest pairs" are Pearson correlations of 96×96 greyscale thumbnails after mean-centering; they are a rough family-resemblance check, not a semantic claim.
- No claim in this document depends on the fan generator sites, Pinterest/Etsy art, or the A.L.I. article found during searching; those were excluded as sources for production facts.
