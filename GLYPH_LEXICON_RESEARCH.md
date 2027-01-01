# Reading a Synthetic Word Lexicon in Heptapod B Logograms: Literature Notes

_Research notes for adding a 4-slot ternary word glyph (dot / radial tick / crescent) inside each concept arc, then fine-tuning a vision encoder + decoder on ~5k–10k synthetic (image → words + rules) pairs._

**Claim key:** **[P]** = result reported by a paper/preprint; **[I]** = my inference or recommendation; **[L]** = measured from this repo (`word_glyphs.py`, `heptapod_renderer.py`, `Dataset/pairs.jsonl`), not from literature. Dates: literature through 2026; a few 2026 preprints are flagged as such.

## 0. Bottom line

- **[L]** The current 1024 px geometry gives marks only **3.7–5.6 px at 224 input**, 6.4–9.6 px at 384, and 7.5–11.2 px at 448. At 224 the tick is ~1.6 px thick and the crescent stroke is sub-pixel (~0.9 px): the word code is effectively destroyed before the encoder sees it.
- **[P/I]** CLIP ViT-B/32 at 224 has 32 px patches and only 49 tokens; a 4–5 px mark is 1/6–1/8 of one patch. This is the wrong regime for compositional mark reading. Use a 16 px-patch encoder at **384–448 px**, enlarge marks to **~0.09R**, and read codes from **local arc/lane tokens**, not only a global embedding.
- **[L/I]** The corpus averages 2.78 concepts/image. 10k images ≈ 27.8k word instances ≈ **~570 per word** (current 1k images ≈ 57/word). With a localized per-arc decoder, 5k–10k is plausibly enough for ≥90% word accuracy; with a global 49-way head at 224 it is probably not.
- **[I]** The 4-slot ternary alphabet is a sane choice (81 codes, 49 words + OOV = 50 used, ~1.6× slack, 1.585 bits/mark) and is more compact than a 9-dot raster. It has no error correction: current base-3 codes put 160/1176 word pairs at Hamming distance 1, so **per-slot accuracy must be ≥97.5%** for 90% full-word accuracy if slot errors are independent. Reassigning codes is optional but cheap insurance.
- **[L/I]** Biggest non-resolution risks: word marks reuse the same shapes as rule features (crescents, droplets); the crescent is currently drawn in absolute image orientation while the tick is radial; a circular glyph has no natural slot-0 anchor under rotation; and arc geometry/length may leak word identity, letting the model “read” words without using the word glyph. Add explicit counterfactual checks for the last one.

---

## 1. Reading synthetic, invented, and ancient glyphs with ML

**What the literature actually solves.** Most “ancient script” ML is supervised glyph classification/localization, not decipherment of an unknown mapping. Decipherment work learns a latent symbol-to-symbol alignment across a known related language; ours is the easier supervised case (we know every code and every label). **[I]**

- **Ugaritic and Linear B.** Luo, Cao & Barzilay (ACL 2019) use a neural model plus minimum-cost flow for cognate identification without parallel data, improving Ugaritic by 5.5 points and reporting the first automatic Linear B results (84.7% Linear B, 67.3% Linear B/names). Their inventories are 30/23 and 70/28 symbols — comparable in size to our 49 words. **[P]** [S1]
- **Egyptian hieroglyphs.** CNN/transfer-learning classifiers are strong on a fixed inventory: Barucci et al. (IEEE Access 2021) report extremely high classification rates with a custom GlyphNet. A later metric-learning pipeline reports 95.9% balanced accuracy on 140 classes, while an end-to-end CNN falls from 93.9% (140 classes) to 70.7% (222 classes) and 54.8% on unseen pages — class coverage and domain shift hurt more than raw architecture. **[P]** [S2]
- **Maya glyphs.** Can et al. (ACM JOCCH 2018) get 70.3% average accuracy on a hard 150-class classification task with CNN transfer learning, explicitly noting the small amount of cultural-heritage shape data. **[P]** [S3]
- **Indus seals.** Palaniappan & Adhikari (2017) build a CNN pipeline that localizes text regions and classifies graphemes from seal photographs; the hard parts are region segmentation and broken/noisy artifacts, not the final softmax. **[P]** [S4]
- **Synthetic data for ancient scripts.** “Deep Aramaic” (2023) trains on synthetically generated script images and reports 94.4% test accuracy, arguing synthetic data can unlock damaged-script classification. This is the closest analogue to our setup: we control the renderer, so synthetic→test gap should be near zero if the test images come from the same renderer. **[P/I]** [S5]
- **CAPTCHA-style glyph recognition.** The Recursive Cortical Network (George et al., Science 2017) needed only **five clean examples per character** and reached 94.3% character-level accuracy on reCAPTCHA (66.6% full-string), with strong transfer across CAPTCHA styles. A 2023 few-shot study reports >90% average character accuracy in 5-shot and 10-shot CAPTCHA tasks. CAPTCHAs are noisy, distorted, and adversarial; our clean synthetic marks should need no more data per symbol. **[P/I]** [S6][S7]
- **Invented glyphs.** Neural Glyph (Park et al., 2020) trains a generator and classifier to communicate via visual symbols without human glyph data; it is evidence that discrete symbol systems can be learned end-to-end, but not evidence about OCR accuracy. “Visual cryptography” (Naor–Shamir) is secret sharing, not a recognition method and not transferable here. **[P/I]** [S8][S9]

**Takeaway for us:** glyph classification is a well-trodden supervised problem; the literature offers little excuse for poor accuracy except insufficient pixels, insufficient examples for rare classes, and distribution shift. The hard part in this project is the *visual code and the decoder interface*, not decipherment. **[I]**

## 2. Compositional visual languages, slot codes, and structured scenes

- **Disentangled / discrete representations.** β-VAE (Higgins et al., ICLR 2017) shows that a pressure for factorized latents can recover independent generative factors; VQ-VAE (van den Oord et al., 2017) learns discrete codebook tokens and warns about codebook collapse/dead codes. SCAN (2017) associates disentangled visual concepts with discrete symbol sequences. **[P]** [S10][S11][S12]
- **Object-centric slots.** Slot Attention (Locatello et al., NeurIPS 2020) maps a feature grid to a set of permutation-equivariant slots and generalizes to unseen compositions. It is a natural fit if we want the model to discover “arc + lane + rule” entities without hard-coded boxes. **[P]** [S13]
- **Emergent communication.** Referential games with symbolic/pixel input (Lazaridou et al., ICLR 2018; Choi et al., 2018) show that structured input promotes structured, sometimes compositional, discrete messages. This supports the intuition that a factorized 4-slot code is easier to learn than an arbitrary 49-way visual blob. **[P/I]** [S14][S15]
- **Structured scenes and programs.** CLEVR (Johnson et al., CVPR 2017) established compositional vision-language diagnostics; Ellis et al. (NeurIPS 2018) infer graphics programs from hand drawings by combining a neural proposal with symbolic search. These are precedents for parsing an image into a latent program/grammar rather than a flat class. **[P]** [S16][S17]

**What to borrow:** our lexicon is already a known, supervised generative grammar (4 slots × 3 states, plus rule features). Unsupervised disentanglement is unnecessary. Use **factorized slot losses** (4×3-way) as an auxiliary target alongside the word-level loss; use **Slot Attention or learned arc queries** only for the localization/binding step, not to discover the alphabet. **[I]**

## 3. Vision-encoder resolution limits for small marks

**Patch arithmetic (fixed-resolution ViTs).** CLIP ViT-B/32 splits 224 px into 7×7 = 49 tokens of 32×32 px; ViT-B/16 gives 14×14 = 196 tokens of 16×16 px. At 448, B/16 gives 28×28 = 784 tokens; at 384, 24×24 = 576. Smaller patches improve accuracy at higher compute (ViT; FlexiViT; NaViT makes resolution/aspect native). **[P/I]** [S18][S19][S20][S21]

**CLIP is weak on small details.** DetailCLIP (2022) measures “effective scale sensitivity”: CLIP text-image retrieval on LVIS drops monotonically as the allowed maximum object area shrinks (Recall@1 8.63% → 3.98% from 100% to 1% area cap). On their CLEVR-DS small-object subset, full-image CLIP-B/32 reaches **3.18%** Recall@1 vs **29.30%** when given object-covering crops. This is the clearest quantitative warning for our 224 full-image setup. **[P]** [S22]

**CLIP-style encoders have blind spots.** MMVP (Tong et al., 2024) collects “CLIP-blind pairs” that CLIP embeddings confuse despite being visually distinct; BlindTest (Rahmanzadehgervi et al., 2024) finds VLMs fail on simple geometric tasks (overlap, line intersections, circled letters), across resolutions and line widths. Crucially, linear probes show the vision encoder contains the needed information; the language model/decoder fails to extract it, and prompting/thinking does not fix it. **[P]** [S23][S24]

**Higher-res / finer-patch options exist.** SigLIP 2 (2025) provides base/16 checkpoints at 224/256/384/512 px (e.g., base/16-384 = 576 tokens) with stronger localization/dense features and a NaFlex dynamic-resolution variant; SigLIP originally used 16 px patches. Qwen2.5-VL uses native-resolution/dynamic tiling, which is why VLM OCR is strong on large text but does not by itself guarantee tiny-detail fidelity. For a CLIP-style drop-in on DirectML, **SigLIP 2 base/16 at 384–512** is the most direct upgrade over CLIP-B/32. **[P/I]** [S25][S26][S27]

**Rule of thumb for marks.** I would treat **≥8 px** as the absolute floor for a 3-class shape, **12 px** as workable, and **≥16 px** as safe for crescent-vs-dot-vs-tick at 384–448. Prefer at least **one patch per mark** for a ViT; half a patch is borderline because the patch embedding compresses the region into one vector and self-attention cannot recover within-patch layout. This explains why a B/32 at 512 (still 32 px patches) is less promising than B/16 at 384–448. **[I]**

## 4. Few-shot / low-data learning of symbol mappings

- **One-shot glyph learning.** On Omniglot’s 20-way one-shot classification, Bayesian Program Learning achieves 3.3% error (near human 4.5%), while Prototypical Networks reach 13.7% and Simple ConvNet 13.5%. These are *novel* symbols with one example. Our 49 symbols are fixed and we can generate hundreds of examples each, so we are far outside the few-shot regime. **[P/I]** [S28][S29]
- **Few-shot with CLIP.** Tip-Adapter (ECCV 2022) adapts a frozen CLIP with a non-parametric cache and reports gains at 1, 2, 4, 8, and 16 shots across 11 datasets. Useful if we add new words later and do not want to retrain the encoder; not a substitute for resolving 4 px marks. **[P/I]** [S30]
- **Synthetic data scaling.** “Scaling Laws of Synthetic Images” (2023) finds power-law scaling as synthetic images increase, but in supervised settings synthetic data is generally less sample-efficient than real data, with exceptions. “Diversify, Don’t Fine-Tune” (2023) sustains improvement up to 6× synthetic data and reports ~+10% accuracy when adding 2× synthetic data to 100 real images/class. Both study generative-model images of natural objects; our renderer is exact, so the realistic-data gap is much smaller and scaling should be cleaner. **[P/I]** [S31][S32]
- **Imbalance.** Kang et al. (ICLR 2020) find instance-balanced sampling gives the best representations in long-tailed recognition, and classifier rebalancing (cRT) recovers tail performance; joint backbone fine-tuning with class balancing is worse. Our current word frequencies already vary ~4.8× (fire 105 vs say/give 22 in 1k images). Use natural sampling for representation, then a balanced sampler or logit-adjusted head for the final word decoder. **[P/I/L]** [S33]

**Expected data per word.** No paper gives a number for this exact task. **[I]** For a localized per-arc classifier with adequate pixels: 100–300 instances per word is a conservative range for ≥90% top-1; direct 49-way heads likely need ≥300/word, while factorized 4×3 heads need far less because each slot-symbol class sees thousands of examples. With 2.78 arcs/image, 10k images yields ~567/word and 5k yields ~284/word, so **target 10k** and check rare-word support explicitly.

## 5. Reading text in images: what transfers, what does not

- **CRNN + CTC.** CRNN resizes a word/line crop to height 32 px and uses CNN + BiLSTM + CTC for alignment-free sequence decoding. TextZoom (ECCV 2020) notes 32 px as the customary recognizer height and finds accuracy does not increase much above it; its real low-res pairs go down to 8–16 px height, where recognition degrades. TrOCR replaces CNN+CTC with a ViT encoder + autoregressive decoder pre-trained on large synthetic text; SVTRv2 (2024) argues CTC still beats encoder-decoder STR models when properly trained. CRNN remains a very strong small-data baseline: on 60k synthetic Manchu word images it reached 99.8% word accuracy, better than fine-tuned VLMs. **[P]** [S34][S35][S36][S37][S38]
- **Per-character pixels.** Scene-text line height of 32 px usually means roughly 10–16 px per Latin character, but those are complex 26-class+ glyphs in a monotonic horizontal line. Our marks are only **three shapes**, fixed count (4), arranged along an arc. They should be easier than text *if* each shape gets ~8–12 px. **[I]**
- **CTC vs slot reading.** CTC assumes a monotonic 1-D sequence with a canonical start. A ring has no start, and slot order is meaningful (a cyclic shift changes the word). CTC would require a marker arc/start angle and would still be awkward for unordered “which words are present” output. **[I]** Use CTC only if the task is reformulated as “read arc tokens clockwise from a START arc”; otherwise use per-arc classification or set prediction.

## 6. VLMs on synthetic symbols and unfamiliar scripts

- **JZ-Glyph (ACL 2026)** is the closest VLM study: zero-shot Jianzi recognition as vision-to-sequence prediction of compositional component sequences, fine-tuned on **synthetic** manuscript-style glyphs. Default backbone Qwen3-VL-8B, LoRA, synthetic-only training, 5 epochs, LR 2e-4. It reaches **63.02% sequence accuracy on real Jianzi** (+35.11 over Gemini-3-Pro), while frozen models score below ~21% and **hallucinate familiar Chinese characters**; a legality prior re-ranks structurally invalid outputs. This supports synthetic-only adaptation and also shows the ceiling on real domain shift. **[P]** [S39]
- **GlotOCR Bench (2026 preprint)** evaluates OCR over 158 Unicode scripts. Models exceed 75% on Latin but the strongest falls to **7.7%** on 148 low-resource/unfamiliar scripts; the main failure is **cross-script hallucination into “attractor” scripts** rather than abstention. A novel synthetic script is the extreme low-resource case. **[P]** [S40]
- **PanGlyph (2026 preprint)** fine-tunes both vision tower and LM with LoRA on **1,000 synthetic pages per script (75k pages)** to teach new scripts; it reports that tuning the vision tower is necessary for new scripts and that this can cost some prior reading ability. **[P]** [S41]
- **Manchu (2025/2026)** fine-tunes LLaMA-3.2-11B and Qwen2.5-VL 3B/7B with LoRA on both towers on **60k synthetic word images**. CRNN gets 99.8% word accuracy on synthetic validation, while all VLMs show systematic confusions among visually similar vowels — close script familiarity is not enough. **[P]** [S38]
- **BlindTest** reinforces the mechanism: the vision encoder may retain small-detail information that the LM fails to verbalize, and prompting/thinking models do not close the gap. **[P]** [S24]

**Verdict [I]:** do not make a 7–8B VLM the primary reader for a 49-word, 4-slot code on a 20 GB RX 7900 XT. A frozen VLM is likely to hallucinate plausible words/arcs; LoRA on synthetic data helps (JZ-Glyph) but needs many synthetic examples and still trails specialized OCR in the low-resource studies. A small high-res encoder + structured decoder is cheaper and matches the output structure. A VLM is a reasonable **second-stage semantic prior** or baseline, not the slot reader.

---

## 7. Actionable recommendations for our lexicon

### 7.1 Fix mark geometry before changing the model

**[L]** Current geometry at 1024 px: `R = 0.348 × 1024 ≈ 356 px`; mark sizes are defined as fractions of R in `word_glyphs.py`; slot spacing is 0.14 rad (≈45 px at 1024).

| Training input | Scale vs 1024 | dot Ø | tick L × W | crescent Ø / stroke | B/32 patch | B/16 patch |
|---|---:|---:|---:|---:|---:|---:|
| 224 | 0.219 | 3.7 px | 4.7 × 1.6 px | 5.6 / 0.9 px | 32 px | 16 px |
| 384 | 0.375 | 6.4 px | 8.0 × 2.7 px | 9.6 / 1.6 px | 32 px | 16 px |
| 448 | 0.438 | 7.5 px | 9.4 × 3.1 px | 11.2 / 1.9 px | 32 px | 16 px |

- **[I]** Enlarge word marks to **~0.085–0.095R equivalent diameter** (dot radius ~0.043R, tick length ~0.09R with total thickness ~0.028–0.032R, crescent outer diameter ~0.09R with ~0.020R stroke). At 448 this gives **~13–15 px marks**; at 384, ~11–12 px; at 224, ~6–7 px (still marginal). Do not just raise render resolution: after resizing, only the mark/R ratio matters.
- **[I]** Current slot pitch is ~0.127R of arc at lane radius. A 0.09R mark leaves only ~0.037R gap, which ink bleed can close. If the shortest concept arc allows, widen `SLOT_OFFSETS` to about ±0.25 and ±0.085 rad (0.17 rad pitch ≈ 0.154R) or scale offsets to the arc's angular span. Audit the minimum arc span before doing this; current fixed ±0.21 rad may already clip short arcs.
- **[I]** Validate after **ink bleed, noise, and anti-aliasing**, not on clean glyphs. The effective visible mark is larger and blurrier than the nominal shape. Keep at least a 3–4 px gap between adjacent marks at the target input resolution.

### 7.2 Encoder / input resolution

- **Do not rely on CLIP ViT-B/32 at 224 for the word task.** It is acceptable as an overview/rule-feature encoder and as the current rule probe baseline, but the word marks are below its patch resolution. **[I]**
- **Minimum recommended:** CLIP ViT-B/16 (or SigLIP 2 base/16) at **384×384** with marks enlarged to ≥0.09R. This gives 576 tokens, 16 px patches, and ~11–12 px marks. **[I]**
- **Preferred:** the same encoder at **448×448** (784 tokens, ~13–15 px marks), or SigLIP 2 base/16 at 512 (or its NaFlex dynamic-resolution variant at 448) if DirectML memory allows. At 512, marks are ~15–16 px, but sequence length is 1024 tokens. **[I]**
- **If 224 is non-negotiable:** do not resize the whole 1024 image to 224 and hope. Add a **lane crop/tile path**: detect/segment thick arcs at low resolution, crop each lane region at native 1024 (marks ~17–21 px, already more pixels than a full-image 448 resize gives), encode each crop at 96–128 px, and read slots with a small CNN/transformer. A full-image tiling approach (as in DetailCLIP’s complete-cover idea) also works but adds inference cost. **[I/P]**
- **Training practicality on 20 GB / torch-directml:** freeze most of the encoder and train the last transformer block(s) + decoder, or use LoRA; cache frozen features if the encoder is frozen. Full fine-tuning a B/16 at 448 is the expensive path, not the first experiment. **[I]**

### 7.3 Decoder design

Recommended architecture, in order of value: **[I]**

1. **Arc tokenization.** From patch tokens, produce one query token per concept arc. Options: (a) a lightweight arc detector/segmenter on the overview, then ROI-align lane features; (b) Slot Attention / cross-attention with learned arc queries; (c) if training metadata includes arc center/radius/angle, use geometric queries for an oracle upper bound. The decoder must know *which* slots belong to *which* arc; a global embedding cannot bind them.
2. **Per-arc word head.** For each arc token, predict 49-way word logits (CE). In parallel, predict **4 × 3 slot logits** (12 outputs, CE per slot) as an auxiliary loss and for diagnostics. At inference, compare direct word argmax with the word obtained by decoding 4 slot argmaxes; disagreements are a useful uncertainty signal, and unused-code outputs flag errors.
3. **Set output for words and rules.** The image contains a variable number of arcs (1–5 here), so use set prediction (DETR-style Hungarian matching) or multi-label sigmoid heads. A global **49-word multi-label BCE head** on pooled features is a good cheap baseline (`word_probe.py` already is this), but expect it to underperform once codes overlap spatially and at low resolution.
4. **Do not make CTC the primary decoder.** Only use it if you add a start marker and output a clockwise sequence of arc tokens. It adds a canonical-start requirement that the circular design otherwise avoids.

A useful diagnostic ladder: (i) oracle lane crop (96×96) → 4×3 small CNN; (ii) full image at 448 with the same encoder and arc queries; (iii) full image at 384; (iv) global multi-label head. If (i) cannot reach ≥99% per-slot accuracy, no full-image model will reach 90% word accuracy. **[I]**

### 7.4 Data scale, balance, and shortcut-proof evaluation

- **Target 10k images.** With current stats (2.78 arcs/image), 10k gives ~27.8k word instances, ~567/word; 5k gives ~284/word. For ≥90% per-word recall with a direct 49-way per-arc head, aim for **≥300 training instances of every word**; if a word has <200, oversample or generate targeted images. **[L/I]**
- **Keep a real held-out split and a counterfactual split.** (a) Normal held-out images. (b) **Code-swap test**: render the same arc geometry/weights/rules with a different word's code (and the same code on different arcs), then check word accuracy. If accuracy collapses on (b), the model was using arc length/position/rule context as a shortcut rather than reading the word glyph. **[I]**
- **Train with decoupled factors.** Vary arc angle/length/weight and code independently; if the word-code mapping is fixed per word, add images where arc geometry is randomized (or swap codes among arcs during training) so word identity cannot be inferred from the arc alone. **[I/L]**
- **Balance the decoder, not necessarily the encoder.** Use natural sampling for the encoder, then class-balanced sampling or logit adjustment for the per-arc word head. Check per-word recall, not just micro accuracy; rare words (`say`, `give`, `help`, `choose`, `solve`) are the likely <90% cases. **[I/P]**
- **Include the OOV/absent case deliberately.** In the current code OOV is `[2,2,2,2]` and 49–79 are unused. If OOV never appears in evaluation, drop it from the label set; if it can appear, include examples and expect it to be confused with all-crescent combinations. Likewise include “no arc / no word” negatives if the decoder proposes arcs. **[L/I]**

### 7.5 Is 4-slot ternary (81 codes) sane?

**Yes for 49 words, with caveats.** **[I]**

- 50 used codewords (49 words + OOV) of 81 → 1.62× headroom; 6.34 bits vs 5.64 bits needed for 49. Each ternary mark carries 1.585 bits vs 1 bit for a binary dot, so 4 ternary marks carry 6.34 bits — the same capacity as 7 binary dots, in 4 positions.
- A raster/dot-grid code needs at least 9 binary marks for 49 codes (8 bits = 256, 9 bits = 512) and more lane area; at our pixel budget that is worse than 4 ternary marks. A 4×4 binary raster (16 bits) could add strong ECC but would be 4× more marks and far harder at 224–448. Keep the 4-slot ternary.
- **No ECC.** With per-slot accuracy `p` and independent errors, full-word accuracy ≈ `p⁴`: p=0.95 → 81.5%; p=0.975 → 90.3%; p=0.99 → 96.1%; p=0.995 → 98.0%. So the target is **≥97.5% per-slot**, or direct word-level error correction from context; a 49-way head can recover some slot errors but will also invent valid words on slot errors.
- **Current codebook is the naive one.** `word_code()` is base-3 encoding of alphabetical indices; consecutive words (e.g., answer=0000, arrive=0001) differ in exactly one slot. There are **160/1176 word pairs at Hamming distance 1** (161/1225 including OOV). A quick greedy assignment using one ternary parity class plus 23 additional codewords cuts that to 92/1225 in my calculation. The maximum number of length-4 ternary codewords with pairwise distance ≥2 is 27, so at 50 codewords distance-1 pairs are unavoidable; minimizing them is still worthwhile. If regenerating images is cheap, remap codes; if not, rely on ≥97.5% per-slot accuracy. **[L/I]**
- If a clean-sheet redesign were allowed, 7 ternary slots would allow a distance-3 codebook (e.g., a shortened ternary Hamming code) large enough for 50 words, but 75% more marks is the wrong trade at low resolution. A 10-bit raster with ECC would likewise cost more pixels than it saves. **[I]**

### 7.6 Pitfalls that will bite specifically here

- **Word marks vs rule features.** The word code uses dots, radial strokes, and crescents; the rule vocabulary already uses droplets, focus/inner crescents (R10/21/25), and thick arcs. They occupy the same inner radial zone (`0.72R–0.96R`) and the current “midpoint gap” is only 0.07 rad from the nearest slots. A model can learn “crescent = rule 10” or merge a droplet into a slot. **Fix [I]:** enforce a hard exclusion annulus/angular guard around each lane slot at render time; add a thin, consistent “rail” or bracket around the four slots (a delimiter no rule feature has); log collisions; train with rule features independently on/off and evaluate rule-off/word-on and word-off/rule-on images separately.
- **Absolute vs relative shape orientation.** `draw_word_glyph` draws the crescent with PIL `arc(..., start=40, end=320)` in absolute image coordinates, while the tick is radial. If whole logograms are rotated, the crescent’s opening relative to the lane changes. Make every symbol orientation relative to the local (radial, tangential) frame, or make symbols fully rotation-invariant. Do not apply random mirror flips to a chiral code. **[L/I]**
- **Slot order on a ring.** Rotation of the whole glyph rotates the lane; slot 0 is only defined relative to the arc midpoint/start. Train with a convention (e.g., slots ordered clockwise along the arc, anchored at the arc's clockwise start) and do not augment in a way that cyclically shifts codes without changing labels. If using 360° random rotation, generate labels by construction from the rotated geometry, not by reusing the unrotated label. **[I]**
- **Arc identity leakage.** A thick arc per concept plus distinct weights/lengths can make word identity predictable from arc geometry even with the word glyph occluded. Include a **word-glyph-ablated control** (render word marks blank but keep arcs): if the model still scores above chance, you are measuring arc/prior leakage. **[I]**
- **Ink physics.** At 448, a 0.09R mark is only ~14 px; a 1–2 px Gaussian bleed changes the dot/crescent distinction. Tune ink bleed and blur augmentations around the actual renderer distribution, and test with blur at test time, not just clean train. **[I/L]**
- **Class imbalance and empty labels.** 49 words with natural language frequencies are imbalanced; presence labels are sparse (mean ~2.78 positive words/image). Use per-word thresholds tuned on validation for the multi-label baseline; for the per-arc head use balanced sampling and report macro/per-word recall. **[L/I]**

### 7.7 Minimal experiment plan

1. **Oracle-lane sanity check:** crop each arc lane at native 1024 (or render at 224/384/448 directly), resize to 96×96, train a 4×3 small CNN on the 4 slots. Target ≥99% per-slot, ≥96% full-word. If this fails, fix mark size/separation, not the encoder. **[I]**
2. **Render a geometry sweep at 448:** mark scale 0.06R, 0.075R, 0.09R; slot pitch 0.14 vs 0.17 rad; with/without 2 px blur. Measure per-slot accuracy on a fixed seed-7 split. Pick the smallest geometry that hits ≥98% per-slot. **[I]**
3. **Full-image encoder comparison:** CLIP-B/32@224 baseline (current), CLIP-B/16@384, CLIP-B/16@448, SigLIP2-base/16@384/512 (if DirectML-compatible), each with the same per-arc decoder. Report per-slot, per-word recall, exact word-set accuracy, and rule micro/macro F1. **[I]**
4. **Scale test:** 1k → 5k → 10k images with the best encoder; fit per-word recall vs instances/word; confirm rare words reach ≥90%. **[I]**
5. **Counterfactual test:** code-swapped and word-ablated renders; report accuracy drop. This is the evidence that the model reads words rather than arcs. **[I]**

---

## Sources

- [S1] Luo, Cao & Barzilay, _Neural Decipherment via Minimum-Cost Flow: From Ugaritic to Linear B_ (ACL 2019). https://arxiv.org/abs/1906.06718
- [S2] Barucci et al., _A Deep Learning Approach to Ancient Egyptian Hieroglyphs Classification_ (IEEE Access 2021). https://doi.org/10.1109/ACCESS.2021.3110082 ; class-coverage follow-up: https://arxiv.org/html/2512.24197v1
- [S3] Can et al., _How to Tell Ancient Signs Apart? Recognizing and Visualizing Maya Glyphs with CNNs_ (ACM JOCCH 2018). https://infoscience.epfl.ch/entities/publication/09761b9f-00e9-4f3b-ad9c-dd5118123ffb
- [S4] Palaniappan & Adhikari, _Deep Learning the Indus Script_ (2017). https://arxiv.org/abs/1702.00523
- [S5] _Deep Aramaic: Towards a Synthetic Data Paradigm Enabling Machine Learning in Epigraphy_ (2023). https://arxiv.org/abs/2310.07310
- [S6] George et al., _A generative vision model that trains with high data efficiency and breaks text-based CAPTCHAs_ (Science 2017). https://doi.org/10.1126/science.aag2612
- [S7] _Few-shot learning in realistic settings for text CAPTCHA recognition_ (Neural Computing and Applications 2023). https://doi.org/10.1007/s00521-023-08262-0
- [S8] Park et al., _Neural Glyph without Human Data by Learning to Communicate_ (2020). https://arxiv.org/abs/2010.04402
- [S9] Naor & Shamir, _Visual Cryptography_ (EUROCRYPT 1994). https://link.springer.com/chapter/10.1007/3-540-48658-5_1
- [S10] Higgins et al., _β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework_ (ICLR 2017). https://openreview.net/forum?id=Sy2fzU9gl
- [S11] van den Oord et al., _Neural Discrete Representation Learning_ (VQ-VAE, NeurIPS 2017). https://arxiv.org/abs/1711.00937
- [S12] Higgins et al., _SCAN: Learning Abstract Hierarchical Compositional Visual Concepts_ (2017). https://arxiv.org/abs/1707.03389
- [S13] Locatello et al., _Object-Centric Learning with Slot Attention_ (NeurIPS 2020). https://arxiv.org/abs/2006.15055
- [S14] Lazaridou et al., _Emergence of Linguistic Communication from Referential Games with Symbolic and Pixel Input_ (ICLR 2018). https://arxiv.org/abs/1804.03984
- [S15] Choi et al., _Compositional Obverter Communication Learning From Raw Visual Input_ (ICLR 2018). https://arxiv.org/abs/1804.02341
- [S16] Johnson et al., _CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning_ (CVPR 2017). https://arxiv.org/abs/1612.06890
- [S17] Ellis et al., _Learning to Infer Graphics Programs from Hand-Drawn Images_ (NeurIPS 2018). https://arxiv.org/abs/1707.09627
- [S18] Dosovitskiy et al., _An Image is Worth 16x16 Words_ (ViT, ICLR 2021). https://arxiv.org/abs/2010.11929
- [S19] Beyer et al., _FlexiViT: One Model for All Patch Sizes_ (CVPR 2023). https://arxiv.org/abs/2212.08013
- [S20] Dehghani et al., _Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution_ (NeurIPS 2023). https://arxiv.org/abs/2307.06304
- [S21] Radford et al., _Learning Transferable Visual Models From Natural Language Supervision_ (CLIP, ICML 2021). https://arxiv.org/abs/2103.00020
- [S22] Zhang et al., _DetailCLIP: Injecting Image Details into CLIP's Feature Space_ (2022). https://arxiv.org/abs/2208.14649
- [S23] Tong et al., _Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs_ (MMVP, CVPR 2024). https://arxiv.org/abs/2401.06209
- [S24] Rahmanzadehgervi et al., _Vision Language Models Are Blind_ (ACCV 2024; extended 2025). https://arxiv.org/abs/2407.06581
- [S25] Tschannen et al., _SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features_ (2025). https://arxiv.org/abs/2502.14786
- [S26] Zhai et al., _Sigmoid Loss for Language Image Pre-Training_ (SigLIP, ICCV 2023). https://arxiv.org/abs/2303.15343
- [S27] Qwen Team, _Qwen2.5-VL Technical Report_ (2025). https://arxiv.org/abs/2502.13923 ; Qwen2-VL: https://arxiv.org/abs/2409.12191
- [S28] Lake, Salakhutdinov & Tenenbaum, _Human-level concept learning through probabilistic program induction_ (Science 2015). https://doi.org/10.1126/science.aab3050
- [S29] Lake, Salakhutdinov & Tenenbaum, _The Omniglot challenge: a 3-year progress report_ (2019). https://arxiv.org/abs/1902.03477
- [S30] Zhang et al., _Tip-Adapter: Training-Free Adaption of CLIP for Few-Shot Classification_ (ECCV 2022). https://arxiv.org/abs/2207.09519
- [S31] Fan et al., _Scaling Laws of Synthetic Images for Model Training_ (2023). https://arxiv.org/abs/2312.04567
- [S32] _Diversify, Don't Fine-Tune: Scaling Up Visual Recognition Training with Synthetic Images_ (2023/2024). https://arxiv.org/abs/2312.02253
- [S33] Kang et al., _Decoupling Representation and Classifier for Long-Tailed Recognition_ (ICLR 2020). https://arxiv.org/abs/1910.09217
- [S34] Shi, Bai & Yao, _An End-to-End Trainable Neural Network for Image-based Sequence Recognition_ (CRNN, TPAMI 2017). https://arxiv.org/abs/1507.05717
- [S35] Wang et al., _Scene Text Image Super-Resolution in the Wild_ (TextZoom, ECCV 2020). https://arxiv.org/abs/2005.03341
- [S36] Li et al., _TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models_ (AAAI 2023). https://arxiv.org/abs/2109.10282
- [S37] Du et al., _SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition_ (2024). https://arxiv.org/abs/2411.15858
- [S38] _Finetuning Vision-Language Models as OCR Systems for Low-Resource Languages: A Case Study of Manchu_ (2025; CHR 2026). https://arxiv.org/abs/2507.06761
- [S39] Li et al., _Zero-shot Jianzi Recognition as Structured Visual Information Extraction in Open Compositional Symbolic Systems_ (ACL 2026). https://aclanthology.org/2026.acl-long.1356/ ; code: https://github.com/lizehan1999/JZ-Glyph
- [S40] Kargaran et al., _GlotOCR Bench: OCR Models Still Struggle Beyond a Handful of Unicode Scripts_ (2026 preprint). https://arxiv.org/abs/2604.12978
- [S41] _PanGlyph: Expanding VLMs to the long tail of writing systems_ (2026 preprint). https://arxiv.org/abs/2612.45915

_Local files inspected for [L] claims only: `word_glyphs.py`, `heptapod_renderer.py` (R = 0.348 × size), `Dataset/pairs.jsonl` (first 1,000 synthetic records). No project files other than this notes file were modified._
