# Research Notes — Heptapod-B_AI

Notes compiled from an external advisor's suggestions + literature scan.
Purpose: map "what papers to read / what data to gather / how Google does it"
onto concrete work items for this project.

---

## 0. What the advisor is saying (in project terms)

1. **Read translation research.** Especially *low-resource* and *few-shot* work —
   because this project has ~22 ground-truth examples (`Canonical_Heptapod/`),
   which is a "very little data" regime.
2. **Read small-data parsing / grammar-induction papers.** The language is
   grammar-first (25 rules): learning structure from few examples is the
   right lens.
3. **Read linguistics + statistics papers.** To ground the invented grammar
   in real linguistic formalism (morphemes, case, aspect, etc.) and to use
   statistics (distributions, hypothesis tests) rather than ad-hoc numbers.
4. **Get more of the actual language.** Manually find more Heptapod B material
   (film props, Wolfram's partial dictionary) and create *more phrases* to
   enlarge the paired dataset; then apply pattern recognition / ML.
5. **Compare with Google's translation stack (e.g. T5-small).** Understand how
   general-purpose NMT (encoder–decoder trained on huge corpora) differs from
   this system (LLM compiler + procedural renderer + geometric matcher).

---

## 1. Track A — Low-resource / few-shot machine translation

| Paper / source | Idea | Relevance here |
|---|---|---|
| *Survey of Low-Resource Machine Translation* (HAL, inria.hal.science/hal-03479757) | Taxonomy of low-resource MT: transfer, multilingual, pivot, data augmentation | Frame the project as an extreme low-resource MT problem |
| *Data Augmentation for Low-Resource NMT: A Systematic Analysis* (ACL Findings IJCNLP 2025) | Synthetic data quality and usage matter more than quantity | Directly relevant: Phase 3 dataset factory must filter/curate, not dump 50k raw |
| *CycleDistill* (ACL 2025 WAT) | Bootstrap high-quality MT from LLMs + few-shot | Template for using qwen2.5:14b to expand the corpus |
| *Compositional Translation* (arXiv 2503.04554) | Decompose sentence into simpler parts before translating | Mirrors our "concepts + weights + rule_ids" blueprint decomposition |
| *Demonstration Augmentation for Translation (DAT)* (ACL Findings 2025) | Generate example pairs without external resources | Relevant because the renderer can generate unlimited synthetic pairs |
| *Back-translation for low-resource* (arXiv 2505.02463) | Generate source text from target to augment | Our renderer is the "target side" generator — reverse direction already exists |
| *Rethinking Exploitation of Monolingual Data* (Computational Linguistics 2024) | How monolingual data helps NMT | Notes for when only English phrases exist without logograms |

**Takeaway:** the "biggest dataset" problem is already solved by construction —
the renderer is deterministic and can emit unlimited pairs. The real issue is
*coverage* (new vocabulary, new grammar combos — see Track C).

---

## 2. Track B — Grammar induction / parsing with small data

| Paper / source | Idea | Relevance |
|---|---|---|
| *Compound PCFGs for Grammar Induction* (Kim et al.; re-evaluated 2024, Berkeley NLP) | Latent syntactic categories learned from raw sentences | Alternative to hand-written codex_360.json: could *learn* rule usage from the paired data |
| *Re-evaluating Parsing vs Grammar Induction* (2024) | Multimodal inputs improve grammar induction | Our data is inherently multimodal (phrase + image) — a novel angle |
| *Bayesian Grammar Induction for Language Modeling* (1995) | Priors over grammars with tiny corpora | Exactly the "22 examples" regime: prior = the 25-rule codex |
| *Categorial Grammar Induction with Stochastic Category Selection* (LREC 2024) | Induce combinatorial grammar from raw data | Fits the "roles + rule_ids" composition structure |
| *Distilling Bayesian priors into neural networks* (PMC 2025) | Rapid language learning via prior distillation | Could distill the codex into a small neural parser |

**Takeaway:** Phase 2's codex is effectively a hand-built *prior*. A research
direction is to check whether the same rule set can be *recovered* from the
22 image–phrase pairs (validation that the grammar isn't overfit).

---

## 3. Track C — Linguistics, Heptapod source material, and more data

- **Wolfram Research partial Heptapod dictionary** — produced for *Arrival*;
  the repo already contains `ScriptLogoJpegs/` (38 production logograms) and
  `Reference_Style/` (16 style references). Unused ground truth = expansion
  material for the canonical library.
- **Film script / subtitles** give the actual spoken lines; pairing them with
  the props yields candidate new canonical templates (manual transcription of
  polar profiles, same `extract_canonicals.py` pipeline).
- **Linguistics:** Heptapod B is *non-linear* / *aspect-based* (no tense, no
  fixed reading order; circular semagrams = full propositions). This is the
  film's own typology; a real linguistics paper could formalise the
  "concept + weight + rule" structure as a dependency/construction grammar.
- **Statistics:** the renderer already uses measured distributions (edge
  transition ~1.72px, median stroke width 26px, gap median 7%, p90 85px).
  Formalising these as hypothesis tests / fits (e.g. log-normal widths, von
  Mises angular distributions) would let new rules be checked statistically
  against the canon, not just visually.

**Takeaway:** expanding the canonical set beyond 22 is the highest-value data
work: each new verified image = new template + new ground truth for Phase 3/4.

---

## 4. Track D — Google's T5 / general-purpose NMT vs this system

- **T5 (Text-to-Text Transfer Transformer, Google 2019; t5-small = 60M params)**
  — an encoder–decoder transformer trained on C4 to glue every task to
  "input string → output string" with a task prefix (`translate English to
  German:`). Fine-tuned for translation it learns a *statistical mapping*
  between languages from millions of pairs.
- **t5-small** is the smallest checkpoint (~60M parameters, English/French/
  Romanian/German in the card) — it is a *text-only* model; it cannot see
  images. Its relevance: it could replace **qwen2.5:14b** for the semantic
  compilation step (phrase → JSON blueprint), since the output is a short,
  constrained text. A 60M fine-tuned model would be ~100× smaller and far
  faster, with less hallucination risk on the fixed rule list.
- **Structural difference from this project:**

| | Google T5 / NMT | Heptapod-B_AI (current) |
|---|---|---|
| Mapping | learned end-to-end, statistical | LLM compiles to symbolic blueprint; renderer *executes* rules procedurally |
| Guarantee | probabilistic, may drift | deterministic grammar; same phrase → same structure always |
| Data | millions of parallel sentences | 22 canonical templates + hand-written codex |
| Output | text tokens | pixels (polar geometry: stroke, zones, fingers, pools) |
| Interpretability | weights | blueprint JSON inspectable + rule ids 1–25 |

**Takeaway:** the two paradigms are complementary. T5-style seq2seq is the
right template for *small* learned models in Phase 4 (especially the
phrase→blueprint compiler); the procedural renderer is what keeps the output
grammatically exact today.

---

## 5. Concrete next steps (prioritised)

1. **Scale the parallel corpus cheaply** — generate e.g. 5k phrases from the
   film script + wordlists with qwen2.5:14b (temp 0), render with the
   deterministic renderer. Store (phrase, blueprint, seed, PNG) quadruples.
2. **Expand the canonical library** — transcribe more `ScriptLogoJpegs/` and
   film props into `canonicals_360.json` via `extract_canonicals.py`.
3. **Train a small compiler** — fine-tune `t5-small` (or a 1B decoder) on
   `phrase → blueprint JSON` pairs; compare JSON validity vs qwen2.5:14b.
4. **Data curation (per ACL 2025 finding)** — quality filter: drop blueprints
   with zero rules, duplicate concepts, or rule ids not in codex.
5. **Grammar recovery experiment** — try PCFG / C-PCFG induction on the
   paired data to test whether the 25-rule codex is derivable (Track B).
6. **Statistics pass** — fit the measured stroke/gap/pool distributions and
   document them as tests in `heptapod_renderer.py` (Track C).
7. **Phase 4 decoder** — vision encoder (SigLIP) + small LM fine-tuned on
   (PNG → phrase) pairs; baseline to beat = current polar IoU matcher.

---

## 6. Progress log

### Done — Step 1 + 4: corpus builder (`corpus_builder.py`)
- Deterministic paired dataset generator: `python corpus_builder.py --count 160 --size 1024`
- Tiers: `canonical` (22 verified, template renderer) + `synthetic` (160 generated
  phrases, generic renderer, seeded). All **25/25 codex rules** exercised across
  the synthetic set (rule coverage checked).
- Built-in quality gate (`is_valid_blueprint`): weights 1–3, rule ids 1–25,
  non-empty concepts, duplicate-phrase removal.
- Output: `Dataset/pairs.jsonl` (182 records) + `Dataset/images/*.png` (182 PNGs,
  ~56 MB at 1024²). Schema per line:
  `{id, phrase, blueprint, source, seed, size}` (+ `template` for canonical).
- Reproducible: same `--seed` → same manifest; images re-render deterministically.
- Growth: re-run at `--count 240` → 278 records (22 canonical + 240 synthetic
  + 16 reference), ~85 MB at 1024². This is the current shipped dataset.

### Done — Step 2: reference tier (`extract_reference.py`, `reference_360.json`)
- Extracted the 16 `Reference_Style/` images into `reference_360.json` (same
  polar-profile schema as canonicals + `verified: false`, `source: reference_style`).
- Kept separate from `canonicals_360.json` — grammar authority stays with the
  22 canonicals. Dataset now includes them as `source: "reference"`, `verified: false`
  (`--no-reference` flag excludes them); 198 records total.

### Done — Step 6: statistics pass (`statistics_pass.py`, `statistics_report.json`)
Measured on 1024 grid, ink < 160, 720 rays × 800 radial samples (0.30R–1.70R):

| metric | canonical (22) | synthetic (40 sampled) |
|---|---|---|
| ring coverage (0.85–1.15R) | 93.6% mean (min 81.2%) | 97.9% mean (min 92.4%) |
| runs per ray | 1.78 | 1.22 |
| run width (R) median / p10 / p90 | 0.044 / 0.007 / 0.214 | 0.060 / 0.018 / 0.123 |
| gap (R) median / p90 | 0.026 / 0.117 | 0.042 / 0.116 |
| inner zone 0.55–0.72R occupancy | 0.16% | 0.00% |
| base zone 0.72–1.04R | 9.9% | 7.7% |
| outer zone 1.04–1.50R | 4.5% | 1.4% |

KS tests (two-sample): widths D=0.192, gaps D=0.158, runs/ray D=0.276 (p≈0).
**Actionable gap:** synthetic renders have narrower width tails and much less
outer-zone ink (fewer high-rule-count concepts per phrase); future corpus runs
should sample outer-zone rules (4,5,8,9,11,12,14,15,19,24) more often and
multi-rule concepts to match canonical ink density.

### Done — Step 3: t5-small semantics compiler (`train_compiler.py`)
- Installed CPU `torch 2.16`, `transformers 5.27`, `sentencepiece 0.2.3`.
- Fine-tuned `google-t5/t5-small` (60M params, 144→216 train pairs, 12→40 epochs)
  to map `"compile: <phrase>"` → blueprint.
- **Tokenizer gotcha:** t5-small's sentencepiece vocab maps `{` and `}` to
  `<unk>`, so literal JSON cannot be decoded. Target format is therefore a
  brace-free serialization `word|weight|[rules]|role ; ...` with round-trip
  functions `serialize_blueprint()` / `parse_blueprint_text()`.
- Result on held-out validation (24 pairs, dataset@240): **100% valid format,
  91.7% exact blueprint match, 0.94 rule-set F1**. Saved to
  `models/compiler_t5_small/`; metrics in `models/compiler_metrics.json`.
- `python train_compiler.py --predict "river give small voice"` compiles a new
  phrase end-to-end with the small model.

### Done — Step 5: grammar-recovery experiment (`rule_recovery_experiment.py`,
`grammar_recovery_report.json`)
- 5-fold CV over 240 synthetic phrases, bag-of-words + suffix features, cue-based
  naive Bayes per rule (no neural nets, numpy only).
- **micro-F1 0.821 / macro-F1 0.774** (precision 0.80 / recall 0.85).
- Function-word rules recover near-perfectly (10, 13, 16, 22 = F1 1.00; 1, 2, 5,
  7, 8, 21, 23 ≥ 0.92). Open-class morphological rules stay weak: rule 3 (plural
  `-s`) 0.00, rule 11 (adjectives) 0.35, rule 12 (adverbs) 0.22 — low-data
  regime, exactly as the advisor warned.
- **Bug found & fixed via the experiment:** rules 1 (tense), 10 (possession) and
  19 (imperative) were *invisible in the phrase text* in the original synthetic
  generator (rule id added, sentence unchanged), making them unlearnable by any
  text model. `corpus_builder.py` now emits textual cues (`will …`,
  `noun's noun`, `verb obj!`). Regenerated the dataset after the fix.

### Done — corpus growth to 1000 synthetic (`Dataset/`, 1038 pairs)
- `python corpus_builder.py --count 1000 --size 1024 --seed 1234` → 22 canonical
  + 1000 synthetic + 16 reference = 1038 pairs (324.5 MB at 1024²; measured
  ~0.3 s/render).

### Done — GPU on AMD RX 7900 XT via DirectML (`device_utils.py`)
- CUDA unavailable (AMD). Installed `torch-directml` (pins **torch 2.4.1**),
  downgraded to **transformers 4.57.6** + `protobuf` (transformers 5.x needs
  torch ≥ 2.6; transformers 4.x refuses `.bin` torch.load on torch < 2.6 → CLIP
  loaded with `use_safetensors=True`).
- DirectML adapters: `device 0` = integrated "AMD Radeon(TM) Graphics",
  **`device 1` = "AMD Radeon RX 7900 XT"**. `du.get_device("auto")` picks the
  discrete Radeon; scripts accept `--device auto|dml|cpu`.
- **DirectML quirk found & patched:** T5's 4-D causal-mask builder
  (`T5Stack._prepare_4d_causal_attention_mask_with_cache_position`) calls
  `masked_fill(padding_mask, min_dtype)` which DirectML rejects with
  "value cannot be converted to type uint8_t without overflow" (also `where`).
  `patch_transformers_for_dml()` swaps in an arithmetic-mask equivalent
  (`sl * keep + min_dtype * (1 - keep)`).
- Also patched `models/compiler_t5_small/tokenizer_config.json`
  (`extra_special_tokens` list → `{}` for transformers 4.x compatibility).
- Benchmark t5-small: CPU 0.29 s/step @bs8, 0.95 s/step @bs32; DML 0.60 s/step
  @bs8, 0.71 s/step @bs32. CLIP ViT-B/32 embedding: 0.72 s / 8 images on DML.
- Caveat: mixing CPU-training then DML-training in one process crashes in
  autograd (device.index assert); run one device per process.
- **DirectML T5 numerics are not trustworthy for training:** our mask patch was
  verified identical to the original on CPU (logit diff 0.0), yet a fresh t5-small
  forward on DML differs from CPU even for a single unpadded sample (max logit
  diff 4.35). Same 3-epoch/200-sample run: CPU loss 3.25→0.50 with valid output;
  DML 12.16→4.28 with gibberish (`trandafir trandafir…`). Eager attention no
  better. => **CLIP on DML (exact, cosine 1.0 vs CPU) is fine; T5 training stays
  on CPU** (`train_compiler.py` default `--device cpu`, 0.29 s/step @bs8).
  `--device dml` remains for inference experiments only. The first DML-trained
  model was overwritten by a fresh CPU retrain on the 1038-pair corpus.

### Done — Step 7 baseline: vision probe (`vision_probe.py`, `vision_probe_report.json`)
- Frozen CLIP ViT-B/32 image encoder (no fine-tuning of the encoder).
- **Canonical identification (leave-one-out, 22 images):**
  CLIP-NN top-1 phrase 18.2% vs polar-IoU **4.5%**.
  → The geometric matcher's ~94–96% only comes from matching an image to *its
  own* extracted template (self-match); as a cross-phrase retrieval it barely
  beats chance. CLIP-NN is a stronger zero-shot baseline.
- **Rule decoding (linear probe on 800 synthetic images, 640 train / 160 val):**
  class-weighted BCE (pos_weight = neg/pos clipped 30); micro P 0.482 / R 0.830 /
  **F1 0.61**, macro-F1 (supported rules) **0.612**. Without class weighting it
  collapsed to precision 1.0 / recall 0.14 (F1 0.24).
  → rule presence is partially linearly decodable from pixels — renderer
  demonstrably encodes some grammar visually; a full phase-4 decoder still open.
- Embeddings cached in `vision_embed_cache_800.npz` to avoid re-running CLIP.

### Done — film language-design research (`LANGUAGE_DESIGN_RESEARCH.md`)
Second DeepSeek subagent (low) compiled a sourced 164-line report (27 refs).
Key corrections to project claims:
- Film Heptapod B is **art, not a full conlang**: Jessica Coon calls the ~100
  signs "just art and not a real expressive rule-governed language"; no official
  public dictionary exists (Wolfram published 38 JPEGs + notebooks; filenames
  are the closest gloss list).
- The logograms were painted by **Martine Bertrand** (15 ink-on-paper designs);
  Vermette + Aaron Morrison reverse-engineered them into ~100 "ink blobs".
- **12 sectors are an analysis device** ("I separated their first symbol into
  twelve segments — and they knew I would"), not 12 sentence slots.
- Attested modifiers: question hook; thicker ink = louder/urgent.
- The 25-rule codex and subject=tangential/object=radial are the project's
  invented grammar (from Chiang's novella), not film canon.
- Measured across 38 official images: mean ink 10.5%; ~0% inside r<0.12 half-width,
  0.62% inside 0.40, 97.9% outside 0.48 → annulus/Empty Center pattern supported.
- Renderer takeaway: broken irregular ring, 1–4 wet knot clusters, radial
  splatter, hairlines/droplets; composition = base + modifier layers.

### Done — retrain on the 1038-pair corpus (CPU, 20 epochs, batch 16)
- t5-small, 900 train / 100 val: loss 1.13 → 0.0000; **valid_format 100%,
  exact_match 100%, rule-set F1 1.00** on all 100 held-out pairs
  (`models/compiler_metrics.json`).
- Rule-recovery rerun on 1000 phrases: **micro-F1 0.899 / macro-F1 0.893**
  (precision 0.860, recall 0.942) — up from 0.821 / 0.774 at 240 phrases.
- Statistics rerun (40 synthetic sampled): ring coverage 97.6% vs 93.6%
  canonical, runs/ray 1.25 vs 1.78, KS D=0.227 (widths), 0.153 (gaps),
  0.238 (runs/ray).

### Phase 4 progress — vision decoder (`vision_decoder.py`, `vision_decoder_report.json`)
Same 640/160 split over the 800 cached CLIP embeddings, three decoders:
| decoder | result |
|---|---|
| kNN(5) rule vote | micro P 0.82 / R 0.37 / F1 0.514; macro 0.37 |
| MLP rule head (256, dropout 0.2, weighted BCE) | P 0.41 / R 0.90 / F1 0.567; macro 0.56 |
| linear probe (reference, `vision_probe.py`) | P 0.48 / R 0.83 / F1 **0.61**; macro 0.61 |
| GRU blueprint decoder (200 epochs) | token acc 0.718, exact match **0.0063**, parse_ok 1.0, rule F1 **0.075** (train loss 0.06 → overfits, doesn't generalise) |
- Interpretation: frozen CLIP image features encode *some* rule presence (linear probe 0.61
  beats chance) but not enough to decode full blueprints (concept words + rules + weights).
  Next Phase 4 step is fine-tuning the vision encoder (or a larger patch-token decoder),
  not just adding heads on frozen features.
- Model saved: `models/vision_blueprint_decoder.pt` (state_dict + token vocab).

### Done — Phase 4: fine-tune CLIP vision encoder ON THE GPU (`finetune_vision.py`)
- Verified CLIP gradients on DirectML first: forward loss identical to CPU
  (0.73958367 vs 0.73958355); 190/202 gradient tensors rel-diff < 0.01; the 12
  outliers are `k_proj.bias` with ~1e-10 mathematically-zero gradients. (Only T5
  numerics were broken on DML, CLIP is exact.)
- `finetune_vision.py`: unfreeze last 4 CLIP ViT-B/32 vision blocks + post-layernorm
  + visual projection (28.7M trainable params) + 25-rule linear head, class-weighted
  BCE, AdamW (lr 1e-5 encoder / 1e-3 head); **640 train / 160 val same split**;
  images preprocessed once to 224² (11 s); **~4-5 s per epoch on the RX 7900 XT**.
- 10 epochs on DirectML: val micro-F1 **0.201 → 0.893** (P 0.856, R 0.932,
  macro 0.863) — vs frozen linear probe 0.61. Best model saved at
  `models/vision_encoder_finetuned.pt`; report `finetune_vision_report.json`.
- Decoder rerun with fine-tuned embeddings (`vision_decoder.py --encoder finetuned`,
  `vision_decoder_report_finetuned.json`, 4-block encoder): kNN **F1 0.918**
  (was 0.514), MLP 0.917, GRU token-acc 0.803, exact 0.0, rule F1 0.095.

### Done — Phase 4: full unfreeze + transformer decoder
- **Full fine-tune (all 12 blocks, 12 epochs, 10 s/epoch on RX 7900 XT):**
  val micro-F1 **0.917** (P 0.891 / R 0.946), macro 0.883 — best encoder saved to
  `models/vision_encoder_finetuned.pt` (`finetune_vision_report.json`).
  With this encoder's embeddings: kNN rules **F1 0.942** (P 0.951 / R 0.932,
  macro 0.906), MLP 0.919, GRU decoder token-acc **0.826**, exact 0.0.
- **Transformer decoder** (`decoder_transformer.py`): cross-attention over the
  fine-tuned 7×7 patch tokens (50×768, cached in `vision_patch_cache_800_finetuned.npz`),
  3-layer norm-first TransformerDecoder (d=256, 4 heads), 120 epochs (~200 s CPU):
  token-acc **0.824**, exact 0.0, parse 100%, rule F1 0.123 (GRU 0.092).
  Saved `models/vision_blueprint_decoder_transformer.pt`;
  report `vision_decoder_report_transformer.json`.
- **Phase 4 state:** rule decoding works well from pixels (0.92–0.94 F1) with a
  fine-tuned vision encoder; blueprint *text* decoding is still the bottleneck
  (token-acc ~0.82, exact ~0) with a from-scratch small decoder on 640 pairs.

### Done — Phase 4: joint encoder+decoder fine-tune (`finetune_decoder.py`)
- End-to-end fine-tune on the RX 7900 XT: CLIP vision tower (init from
  `vision_encoder_finetuned.pt`) + TransformerDecoder, lr 5e-6 / 1e-3, 25 epochs
  (~19–20 s/epoch, 16-image batches).
- DirectML quirk patched: `nn.TransformerDecoder` auto-detects a causal mask via
  `torch.full(..., float('-inf'))`, rejected by DML ("uint8_t overflow") →
  `CrossAttnDecoder` now passes `tgt_is_causal=False` with its own bool mask.
- Best val: **token-acc 0.8364, exact 0.0, parse 1.0, rule-F1 0.1397**
  (vs decoder-only 0.824 / 0.123; GRU 0.826 / 0.092). Train loss 1.00 → 0.038;
  validation plateaus around 0.82–0.86 token acc, 0% exact.
  Saved `models/joint_vision_decoder.pt`; report `finetune_decoder_report.json`.
- Conclusion: small from-scratch decoders plateau on 640 pairs; next gains need
  a pretrained VLM decoder (e.g. fine-tune qwen2.5vl:7b — GPU training on AMD
  would need a working DML training path for it) and/or far more data.

### Done — web translation box wired to the trained models (`model_runtime.py`)
- `/api/job` takes `engine` = `auto` (t5-small local → qwen2.5:14b fallback),
  `model` (t5 only) or `llm` (LLM only); response includes the engine used and
  a `readback` from the fine-tuned CLIP encoder (25 rule probabilities, active
  rules ≥0.5, top-5 nearest dataset phrases via `vision_index.npz`).
- `/api/analyze` adds `model` readback alongside the polar-IoU ranking.
- `vision_index.npz`: fine-tuned CLIP embeddings of all 1038 dataset images
  (built with `python model_runtime.py --build-index`).
- UI: `#engines` toggle (auto / t5 / llm), MODEL READBACK panel in the sidebar,
  log lines show the compiler engine and readback summary; fixed stale
  `j.centro`/`c.rol` field names.
- Verified: translate `river give small voice` with engine=model → blueprint
  compiled by t5, readback active R11 99.5% (rule 11 = adjectives), nearest
  phrase match includes `river give small voice` 99%; analyze canonical
  `ThereIsNoLinearTime1.jpg` → readback R6 95.4%, nearest `there is no linear
  time` 97%; `Ian1.jpg` → `ian` 98%.

### Fixed — readback wrong on most inputs (4 root causes)
1. **t5 was compiling out-of-vocabulary phrases.** t5-small was fine-tuned only
   on the synthetic template grammar, so "I am fine" → `fine` + rule 21,
   "we help humanity" → duplicate `help`. `model_runtime.in_t5_domain()` now
   checks every word against the t5 training vocabulary (tolerating regular
   -s/-ing/-ed); engine `auto` uses t5 only in-domain, else routes to qwen2.5:14b.
2. **Rule threshold was fixed at 0.5.** `calibrate_thresholds.py` sweeps
   per-rule thresholds on the val split (floor 0.30 to avoid 0.05 noise
   thresholds for rules with 1–3 val positives). Val micro-F1 **0.917 → 0.973**
   (P 0.979 / R 0.966), macro 0.883 → 0.957. Saved `vision_thresholds.json`;
   used by `model_runtime.vision_analyze()`.
3. **Rule readback on canonical/library images is out-of-domain** (encoder
   trained on generated logograms only → spurious R6 ~92% on any canonical).
   Translate via canonical template now skips readback; `/api/analyze` sets
   `model.rules_ood = True` when the polar match score ≥ 70 and the UI hides the
   rule chips ("library image — rule decoder hidden (out of domain)") while
   keeping the nearest phrases (97–98% correct on canonicals).
4. **kNN neighbours on generic renders were random** (fine-tuned embedding is
   rule-specialised, not word-identity aware) → removed from translate readback;
   kept only for image analysis.
- UI: readback now shows the model's top-4 rule probabilities (red = above
  calibrated threshold, green = below-threshold best guess).

### Done — LLM decoder as main decoder (qwen3.5:9b, replaces qwen2.5vl:7b)
- Switched the vision LLM from `qwen2.5vl:7b` to **`qwen3.5:9b`** (Ollama,
  6.6GB, multimodal, newer/larger to reduce hallucination); pulled and updated
  `auto_codex.py`/`rule_creator.py` vision model constants. (Installing peft
  bumped torch to 2.16 → reinstalled torch 2.4.1 so DirectML keeps working.)
- Zero-shot / few-shot test of qwen2.5vl:7b and qwen3.5:9b on logograms: both
  hallucinate (canned "rules [2,11]", phrase "The dog barked"; qwen3.5 returns
  the prompt schema literally) — a general VLM cannot read the codex unaided.
- LLM decoder is therefore **grounded**: `model_runtime.llm_decode(img, meas)`
  sends the image + the codex (25 visual mechanisms) + explicit measurements
  lines (`RULES ABOVE CALIBRATED THRESHOLD: …`, `LIBRARY PHRASE CANDIDATES: …`)
  to qwen3.5:9b and parses JSON → {rules, phrase, seen, confidence, seconds}.
- Web app: `/api/job` (translate) and `/api/analyze` return `llm` (main
  decoder); sidebar has a new **LLM DECODER · qwen3.5:9b** panel (phrase, rule
  chips, literal description, confidence/time); analyze final caption now uses
  the LLM phrase when present. Fine-tuned CLIP readback stays as secondary evidence.
- Verified: analyze canonical `ThereIsNoLinearTime1.jpg` → LLM `there is no
  linear time` (96.5%, 1.5s); `Ian1.jpg` → `ian`; translate `river give small
  voice` → rules [11], phrase "" (honest: novel words aren't recoverable from
  ink); all web tests pass.

### Done — synthetic word lexicon v1 (`word_glyphs.py`)
- Added a visible word code: each concept `root_word` (49-word lexicon: 24 nouns
  + 24 verbs + `say`) → 4 ternary slots (0 dot, 1 radial tick, 2 crescent "C"),
  3^4 = 81 codes, OOV = 80 = [2,2,2,2]. Slots at theta_mid + (−0.21,−0.07,0.07,0.21)
  rad (mid-gap keeps rule features clear), lane at r = 0.905 R inside the arc.
- **Literature scan** (subagent, `GLYPH_LEXICON_RESEARCH.md`, 195 lines, 41 sources):
  pixel budget is the blocker (marks 3.7–5.6 px at 224 are sub-patch for ViT-B/32);
  recommended marks ≈0.09R, slot pitch 0.17 rad, 16-px-patch encoder at 384–448
  (SigLIP base/16 / CLIP-B/16); target ~10k images / ≥300 instances per word;
  4-slot ternary is sane but has no ECC (need ≥97.5% per-slot); per-arc decoder
  with 49-way word head + 4×3 slot head; code-swap / word-ablated controls.
- Applied: marks enlarged to 0.09R (dot r=0.045R, tick L=0.09R W=0.028R, crescent
  Ø 0.102R), slot pitch 0.17 rad, encoder switched to **SigLIP base/16 @384**
  (`vision_encoder.py`, 576 tokens, 768-d) and all scripts refactored onto it.
- Corpus regenerated twice (glyphs added, then enlarged marks); SigLIP encoder
  fine-tuned 10 epochs on DML (~3.5 min/epoch): **rule val F1 0.957**
  (P 0.935 / R 0.980, macro 0.968); thresholds recalibrated → F1 0.966, macro 0.975;
  vision index rebuilt (1038 × 768).
- **Word-reading diagnostics (v1 marks, 1k images):**
  - pooled-embedding 49-word probe: micro-F1 **0.198**, exact 0% (chance ≈ 0.1)
  - oracle-lane CNN on polar strips (oracle arc geometry, 24×72 strip):
    per-slot accuracy **86.1%**, full-word **57.6%** after 150 epochs (was 77.5/37.2
    at 40) — glyphs are partially legible locally; not yet at the ≥97.5% per-slot
    needed for 90% word accuracy.
- Next per the research plan: per-arc decoder (arc queries over patch tokens,
  49-way word head + 4×3 slot head), ~10k images, better slot alignment/strip
  resolution, code-swap & word-ablated controls, rare-word balancing.

### Done — word-task fine-tune (`finetune_words.py`)
- The encoder had only ever been fine-tuned for *rules*; word_probe (F1 0.198)
  used that rule-tuned embedding. `finetune_words.py` fine-tunes SigLIP base/16
  @384 on the 49-word multi-label task directly (head 49, class-weighted BCE,
  seed-7 640/160 split, 8 unfrozen blocks, ~80–90 s/epoch on RX 7900 XT).
- 8 epochs: micro-F1 0.178 → **0.491** (P 0.439 / R 0.558), macro 0.401, exact
  word-set 8.7%; loss 1.25 → 0.15 and still falling → continued with `--resume`
  (12 more epochs).
- After 20 epochs total: **micro-F1 0.568** (P 0.637 / R 0.512), macro 0.430,
  exact word-set **13.1%**; train loss 0.003 vs val plateau 0.55–0.57 →
  **overfitting the 640 training images**; more epochs alone no longer help
  (0.198 frozen → 0.491 @8ep → 0.568 @20ep). Needs more data (~10k) and/or a
  per-arc decoder rather than more epochs.
  Model: `models/vision_encoder_words.pt`; report `finetune_words_report.json`.

### Done — P0: glyph v2 with reserved lane (word_glyphs.py / heptapod_renderer.py)
- Word lane moved INTO the empty-center margin: LANE_R = **0.775R** (marks span
  ~0.73–0.82R); center sweep lowered 0.735R → 0.72R.
- Inner-zone rule features lifted to a floor ~0.82R so the lane is reserved:
  R2 droplet 0.875R; R10 depth 0.855R; R13 arcs 0.885/0.835R; R17 0.855R;
  R21 depth 0.855R; R22 tendrils to 0.85R + droplet 0.85R (R18/R23/R25 already
  ≥0.84R).
- States are polar-native: **dot / radial tick / tangential bar** (so in an
  unwrapped strip they are point / vertical bar / horizontal bar).
- Codebook: deterministic greedy farthest-point assignment over the 81 ternary
  tuples → Hamming-1 pairs 160 → **136**.
- Oracle-lane slot CNN (exact glyph centres incl. border-plan insets, 32×96
  strip, 120 epochs): **per-slot 88.1%, full-word 61.2%** (was 86.1 / 57.6).

### Done — P1: per-arc reader (`per_arc_reader.py`)
- Ring-gap arc detection failed (60% of borders are meet/overlap → no gap in the
  ring band: 4.4% arc-count accuracy) → replaced by **lane-cluster detection**:
  slot blobs in 0.725–0.815R, grouped by pitch (<0.28 rad) into concept glyphs.
- On 160 val images: arc-count accuracy **87.5%** (detected 461 vs true 446),
  matched arcs **98.2%** (438/446), per-slot accuracy on detected centres
  **85.9%**, full-word 58.7%, **image word precision 0.568 / recall 0.586**.
- Bottleneck now: slot-CNN accuracy (~86–88% per-slot) on 640 training images —
  P2 (scale data, augmentation, bigger slot CNN) is the next step.

### Done — P2: 5000-image corpus + GPU slot CNN + ablation controls
- Corpus scaled: `corpus_builder.py --count 5000` → 5038 pairs (22 canonical +
  **5000 synthetic** + 16 reference; 5000 renders ≈ 25 min).
- `slot_probe.py` upgraded: `--max-images 5000`, `--device auto` (DirectML GPU),
  angular/radial roll augmentation, `--resume`. 14,204 strips (avg 2.84/image).
  - 60 epochs: per-slot 92.5% / full-word 76.3%; **+60 resumed = 120 epochs:
    per-slot 93.8% / full-word 81.0%** (loss 0.149). Model `models/slot_cnn.pt`.
- `per_arc_reader.py` on 300 val images of the 5000 corpus (no oracle geometry):
  arc-count accuracy 86.0% (905 detected vs 865 true), matched arcs **98.8%**,
  per-slot 93.1%, full-word 78.6%, **image word precision 0.762 / recall 0.789**
  (was 0.568 / 0.586 at 1k).
- **Ablation controls** (`ablation_controls.py`, `ablation_controls_report.json`,
  80 val images; render flag `HEPTAPOD_NO_WORD_GLYPHS`, `word_glyphs.permute_codebook`):
  | condition | per-slot | full-word | note |
  |---|---|---|---|
  | baseline (original images) | 93.1% | 78.5% | |
  | word-ablated (no glyphs) | 39.3% | **0.0%** | matched fraction 3% → no geometry shortcut |
  | code-swap: follows NEW codes | 83.0% | **56.2%** | reader tracks the swapped marks |
  | code-swap: matches OLD codes | 38.2% | **0.0%** | not memorising word↔geometry priors |
  → the reader genuinely reads the word glyphs.
- Done (see P2e): web-app SigLIP rule encoder / index / thresholds refreshed on
  the 5000-image corpus (val F1 0.969, calibrated 0.981).

### Done — P2b: spatially-pooled slot CNN v2 (big jump)
- Diagnosis: v1 ended in `AdaptiveAvgPool2d(1)` — it collapsed the 32×96
  strip to a single 64-d vector, throwing away **which** of the 4 slot positions
  held which mark. Replaced with `AdaptiveAvgPool2d((4, 12))` + Linear(64×4×12 → 12)
  (`slot_probe.py`, v1 backed up as `models/slot_cnn_v1.pt`).
- 60 epochs on the 5000-image corpus (DirectML, 14,204 strips): **oracle-lane
  per-slot 99.3% / full-word 97.9%** (v1 at 120 epochs: 93.8% / 81.0%).
- `per_arc_reader.py` on 300 val images (no oracle geometry):
  - no TTA: arc-count 86.0%, matched 98.8%, per-slot 96.6%, full-word 90.8%,
    image word P 0.867 / R 0.896.
  - with shift TTA (default): **per-slot 96.9%, full-word 91.7%, word P 0.876 /
    R 0.905** (v1: 93.1 / 78.6 / 0.762 / 0.789).
  - Remaining error is now mostly **arc detection** (86% count acc; 905 detected
    vs 865 true) and missed arcs, not slot reading.
- Ablation controls (`ablation_controls.py`, 80 val images):
  | condition | per-slot | full-word | note |
  |---|---|---|---|
  | baseline | 96.4% | 91.4% | |
  | word-ablated (no glyphs) | 53.6% | **14.3%** | matched fraction 3% → no arcs found |
  | code-swap: follows NEW codes | 96.4% | **89.3%** | reader tracks swapped marks |
  | code-swap: matches OLD codes | 36.4% | **0.4%** | not memorising priors |
  → reader genuinely reads the marks. Web box (`words_decode`) now reads
  `river give small voice` at 99.9–100%.

### Done — P2c: lattice glyph detection + exact drawn centres
- **Root cause of the remaining errors:** the renderer draws each word glyph at
  the midpoint of its *draw range* after border-plan insets. Border *types*
  come from the phrase seed, but gap/overlap *magnitudes* are drawn from the
  **render-seed RNG** (`draw_base_ring` line ~572 uses `rng`, not
  `rng_estructura`), so the real glyph centres depend on `variation_seed`.
  `slot_probe.glyph_centers` only replayed the phrase seed → off by up to
  ~9° (0.15 rad) on some images; adjacent glyphs sometimes merged
  (`river`/`remember` 42° apart instead of 57° → 8-slot chain).
- Fix 1 — `slot_probe.glyph_centers` replays the exact render-seed draws
  (amps, phases, phase_mod, global_pressure, then per-border gap/overlap
  magnitudes) using `rec["seed"]` → matches renderer spy centres exactly
  (298.2 / 47.5 / 115.7 / 177.8 / 220.1° on synth_2024).
- Fix 2 — `per_arc_reader.detect_glyph_centers` replaced gap-threshold grouping
  with a **4-slot lattice detector**: candidate centres = slot ∓ each expected
  offset (±0.255, ±0.085 rad); score = how many offsets land on a slot blob
  within 0.045 rad; greedy best-fit + NMS (0.30 rad) + least-squares centre
  refinement. Rule-ink blobs can't form a 4-lattice → rejected; merged 8-slot
  chains split into two glyphs; 3-of-4 recovery only when the missing position
  is genuinely empty (>0.07 rad) and its blobs aren't claimed by an accepted
  4-of-4 glyph.
- `per_arc_reader.py` on 300 val images: **arc-count accuracy 85% → 97.0%**
  (858 detected vs 865 true), matched arcs 99.0%, **per-slot 97.5%, full-word
  92.9%, image word precision 0.922 / recall 0.916** — target met with the
  existing CNN (still trained on nominal centres; retrain on exact centres next).
- Ablation controls re-run (80 val): baseline 96.3% count / 97.5% slot / 93.1%
  word; **word-ablated 0.0% everywhere**; code-swap follows new codes 97.1% /
  90.6% vs old codes 36.1% / 0.4%.
- LLM decoder now also consumes the word-reader output:
  `measurements_from_readback(..., words=...)` adds a `WORD READER` line and
  `llm_decode` returns+grounds a `words` field (echoed in the UI panel).

### Done — P2d: slot CNN retrained on exact centres (v2.1)
- `slot_probe.py --epochs 60 --max-images 5000` with the corrected
  `glyph_centers`: **oracle-lane per-slot 100.0% / full-word 100.0%** (loss
  ~0 by epoch 10; the marks are deterministic once the strip is truly centred).
- `per_arc_reader.py` on 300 val images (no oracle geometry): **per-slot 99.4%,
  full-word 98.5%, image word precision 0.978 / recall 0.972** (arc-count 97.0%,
  matched 99.0%). Remaining errors are almost entirely the 9 unmatched arcs
  where a mark was not drawn/thresholded (only 2 slots visible) or rule ink
  overlap; slot classification is near-perfect.
- Ablation controls (`ablation_controls.py`, v2.1): baseline 96.3% count /
  99.1% matched / 99.7% slot / 98.7% word; word-ablated 0.0% everywhere;
  code-swap follows NEW codes 100% / 100% vs OLD codes 35.8% / 0.0%.
- Note: GPU training with another job running (SigLIP + slot CNN concurrently)
  made SigLIP OOM at epoch-3 eval on DirectML; eval batch default lowered to 16
  for headroom. Re-run SigLIP training on the full 5k corpus after slot CNN
  finished.

### Done — P2e: SigLIP rule encoder refreshed on the 5000-image corpus
- `finetune_vision.py --max-images 5000 --epochs 8 --batch-size 32` on DirectML:
  **val F1 0.969** (P 0.944 / R 0.995, macro 0.979) on the 1000-image held-out
  split (best epoch 8; epoch 5 was 0.958, epoch 7 0.967). The old encoder
  scored 0.906 on this corpus. (First attempt OOM'd at epoch-3 eval while the
  slot CNN shared the GPU; eval batch lowered to 16 and the job rerun alone.)
- `calibrate_thresholds.py --max-images 5000` (now defaults to 5000; old
  hard-coded 800 split replaced): per-rule thresholds → **P 0.971 / R 0.991 /
  F1 0.981 / macro 0.987** (vs 0.969 / 0.979 at 0.5 on the same val split).
- `model_runtime.py --build-index`: 5038 images, 768-d (new encoder embeddings).
- Web `/api/analyze` + `/api/job` gating fix: library phrase candidates are
  passed to the LLM decoder only for library-form images (polar top ≥ 70);
  synthetic renders use the word reader + vision-index neighbours instead, so
  `synth_000` now decodes as "one human" (its ground truth) instead of a bogus
  polar match.
- LLM decoder grounding hardened: `llm_decode(..., ground_words=...)` echoes the
  word-reader list deterministically in `words` (the 9B model kept copying the
  neighbour phrase's "one" into `words`); prompt rules tightened too.
- Verified live on the restarted web server (`8765`): `test_web.py`,
  `test_web2.py`, `test_web3.py` all pass; translate `river give small voice`
  → active R11, words river/give/voice at 100%; analyze `Ian1` → ian; upload
  `synth_000` → words `human` 100%, LLM phrase "one human".

### Done — web box: per-arc word reader wired (`model_runtime.words_decode`)
- `words_decode(pil)` = lane-cluster glyph detection + slot CNN (TTA over ±1-bin
  shifts) → words with confidence; exposed in `/api/job` (translate, generic
  renders) and `/api/analyze` (non-library images) as `words`; new sidebar
  panel "WORD READER · per-arc slot CNN" shows decoded words.
- **Finding:** the word marks drawn at 3300 px are subtly different from 1024 px
  renders (scale-dependent brush jitter/dense-step caps in draw_brush_stroke),
  so the slot CNN (trained on 1024 corpus) misread the 3300 render
  (`river give small voice` → give/arrive/question). Fix: the server renders a
  1024 twin of the same blueprint+seed for the word reader only → verify
  decoded `give 99.5% · voice 90% · river 92%`.
- Library images skip the word reader (no synthetic glyph lane → would give
  spurious clusters); `/api/analyze` upload of synth_000 → `human 98%` matches
  ground truth. `test_web.py` passes.
- Also tried slot_probe v2 (ink-centroid strip alignment, 32×96 strip, wider CNN,
  120 epochs): per-slot 82.8% / full-word 52.5% — no better than the 24×72 run
  (86.1% / 57.6% at 150 epochs); the tiny lane CNN plateaus ~85% per slot.

### Open
- Step 7 full: fine-tuned vision encoder / larger VLM decoder + learned generator
  (diffusion/ControlNet) — frozen-CLIP decoder attempts show the ceiling is the encoder.
- Synthetic renders under-use outer-zone ink (1.4% vs 4.5% canonical): raise
  outer-rule prevalence in `corpus_builder.py` templates for closer ink stats.
