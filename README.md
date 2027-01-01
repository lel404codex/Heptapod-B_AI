# Heptapod-B_AI — End-to-End *Arrival* Language Translator

Converts human phrases into movie-authentic **Heptapod B circular logograms**
(squid-ink semagrams from *Arrival*) — and reads them back — through a
deterministic neuro-symbolic pipeline, with a local web UI modelled on the
film's glass analysis board.

```
human phrase ──► semantic compiler ──► blueprint JSON ──► polar ink renderer ──► PNG
                  (qwen2.5:14b or        {concepts:[       (3300² or 1024²,
                   t5-small fine-tune)     {root_word,      deterministic grammar
                                           weight,          + seeded style)
                                           rule_ids, role}]}
PNG ──► polar profile (720 rays) ──► IoU vs 22 canonical templates ──► ranked phrases
```

## Quickstart

```bash
cd Heptapod-B_AI
python web_server.py 8765          # → http://127.0.0.1:8765
```

- **Translate** — type a phrase, choose tone (`soft` / `neutral` / `intense`)
  and compiler engine (`auto` = t5-small local → qwen2.5:14b LLM fallback,
  `t5` = local model only, `llm` = qwen2.5:14b only): staged animation
  (compile → ink synthesis → feature points → triangulation mesh → Library of
  full-phrase candidates → **MODEL READBACK**).
- **Analyze image / Canonical library** — upload or pick a logogram; gets
  feature points + polar-IoU library ranking + **LLM DECODER** panel
  (`qwen3.5:9b` reads the logogram together with the calibrated measurements:
  phrase, rules, literal description, confidence) + MODEL READBACK from the
  fine-tuned SigLIP encoder + **WORD READER** panel (per-arc slot CNN reads the
  synthetic word glyphs of generic renders; hidden for library images).
  The LLM decoder also appears after each Translate as a readback of the rendered logogram.
- Known canonical phrases render through their extracted polar template
  (IoU ~86–88% vs source JPEGs); novel phrases compile via t5-small (or the LLM).

### CLI building blocks

| Command | What it does |
|---|---|
| `python corpus_builder.py --count 1000 --size 1024` | Build `Dataset/` (paired phrase ↔ blueprint ↔ PNG) |
| `python train_compiler.py --epochs 12 --batch-size 32` | Fine-tune t5-small on phrase → blueprint (uses the RX 7900 XT) |
| `python train_compiler.py --predict "river give small voice"` | Compile a phrase with the t5 model |
| `python train_compiler.py --eval-only` | Evaluate saved t5 model |
| `python vision_probe.py --max-images 800` | Phase 4 baseline: CLIP embeddings → canonical retrieval + rule linear probe |
| `python statistics_pass.py --synthetic 40` | Measure ink geometry, KS tests vs canonicals |
| `python rule_recovery_experiment.py` | 5-fold CV: can rules be induced from phrase text? |
| `python extract_canonicals.py` | Re-extract 22 canonical polar templates |
| `python extract_reference.py` | Extract 16 unverified reference templates |

### GPU (AMD Radeon RX 7900 XT)

CUDA is not available on AMD; PyTorch runs here through **DirectML** (DirectX 12).
`device_utils.py` auto-selects the discrete Radeon.

```bash
pip install torch-directml              # pins torch==2.4.1
pip install "transformers>=4.45,<5" protobuf   # transformers 5.x needs torch>=2.6
```

- DirectML adapters: device 0 = integrated Radeon Graphics, **device 1 = RX 7900 XT**
- `python vision_probe.py` defaults to `--device auto` (DirectML GPU) — CLIP embeddings on
  DML are bit-exact vs CPU (cosine 1.0) and run at ~0.09 s/image.
- `python train_compiler.py` defaults to `--device cpu`: DirectML runs T5 forward/backward
  but its numerics diverge from CPU (single-sample logits differ by up to 4.35; 3-epoch
  training loss 4.28 vs 0.50 on CPU, outputs collapse to gibberish), so T5 training on
  DirectML is unreliable. `--device dml` is kept for inference experiments only.
- DirectML quirks handled in `device_utils.py`: T5's 4-D causal mask uses `masked_fill`
  which DirectML rejects ("uint8_t overflow"); `patch_transformers_for_dml()` swaps in an
  arithmetic-mask equivalent (verified identical to the original on CPU). CLIP needs
  `use_safetensors=True` (transformers 4.x blocks `torch.load` `.bin` on torch < 2.6).
  AdamW `lerp` falls back to CPU on DML (warning only).

## Not tracked in git (regenerate locally)

Large, regenerable artifacts are git-ignored:

- `Dataset/` — rendered images + `pairs.jsonl` (~1.5 GB for 5000 synthetic images):
  `python corpus_builder.py --count 5000 --size 1024`
- `models/` — fine-tuned weights (t5 compiler, SigLIP encoder, slot CNN, vision decoders):
  `python train_compiler.py --epochs 20 --batch-size 16`, `python finetune_vision.py --epochs 10 --unfreeze-blocks 12`,
  `python slot_probe.py --epochs 60 --max-images 5000`
- `vision_index.npz`, `vision_embed_cache*.npz` — `python model_runtime.py --build-index`
- `Generated_Logograms/` — outputs of the CLI/legacy renderers

Requires Python 3.12 with `numpy`, `pillow`, `scipy`, `torch` (2.4.1 + `torch-directml` on AMD), `transformers<5`,
`protobuf`, `sentencepiece`, and local Ollama models `qwen2.5:14b` (compiler) and `qwen3.5:9b` (vision LLM decoder).

## Project layout

| Path | Role |
|---|---|
| `heptapod_renderer.py` | Polar ink renderer (brush stamps, codex rules 1–25, arrival ink texture, canonical template replay) |
| `web_server.py` | Stdlib HTTP server: translation jobs (auto/t5/llm engines), reverse analysis, gallery, model readback |
| `web/index.html` | Single-file frontend (glass board, sectors, mesh, Library, engine toggle, model-readback panel) |
| `model_runtime.py` | Server bridge to the trained models: local t5 compiler (domain-gated), fine-tuned SigLIP readback, kNN index, **LLM decoder** (`qwen3.5:9b` via Ollama, grounded with calibrated measurements + word reader) |
| `calibrate_thresholds.py` | Per-rule threshold calibration on the 5k-corpus val split → `vision_thresholds.json` (P 0.971 / R 0.991 / F1 0.981, macro 0.987) |
| `codex_360.json` | 25 continuous-polar grammar rules (from 22 canonicals) |
| `canonicals_360.json` | 22 verified canonical polar templates |
| `reference_360.json` | 16 reference-style templates (unverified grammar) |
| `Canonical_Heptapod/` | 22 ground-truth images (grammar authority) |
| `Reference_Style/`, `ScriptLogoJpegs/` | 16 style-only images, 38 production logograms |
| `corpus_builder.py` | Phase 3 dataset generator (canonical + synthetic + reference tiers) |
| `train_compiler.py` | t5-small compiler fine-tune + predict/eval |
| `word_glyphs.py` | **Synthetic word lexicon**: 49 concept words → 4-slot ternary glyph (dot / radial tick / tangential bar, 81 codes, greedy max-distance codebook) drawn in a reserved inner lane at 0.775R |
| `vision_encoder.py` | Shared encoder config: SigLIP base/16 @384 (16-px patches, 768-d) — replaced CLIP ViT-B/32 @224 |
| `word_probe.py` / `slot_probe.py` | Lexicon experiments: pooled-embedding word probe vs oracle-lane CNN on polar strips |
| `per_arc_reader.py` | Per-arc word reader: 4-slot lattice glyph detection in the word lane (no oracle) + slot CNN → word codes (arc-count 97%, word P 0.98 / R 0.97 on 5k corpus) |
| `ablation_controls.py` | Controls: word-ablated renders (no glyphs → 0%) and code-swap renders (follows new codes) |
| `finetune_words.py` | Phase 4: fine-tune SigLIP encoder on the 49-word lexicon task (20 ep: micro-F1 0.568, exact 13.1% — overfitting 640 images; `--resume` continues training) |
| `GLYPH_LEXICON_RESEARCH.md` | Literature scan for synthetic glyph lexicons (41 sources) + actionable recommendations |
| `vision_probe.py` | Phase 4 baseline: CLIP encoder + canonical nearest-neighbour + rule linear probe |
| `vision_decoder.py` | Phase 4: kNN / MLP rule heads + GRU image→blueprint decoder on CLIP embeddings (`--encoder finetuned`) |
| `finetune_vision.py` | Phase 4: fine-tune SigLIP encoder (4 blocks) + rule head on the RX 7900 XT (DirectML); 5k corpus → val F1 0.969 (macro 0.979), calibrated 0.981 |
| `decoder_transformer.py` | Phase 4: transformer decoder (cross-attention over CLIP patch tokens) for image→blueprint tokens |
| `finetune_decoder.py` | Phase 4: joint end-to-end fine-tune (CLIP vision tower + transformer decoder) on the RX 7900 XT |
| `device_utils.py` | DirectML device selection (RX 7900 XT) + T5 mask-builder patch |
| `rule_recovery_experiment.py` | Grammar induction experiment |
| `statistics_pass.py` | Measured render statistics + KS tests |
| `Dataset/` | `pairs.jsonl` + `images/` (1038 pairs: 22 canonical, 1000 synthetic, 16 reference) |
| `models/compiler_t5_small/` | Fine-tuned t5-small (60M params) + `compiler_metrics.json` |
| `vision_probe_report.json` | CLIP-NN vs polar-IoU canonical LOO + rule-probe metrics |
| `Generated_Logograms/` | Output directory for rendered CLI/legacy files |
| `RESEARCH_NOTES.md` | Literature scan + progress log (steps 1–7 covered) |
| `LANGUAGE_DESIGN_RESEARCH.md` | How the film's logograms were actually designed (verified vs fan claims) |

## Dataset schema (`Dataset/pairs.jsonl`)

```json
{"id":"synth_000","phrase":"one human","blueprint":{"concepts":[{"root_word":"human","weight":1,"rule_ids":[15],"role":""}]},"source":"synthetic","verified":true,"seed":11234,"size":1024,"image":"images/synth_000.png"}
```

- `source`: `canonical` (22, template renderer) · `synthetic` (1000, generic renderer, all 25 rules) · `reference` (16, unverified images).
- `verified`: `true` for canonical+synthetic, `false` for reference tier.

## Key design facts

- **Deterministic grammar:** qwen2.5:14b runs at temperature 0 → same phrase, same blueprint; visual variation comes only from the renderer seed/tone.
- **Translatable:** every visible line encodes a codex rule — no decorative strands.
- **Empty Center Law:** `r < 0.72R` stays blank (matches measurement: canonicals have 0.16% ink at 0.55–0.72R).
- **Subject/object orientation:** `role="subject"` → tangential fingers; `"object"` → radial.
- **Quality:** native 3300×3300 lossless PNG (~3–4 MB) vs ~0.4–1 MB canonical JPEGs; measured edge transition ≈ canonical (~1.7 px).
- **Provenance (per `LANGUAGE_DESIGN_RESEARCH.md`):** the film's logograms are ink paintings by Martine Bertrand,
  reverse-engineered into ~100 "ink blobs" with a few attested modifiers (question hook; thicker ink = louder/urgent).
  The 25-rule codex and the subject/object geometry are this project's invented formal grammar (inspired by
  Chiang's novella), not film canon; the 12-sector grid is an analysis device, not 12 sentence slots.

## Status

- Phase 1–2: renderer, canonical templates, web UI, feature extraction, reverse analysis — **done**.
- Phase 3: corpus (1038 pairs) — **done**; t5-small compiler (100% valid / **100% exact** / 1.00 rule-F1 on 100
  held-out pairs) — **done**; grammar-recovery on 1000 phrases (micro-F1 **0.899**, macro-F1 0.893) — **done**;
  statistics pass (synthetic renders still under-use outer-zone ink: 1.4% vs 4.5%) — **done**.
- Phase 4 baseline: CLIP vision probe — canonical LOO CLIP-NN 18.2% vs polar-IoU 4.5% (the geometric matcher
  only works as a self/template match, not cross-phrase retrieval); rule linear probe micro-F1 0.61 / macro 0.61.
- Phase 4 fine-tune (on RX 7900 XT via DirectML): CLIP vision tower **all 12 blocks** + head, 12 epochs →
  **val F1 0.917** (P 0.891 / R 0.946, macro 0.883); with fine-tuned embeddings kNN rule F1 **0.942**
  (macro 0.906), MLP 0.919, GRU blueprint decoder token-acc 0.826.
- Phase 4 decoder (TransformerDecoder cross-attending to 7×7 patch tokens): token-acc 0.824, exact 0.0,
  rule F1 0.123 — blueprint text decoding remains the open bottleneck.
- Phase 4 joint fine-tune (CLIP vision tower + transformer decoder end-to-end, 25 epochs on DirectML):
  token-acc 0.836, exact 0.0, rule F1 0.140 — plateau; bigger pretrained VLM decoder / more data needed next.
- Phase 4 lexicon (P0–P2): `word_glyphs.py` 49 words × 4 ternary marks (dot / radial tick / tangential bar)
  in a reserved lane at 0.775R; 5000-image corpus; per-arc reader (`per_arc_reader.py`) detects glyphs with a
  **4-slot lattice detector** (fixed 0.17 rad pitch; rejects rule-ink blobs, splits merged neighbours) and reads
  them with a **spatially-pooled slot CNN (v2.1)** trained on the exact rendered glyph centres: **per-slot 99.4%
  / full-word 98.5% end-to-end (no oracle), oracle-lane 100% / 100%; arc-count accuracy 97.0%, matched arcs
  99.0%, word precision 0.978 / recall 0.972**; controls confirm glyph reading (word-ablated 0.0% everywhere,
  code-swap follows new codes 100% vs old 0.0%). The grounded LLM decoder (`qwen3.5:9b`) also consumes the
  word-reader output. SigLIP rule encoder refreshed on the 5k corpus: val F1 **0.969** (macro 0.979), calibrated
  thresholds **F1 0.981** (P 0.971 / R 0.991 / macro 0.987), index rebuilt (5038 images). Next: scale to 10k
  for the last ~2% and wire the grounded VLM to read directly from pixels.
- Web box wired to the models (`model_runtime.py`): Translate can run on the local t5 compiler (auto/`t5`/`llm`
  engine toggle), and every Translate/Analyze result shows the fine-tuned SigLIP readback (active rules + nearest
  dataset phrases). Verified: `river give small voice` → readback R11 100%, words river/give/voice; canonical
  images → 93–96% phrase match; upload `synth_000` → words human 100%, LLM phrase "one human".

## Licence

| Part | Licence |
|---|---|
| Code (`*.py`, `web/`, docs) | **MIT** — see `LICENSE` |
| Logogram images (`Canonical_Heptapod/`, `Reference_Style/`) and derived templates (`canonicals_360.json`, `reference_360.json`, `codex_360.json`) | **CC BY-NC 4.0** — see `LICENSE-ASSETS` and `THIRD_PARTY_NOTICES.md` |
| Generated outputs (`Dataset/`, rendered logograms) | CC BY-NC 4.0 when derived from the canonical templates |

The image assets originate from **WolframResearch/Arrival-Movie-Live-Coding**
(© Wolfram Research / Christopher Wolfram, CC BY-NC 4.0) and depict artwork from
the film *Arrival* (2016); all rights in the film's artwork remain with their
respective holders. This is an unofficial, non-commercial research/educational
project — not affiliated with or endorsed by Wolfram Research or the film's producers.
