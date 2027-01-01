# Project: Heptapod-B_AI (End-to-End Arrival Language Translator)

## 1. Project Goal
Build a 100% grammatically deterministic, visually authentic translator that converts human phrases (English/Spanish) into Heptapod B circular logograms from the movie *Arrival*.
We are using a **Neuro-Symbolic + Synthetic Dataset Pipeline**:
1. **Phase 1 (COMPLETED):** Reverse-engineered 25 continuous 360° polar coordinate grammar rules (`codex_360.json`) strictly grounded in the 22 native chamber logograms sprayed by Abbott and Costello (`Canonical_Heptapod/`).
2. **Phase 2 (CURRENT STAGE):** Build & polish `renderizador_heptapod.py`, which uses local `qwen2.5:14b` via Ollama to compile any human sentence into a JSON semantic blueprint (concepts + weights + active Rule IDs 1–25), and renders mathematically exact, movie-authentic squid-ink logograms in continuous 360° polar coordinates `(r, theta)`.
3. **Phase 3 (NEXT):** Overnight Synthetic Dataset Factory — run the verified renderer across 50,000+ English words, idioms, and quotes to generate paired `[Text <-> Heptapod B Image]` training data.
4. **Phase 4 (FINAL):** Train/fine-tune a generative model (Diffusion + ControlNet) and/or Vision-Language decoder on the synthetic dataset so the AI translates novel human phrases on demand in ~2–3 seconds locally.

## 2. Hardware & Local Environment
- **OS:** Windows 10/11
- **GPU:** AMD Radeon RX 7900 XT (20GB VRAM)
- **Local LLM Backend:** Ollama (`http://localhost:11434`) with models stored on `D:\HeptapodModels` (`$env:OLLAMA_MODELS = "D:\HeptapodModels"`).
- **Available Local Models:** `qwen2.5:14b` (Semantic Compiler / Logic) and `qwen2.5vl:7b` (Vision).
- **Installed Python Packages:** `pillow`, `numpy`, `scipy`, `ddgs`.

## 3. Folder Structure
- `Canonical_Heptapod/`: 22 verified native Heptapod B movie images (cropped to remove human production labels).
- `Reference_Style/`: 16 human-compiled/placeholder movie images (for ink style reference only).
- `codex_360.json`: Complete 25-rule continuous 360° polar grammar rulebook.
- `auto_codex.py`: Phase 1 script that generated `codex_360.json`.
- `renderizador_heptapod.py`: Phase 2 semantic compiler & polar ink renderer.
- `Logogramas_Generados/`: Output directory for rendered test logograms.

## 4. Strict Visual & Grammatical Laws
- **Empty Center Law:** Radius `r < 0.72R` MUST remain pure empty white space. Never draw central dots, spokes, or wheel radii.
- **Rotational Invariance (360° Polar Math):** No hardcoded clock hours. Sentences divide `360°` (`2*pi` radians) proportionally by concept `weight`. Modifiers attach relative to `theta_start`, `theta_mid`, and `theta_end`.
- **3 Non-Overlapping Radial Zones:**
  - `Inner_Zone` (`0.72R - 0.96R`): Negation, possession, spatial prepositions, modality, reflexives, existential markers.
  - `Base_Ring` (`0.96R - 1.04R`): Core root arcs, temporal wave oscillations, parallel strand splits (plurality/conjunctions), quotation loops, state-change pathways, focus crescents.
  - `Outer_Zone` (`1.04R - 1.40R`): Outward tendrils, forked branches, and satellite ink droplets (questions, conditionals, disjunctions, causality, adjectives, adverbs, motion, numbers, imperatives, probability).
- **Authentic Arrival Squid-Ink Aesthetic:** Logograms must form a **closed, heavy, multi-layered ink ring** (`26–42px` primary stroke + hairline satellite arcs, smooth rounded brush joints, dramatic tapering tendrils, ink pools, and multi-scale Gaussian ink-bleed diffusion)—never thin, broken wireframe lines.

## 5. Immediate Task for OpenCode
Inspect `codex_360.json`, `Canonical_Heptapod/`, and `renderizador_heptapod.py`. Fix any indentation issues and upgrade `renderizador_heptapod.py` so the rendered logograms always form a closed, dense, multi-stroke Arrival squid-ink ring matching the visual weight of `Canonical_Heptapod/`.