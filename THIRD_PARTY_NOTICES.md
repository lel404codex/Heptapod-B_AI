# Third-Party Notices

## Wolfram Research — Arrival movie live-coding material (CC BY-NC 4.0)

The logogram images in `Canonical_Heptapod/` and `Reference_Style/`, and the
files derived from them (`canonicals_360.json`, `reference_360.json`,
`codex_360.json`), originate from:

- **Source:** WolframResearch/Arrival-Movie-Live-Coding — https://github.com/WolframResearch/Arrival-Movie-Live-Coding
  (folder `ScriptLogoJpegs/`, documents from Christopher Wolfram's live-coding
  session analysing the logograms from the 2016 film *Arrival*)
- **Credit:** Wolfram Research, Inc. / Christopher Wolfram
- **Licence:** Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
  https://creativecommons.org/licenses/by-nc/4.0/

**Changes made:** the 38 source images were cropped/renamed and split into two
subsets (`Canonical_Heptapod/` — 22 treated as grammar/style ground truth;
`Reference_Style/` — 16 used for style reference only); polar-profile templates
and the 25-rule codex were derived from them algorithmically.

**Film rights:** the underlying logograms are artwork created for the film
*Arrival* (2016). All rights in the film's artwork remain with their respective
holders. This repository is an unofficial, non-commercial research / educational
project, not affiliated with or endorsed by Wolfram Research or the film's
producers.

## Python dependencies

`numpy`, `pillow`, `scipy`, `torch`, `torch-directml`, `transformers`,
`sentencepiece`, `protobuf`, `peft` are used at runtime and keep their own
licences; none are vendored in this repository.
