"""Runtime bridge between the web app and the trained models (Phase 4).

The Translate box previously called the qwen2.5:14b LLM for every novel phrase
and used only geometric polar matching to read logograms.  This module wires in
the trained models:

  * local t5-small semantic compiler   (phrase -> blueprint JSON, CPU, ~1 s)
  * fine-tuned CLIP vision encoder + rule head (image -> 25 rule probabilities)
  * kNN index of dataset embeddings    (image -> nearest phrases, readback)

Heavy imports (torch / transformers / CLIP) happen lazily on first use so the
web server still starts instantly.

CLI:  python model_runtime.py --build-index    # embed Dataset/ -> vision_index.npz
"""
import os
import io
import sys
import json
import time
import base64
import threading
import urllib.request

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
T5_DIR = os.path.join(BASE_DIR, "models", "compiler_t5_small")
CKPT_ENC = os.path.join(BASE_DIR, "models", "vision_encoder_finetuned.pt")
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
INDEX_EMB = os.path.join(BASE_DIR, "vision_index.npz")
THRESH_FILE = os.path.join(BASE_DIR, "vision_thresholds.json")
CODEX_FILE = os.path.join(BASE_DIR, "codex_360.json")
CLIP_NAME = "openai/clip-vit-base-patch32"
N_RULES = 25
# Vision LLM decoder (Ollama). Was qwen2.5vl:7b; switched to qwen3.5:9b —
# newer/larger multimodal model that hallucinates less.
VLM_MODEL = os.environ.get("HEPTAPOD_VLM", "qwen3.5:9b")
OLLAMA_GENERATE = "http://localhost:11434/api/generate"

_lock = threading.RLock()
_cache = {"compiler": None, "vision": None, "index": None, "thresholds": None, "t5_words": None}


# ---------------------------------------------------------------- t5 compiler
def get_compiler():
    with _lock:
        if _cache["compiler"] is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            tok = AutoTokenizer.from_pretrained(T5_DIR)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(T5_DIR)
            mdl.eval()
            _cache["compiler"] = (mdl, tok)
        return _cache["compiler"]


def compile_local(phrase):
    """phrase -> blueprint dict via the local t5-small model; None on failure."""
    from train_compiler import predict_phrase
    mdl, tok = get_compiler()
    with _lock:
        try:
            bp = predict_phrase(mdl, tok, phrase)
        except Exception:  # noqa: BLE001 - caller falls back to the LLM
            return None
    if not isinstance(bp, dict) or not bp.get("concepts"):
        return None
    return bp


def t5_words():
    """Vocabulary of words the local t5 compiler saw in its synthetic training phrases."""
    with _lock:
        if _cache["t5_words"] is None:
            words = set()
            try:
                with open(DATASET, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r.get("source") != "synthetic":
                            continue
                        txt = r["phrase"].lower().replace("'s", " ").replace("!", " ").replace("?", " ")
                        for w in txt.split():
                            w = w.strip(".,;:!?")
                            if w:
                                words.add(w)
            except OSError:
                pass
            _cache["t5_words"] = words
        return _cache["t5_words"]


def in_t5_domain(phrase):
    """True when every word of the phrase occurred in the t5 training phrases.

    t5-small was fine-tuned only on the synthetic template grammar; arbitrary
    sentences ("I am fine") get silently garbled blueprints from it, so the web
    'auto' engine uses t5 only for phrases inside its vocabulary and sends the
    rest to the LLM compiler.
    """
    vocab = t5_words()
    txt = str(phrase or "").lower().replace("'s", " ").replace("!", " ").replace("?", " ")
    toks = [w.strip(".,;:!?") for w in txt.split()]
    toks = [w for w in toks if w]
    if not toks:
        return False
    for w in toks:
        if w in vocab:
            continue
        # tolerate regular inflection the renderer/vocab treats as root + suffix
        if w.endswith("s") and w[:-1] in vocab:
            continue
        if w.endswith("ing") and w[:-3] in vocab:
            continue
        if w.endswith("ed") and w[:-2] in vocab:
            continue
        return False
    return True


def _get_thresholds():
    """Per-rule calibrated decision thresholds (vision_thresholds.json), default 0.5."""
    with _lock:
        if _cache["thresholds"] is None:
            try:
                d = json.load(open(THRESH_FILE, encoding="utf-8"))
                _cache["thresholds"] = [float(d["rule_thresholds"][str(i + 1)]) for i in range(N_RULES)]
            except (OSError, ValueError, KeyError):
                _cache["thresholds"] = [0.5] * N_RULES
        return _cache["thresholds"]


# ---------------------------------------------------------------- vision encoder
def get_vision():
    with _lock:
        if _cache["vision"] is None:
            import torch
            import device_utils as du
            import vision_encoder as ve
            from finetune_vision import build_model
            dev = du.get_device("auto")
            model, head = build_model(0)
            ck = torch.load(CKPT_ENC, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"])
            head.load_state_dict(ck["head"])
            model = model.to(dev).eval()
            head = head.to(dev).eval()
            proc = ve.load_processor()
            _cache["vision"] = {"model": model, "head": head, "proc": proc, "dev": dev}
        return _cache["vision"]


def _get_index():
    with _lock:
        if _cache["index"] is None and os.path.exists(INDEX_EMB):
            z = np.load(INDEX_EMB)
            _cache["index"] = {"emb": z["emb"], "phrases": z["phrases"],
                               "sources": z["sources"], "ids": z["ids"]}
        return _cache["index"]


def vision_analyze(pil_img, include_neighbors=True):
    """Image -> {rules: [{id, prob}*25], active: [...], neighbors: [{phrase, score, source}]}."""
    import torch
    import vision_encoder as ve
    v = get_vision()
    with _lock, torch.no_grad():
        pv = v["proc"](images=pil_img.convert("RGB"), return_tensors="pt")["pixel_values"]
        pv = pv.to(v["dev"]).float()
        feats = ve.image_features(v["model"], pv)
        probs = torch.sigmoid(v["head"](feats))[0].cpu().numpy()
        emb = (feats / feats.norm(dim=-1, keepdim=True))[0].cpu().numpy()
    thresholds = _get_thresholds()
    rules = [{"id": int(i + 1), "prob": round(float(probs[i]), 3)} for i in range(N_RULES)]
    active = [r for r in rules if r["prob"] >= thresholds[r["id"] - 1]]
    neighbors = []
    idx = _get_index()
    if include_neighbors and idx is not None:
        sims = idx["emb"] @ emb
        order = np.argsort(-sims)[:5]
        neighbors = [{"phrase": str(idx["phrases"][j]),
                      "score": int(round(float(sims[j]) * 100)),
                      "source": str(idx["sources"][j])} for j in order]
    return {"rules": rules, "active": active, "neighbors": neighbors}


# ---------------------------------------------------------------- per-arc word reader (slot CNN)
_WORD_READER = None
SLOT_CKPT = os.path.join(BASE_DIR, "models", "slot_cnn.pt")
_WORD_REV = None


def get_word_reader():
    """Lazy-load the slot CNN trained by slot_probe.py (models/slot_cnn.pt)."""
    global _WORD_READER
    with _lock:
        if _WORD_READER is None:
            import torch
            import slot_probe as sp
            ck = torch.load(SLOT_CKPT, map_location="cpu", weights_only=False)
            model = sp.SlotCNN()
            model.load_state_dict(ck["state_dict"])
            model.eval()
            _WORD_READER = model
        return _WORD_READER


def words_decode(pil_img, tta=True):
    """Per-arc word reader: detect glyph clusters geometry-side in the word lane
    (0.72-0.82R) and read each concept's 4 ternary slots with the slot CNN.

    Returns {"n_arcs", "words": [{word, confidence, angle_deg, code}]} (or error).
    """
    import torch
    import per_arc_reader as par
    from extract_canonicals import fit_center_1024
    from word_glyphs import LEXICON, word_code
    global _WORD_REV
    img = pil_img.convert("L").resize((1024, 1024))
    inv = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
    cx, cy, R = fit_center_1024(inv > 0.5)
    centers = par.detect_glyph_centers(inv, cx, cy, R)
    if not centers:
        return {"n_arcs": 0, "words": []}
    strips = np.stack([par.lane_strip(inv, cx, cy, R, c) for c in centers])
    model = get_word_reader()
    with torch.no_grad():
        xb = torch.tensor(strips)[:, None]
        logits = model(xb)                        # (N,4,3)
        if tta:                                   # average logits over small angular/radial shifts
            for sh in (-1, 1):
                logits = logits + model(torch.roll(xb, shifts=sh, dims=3))
            for sr in (-1, 1):
                logits = logits + model(torch.roll(xb, shifts=sr, dims=2))
            logits = logits / 5.0
        probs = torch.softmax(logits, -1).numpy()
    if _WORD_REV is None:
        _WORD_REV = {tuple(word_code(w)): w for w in LEXICON}
    words = []
    for i, c in enumerate(centers):
        code = tuple(int(x) for x in probs[i].argmax(-1))
        conf = float(np.mean([probs[i][k, code[k]] for k in range(4)]))
        words.append({"word": _WORD_REV.get(code, "?"), "confidence": round(conf, 3),
                      "angle_deg": round(float(np.degrees(c)) % 360, 1), "code": list(code)})
    return {"n_arcs": len(centers), "words": words}


# ---------------------------------------------------------------- LLM decoder (qwen3.5:9b)
_codex_brief_cache = None


def _codex_brief():
    global _codex_brief_cache
    if _codex_brief_cache is None:
        try:
            d = json.load(open(CODEX_FILE, encoding="utf-8"))
            _codex_brief_cache = "\n".join(
                f"R{r.get('id')} {r.get('category')}: {r.get('visual_mechanism') or r.get('concept')}"
                for r in d)
        except (OSError, ValueError):
            _codex_brief_cache = ""
    return _codex_brief_cache


def _ensure_ollama():
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return True
    except Exception:
        pass
    try:
        import heptapod_renderer as hr
        hr._ensure_ollama_server()
        return True
    except Exception:  # noqa: BLE001
        return False


def _img_b64(pil_img, size=768):
    img = pil_img.convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def llm_decode(pil_img, measurements="", timeout=600, ground_words=None):
    """Vision-LLM decoder: qwen3.5:9b reads the logogram + calibration measurements.

    `ground_words`: if not None, the authoritative per-arc word-reader output
    (list of words, possibly empty); it replaces the LLM's echoed `words` so
    the grounding contract is deterministic.
    Returns {"model","rules","words","phrase","seen","confidence","seconds"} or {"error": ...}.
    """
    if not _ensure_ollama():
        return {"error": "ollama unavailable"}
    prompt = (
        "You are the Heptapod B decoder of a translation app. The attached image is a circular "
        "logogram (ink ring with arcs, tendrils, droplets; the center is empty).\n"
        "CODEX (rule id, category, visual mechanism):\n" + _codex_brief() + "\n\n"
        + (("CALIBRATED MEASUREMENTS from the app's vision encoder and polar matcher for this exact "
            "image (trust them as the primary evidence; use the image to double-check):\n"
            + str(measurements) + "\n\n") if measurements else "")
        + "Decode the attached logogram. Reply ONLY with JSON: "
        '{"rules": [rule ids, integers 1-25], "words": [strings], "phrase": "English phrase or empty string", '
        '"seen": "one literal sentence describing ink features you see", "confidence": 0-100}.\n'
        "Grounding rules, follow exactly:\n"
        "- If a line 'RULES ABOVE CALIBRATED THRESHOLD:' lists ids, set rules to exactly those ids. "
        "If it says none, or a line 'RULES: not available' is present, set rules to [].\n"
        "- If a line 'WORD READER' is present, set words to exactly the single-quoted words from that "
        "line in the order given, and nothing else (never add words from other lines). If it is absent, "
        "set words to [].\n"
        "- If a line 'LIBRARY PHRASE CANDIDATES' is present, set phrase to the FIRST candidate phrase "
        "(use that line only for `phrase`; never copy candidate phrase words into `words`). "
        "If it is absent, set phrase to an empty string (a novel logogram's words are not recoverable from ink).\n"
        "- 'seen' must describe the ink features literally; do not invent rule features that are not visible."
    )
    payload = {
        "model": VLM_MODEL,
        "prompt": prompt,
        "images": [_img_b64(pil_img)],
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 8192},
    }
    t0 = time.time()
    try:
        req = urllib.request.Request(OLLAMA_GENERATE, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str(data.get("response", "")).strip()
        if txt.startswith("```"):
            txt = "\n".join(l for l in txt.splitlines() if not l.strip().startswith("```")).strip()
        out = json.loads(txt)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    rules = []
    for x in out.get("rules", []) or []:
        try:
            xi = int(x)
            if 1 <= xi <= N_RULES and xi not in rules:
                rules.append(xi)
        except (TypeError, ValueError):
            pass
    words_out = []
    for w in (out.get("words", []) or []) if ground_words is None else ground_words:
        ws = str(w).strip().lower()
        if ws and ws not in words_out:
            words_out.append(ws)
    return {
        "model": VLM_MODEL,
        "rules": rules,
        "words": words_out,
        "phrase": str(out.get("phrase", "")).strip(),
        "seen": str(out.get("seen", "")).strip(),
        "confidence": out.get("confidence", None),
        "seconds": round(time.time() - t0, 1),
    }


def measurements_from_readback(rb, polar=None, words=None):
    """Text block (evidence) handed to the LLM decoder from encoder + polar data.

    Explicit labelled lines so the decoder follows them deterministically:
      RULE PROBABILITIES / RULES ABOVE CALIBRATED THRESHOLD -> `rules`
      WORD READER (per-arc slot CNN word glyphs)            -> `words`
      LIBRARY PHRASE CANDIDATES (best first)                -> `phrase`
    """
    parts = []
    if rb and not rb.get("error"):
        if rb.get("rules_ood"):
            parts.append("RULES: not available for this image (library/canonical style; "
                         "the encoder is out of domain) -> set rules to [].")
        else:
            top = sorted(rb.get("rules") or [], key=lambda r: -r["prob"])[:8]
            if top:
                parts.append("RULE PROBABILITIES (calibrated vision encoder): "
                             + ", ".join(f"R{r['id']}={r['prob']:.2f}" for r in top))
            active = rb.get("active") or []
            if active:
                parts.append("RULES ABOVE CALIBRATED THRESHOLD: "
                             + ", ".join(f"R{r['id']}" for r in active))
            else:
                parts.append("RULES ABOVE CALIBRATED THRESHOLD: none -> set rules to [].")
    word_list = []
    if isinstance(words, dict):
        word_list = [w for w in (words.get("words") or []) if isinstance(w, dict) and w.get("word")]
    if word_list:
        parts.append("WORD READER (per-arc slot CNN on the synthetic word-glyph lane, "
                     "clockwise order from 0 deg, not sentence order): "
                     + ", ".join(f"'{w['word']}' ({int(round(float(w.get('confidence', 0)) * 100))}%)"
                                 for w in word_list))
    cands = []
    if polar:
        cands = [(p["phrase"], p["score"]) for p in polar[:4]]
    elif rb and rb.get("neighbors"):
        cands = [(n["phrase"], n["score"]) for n in rb["neighbors"][:3]]
    if cands:
        parts.append("LIBRARY PHRASE CANDIDATES (best first): "
                     + ", ".join(f"'{ph}' ({s}%)" for ph, s in cands))
    return "\n".join(parts)


# ---------------------------------------------------------------- index builder
def build_index(batch=32):
    """Embed every Dataset/ image with the fine-tuned CLIP encoder -> vision_index.npz."""
    import torch
    import vision_encoder as ve
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    v = get_vision()
    emb = []
    with _lock, torch.no_grad():
        for i in range(0, len(recs), batch):
            chunk = recs[i:i + batch]
            imgs = [Image.open(os.path.join(DATASET_DIR, r["image"])).convert("RGB") for r in chunk]
            pv = v["proc"](images=imgs, return_tensors="pt")["pixel_values"].to(v["dev"]).float()
            f = ve.image_features(v["model"], pv)
            f = f / f.norm(dim=-1, keepdim=True)
            emb.append(f.cpu().numpy().astype(np.float32))
            print(f"  embedded {min(i + batch, len(recs))}/{len(recs)}", flush=True)
    E = np.concatenate(emb, axis=0)
    phrases = np.array([r["phrase"] for r in recs])
    sources = np.array([r["source"] for r in recs])
    ids = np.array([r["id"] for r in recs])
    np.savez(INDEX_EMB, emb=E, phrases=phrases, sources=sources, ids=ids)
    print(f"index -> {INDEX_EMB}: {E.shape[0]} images, dim {E.shape[1]}")
    return E


if __name__ == "__main__":
    if "--build-index" in sys.argv:
        build_index()
    else:
        print("usage: python model_runtime.py --build-index")
