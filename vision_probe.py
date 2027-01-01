"""Phase 4 baseline: frozen vision-encoder probe on Heptapod images.

Two evaluations with a pretrained CLIP ViT-B/32 image encoder (no fine-tuning
of the encoder itself):

  A) Canonical identification (leave-one-out, 22 canonical images):
     nearest-neighbour in CLIP embedding space vs the project's geometric
     polar-IoU matcher (baseline to beat).

  B) Rule decoding (synthetic tier): multi-label linear probe
     embedding -> which of the 25 codex rules are present in the blueprint.
     If a simple linear probe can predict rules from pixels, the renderer is
     demonstrably encoding grammar visually (translatability check).

Writes vision_probe_report.json.

Usage:  python vision_probe.py [--max-images 800] [--epochs 300]
"""
import os
import json
import random
import argparse

import numpy as np
import torch
from torch import nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import heptapod_renderer as hr
import device_utils as du

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
REPORT = os.path.join(BASE_DIR, "vision_probe_report.json")
MODEL_NAME = "openai/clip-vit-base-patch32"
N_RULES = 25


def load_records():
    return [json.loads(l) for l in open(DATASET, encoding="utf-8")]


@torch.no_grad()
def embed_images(model, processor, paths, batch=32):
    dev = next(model.parameters()).device
    feats = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        inputs = processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        f = model.get_image_features(**inputs)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def canonical_loo_clip(E, recs):
    """Leave-one-out nearest-neighbour accuracy on canonical embeddings."""
    S = E @ E.T
    np.fill_diagonal(S, -1e9)
    nn = S.argmax(axis=1)
    acc_phrase = np.mean([recs[i]["phrase"] == recs[j]["phrase"] for i, j in enumerate(nn)])
    acc_file = np.mean([recs[i]["template"] == recs[j]["template"] for i, j in enumerate(nn)])
    return {"n": len(recs), "top1_phrase_acc": float(acc_phrase), "top1_file_acc": float(acc_file)}


def canonical_loo_polar(recs):
    """Leave-one-out top-1 phrase accuracy of the geometric polar-IoU matcher."""
    import web_server as ws
    hits = 0
    for r in recs:
        img = Image.open(os.path.join(BASE_DIR, "Canonical_Heptapod", r["template"]))
        profiles = ws._image_profile(img)
        ranking = ws._library_scores(profiles)
        top = next((x for x in ranking if x["file"] != r["template"]), None)
        if top is not None and top["phrase"] == r["phrase"]:
            hits += 1
    return {"n": len(recs), "top1_phrase_acc": hits / max(1, len(recs))}


def rule_probe(E, Y, epochs=300, seed=7, lr=0.02, wd=0.02):
    """Linear probe: embeddings -> multi-label rule presence. Returns val metrics."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    idx = list(range(len(E)))
    rng.shuffle(idx)
    n_val = max(16, int(len(E) * 0.2))
    val_idx = np.array(idx[:n_val])
    tr_idx = np.array(idx[n_val:])

    Xtr = torch.tensor(E[tr_idx], dtype=torch.float32)
    Ytr = torch.tensor(Y[tr_idx], dtype=torch.float32)
    Xva = torch.tensor(E[val_idx], dtype=torch.float32)
    Yva = Y[val_idx]

    dim = E.shape[1]
    probe = nn.Linear(dim, N_RULES)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    # Class-imbalance compensation: rules are rare (~0.9 active per image), so
    # unweighted BCE collapses to all-zero predictions. Weight positives by
    # negative/positive ratio (clipped so very rare rules do not dominate).
    pos = Ytr.sum(0)
    neg = len(Ytr) - pos
    pos_weight = torch.tensor(neg / pos.clamp(min=1.0), dtype=torch.float32).clamp(1.0, 30.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    probe.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(probe(Xtr), Ytr)
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        logits = probe(Xva).numpy()
    pred = (logits > 0).astype(int)

    tp = (pred & Yva).sum(axis=0)
    fp = (pred & (1 - Yva)).sum(axis=0)
    fn = ((1 - pred) & Yva).sum(axis=0)
    per_rule = {}
    f1s = []
    for r in range(N_RULES):
        s = int(Yva[:, r].sum())
        p = tp[r] / max(1, tp[r] + fp[r])
        rec = tp[r] / max(1, tp[r] + fn[r])
        f1 = 2 * p * rec / max(1e-9, p + rec)
        per_rule[r + 1] = {"support": s, "precision": round(float(p), 3),
                           "recall": round(float(rec), 3), "f1": round(float(f1), 3)}
        if s > 0:
            f1s.append(f1)
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = TP / max(1, TP + FP)
    mr = TP / max(1, TP + FN)
    mf1 = 2 * mp * mr / max(1e-9, mp + mr)
    return {
        "n_train": int(len(tr_idx)), "n_val": int(len(val_idx)),
        "pos_rate_val": float(Yva.mean()),
        "micro": {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf1, 3)},
        "macro_f1_supported_rules": round(float(np.mean(f1s)) if f1s else 0.0, 3),
        "per_rule": {str(k): v for k, v in per_rule.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=800, help="synthetic images to embed")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto",
                    help="auto = DirectML discrete Radeon GPU if available, else CPU")
    ap.add_argument("--recompute", action="store_true",
                    help="ignore the cached embeddings and re-run CLIP")
    args = ap.parse_args()

    recs = load_records()
    canon = [r for r in recs if r["source"] == "canonical"]
    synth = [r for r in recs if r["source"] == "synthetic"][:args.max_images]
    print(f"records: {len(recs)} | canonical {len(canon)} | synthetic used {len(synth)}")

    device = du.get_device(args.device)
    print("device:", du.device_label(device), flush=True)
    # safetensors weights: transformers 4.x refuses torch.load .bin on torch < 2.6
    model = CLIPModel.from_pretrained(MODEL_NAME, use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    cache = os.path.join(BASE_DIR, f"vision_embed_cache_{args.max_images}.npz")
    if os.path.exists(cache) and not args.recompute:
        z = np.load(cache)
        E_canon, E_syn = z["E_canon"], z["E_syn"]
        print("loaded cached embeddings:", cache)
    else:
        canon_paths = [os.path.join(BASE_DIR, "Canonical_Heptapod", r["template"]) for r in canon]
        E_canon = embed_images(model, processor, canon_paths)
        synth_paths = [os.path.join(os.path.dirname(DATASET), r["image"]) for r in synth]
        print(f"embedding {len(synth_paths)} synthetic images ...", flush=True)
        E_syn = embed_images(model, processor, synth_paths)
        np.savez(cache, E_canon=E_canon, E_syn=E_syn)

    # ---- A) canonical leave-one-out ----------------------------------------
    clip_res = canonical_loo_clip(E_canon, canon)
    print("CLIP-NN canonical LOO:", clip_res)
    polar_res = canonical_loo_polar(canon)
    print("Polar-IoU canonical LOO:", polar_res)

    # ---- B) rule linear probe on synthetic tier -----------------------------
    Y = np.zeros((len(synth), N_RULES), dtype=int)
    for i, r in enumerate(synth):
        for c in r["blueprint"]["concepts"]:
            for rid in c.get("rule_ids", []) or []:
                if 1 <= int(rid) <= N_RULES:
                    Y[i, int(rid) - 1] = 1
    probe_res = rule_probe(E_syn, Y, epochs=args.epochs)
    print("rule probe:", json.dumps({k: probe_res[k] for k in
                                     ("n_train", "n_val", "pos_rate_val", "micro",
                                      "macro_f1_supported_rules")}))

    report = {
        "model": MODEL_NAME,
        "canonical_loo": {"clip_nn": clip_res, "polar_iou": polar_res},
        "rule_probe": probe_res,
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
