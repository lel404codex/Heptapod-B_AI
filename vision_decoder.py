"""Phase 4: image -> blueprint vision decoder (frozen CLIP encoder + learned heads).

Uses the cached CLIP ViT-B/32 image embeddings of the first 800 synthetic images
(vision_embed_cache_800.npz) and compares three decoders on the same 640/160
train/val split:

  1. kNN rule prediction  - cosine nearest neighbours vote for active rules.
  2. MLP rule head        - 2-layer MLP with class-weighted BCE (vs linear probe 0.61).
  3. GRU blueprint decoder- autoregressive sequence decoder: image embedding ->
     [h0] GRU -> token-by-token blueprint ("river | 2 | [ ] | subject ; ...").
     This is a budget vision-language decoder: the encoder is frozen CLIP, the
     decoder is trained end-to-end on image -> blueprint pairs.

Outputs vision_decoder_report.json and saves models/vision_blueprint_decoder.pt.

Usage:  python vision_decoder.py [--epochs 40]
"""
import os
import sys
import json
import random
import argparse

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_compiler import serialize_blueprint, parse_blueprint_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
CACHE = os.path.join(BASE_DIR, "vision_embed_cache_800.npz")
REPORT = os.path.join(BASE_DIR, "vision_decoder_report.json")
MODEL_OUT = os.path.join(BASE_DIR, "models", "vision_blueprint_decoder.pt")
N_RULES = 25


def blueprint_tokens(bp):
    """Space-separated token form of a blueprint (parse round-trips)."""
    s = serialize_blueprint(bp)
    s = s.replace("|", " | ").replace(";", " ; ").replace("[", "[ ").replace("]", " ]")
    return s.split()


def rule_labels(recs):
    Y = np.zeros((len(recs), N_RULES), dtype=int)
    for i, r in enumerate(recs):
        for c in r["blueprint"]["concepts"]:
            for rid in c.get("rule_ids", []) or []:
                if 1 <= int(rid) <= N_RULES:
                    Y[i, int(rid) - 1] = 1
    return Y


def micro_macro(pred, Y):
    tp = (pred & Y).sum(0)
    fp = (pred & (1 - Y)).sum(0)
    fn = ((1 - pred) & Y).sum(0)
    per = []
    for r in range(N_RULES):
        p = tp[r] / max(1, tp[r] + fp[r])
        rc = tp[r] / max(1, tp[r] + fn[r])
        f1 = 2 * p * rc / max(1e-9, p + rc)
        if Y[:, r].sum() > 0:
            per.append(f1)
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = TP / max(1, TP + FP)
    mr = TP / max(1, TP + FN)
    mf1 = 2 * mp * mr / max(1e-9, mp + mr)
    return {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf1, 3),
            "macro_f1_supported_rules": round(float(np.mean(per)) if per else 0.0, 3)}


# ---------------------------------------------------------------- kNN
def knn_predict(Etr, Ytr, Eva, k=5):
    S = Eva @ Etr.T  # cosine (unit vectors)
    pred = np.zeros((len(Eva), N_RULES), dtype=int)
    for i in range(len(Eva)):
        idx = np.argsort(-S[i])[:k]
        w = np.clip(S[i, idx], 0, None)
        score = (Ytr[idx] * w[:, None]).sum(0) / max(1e-9, w.sum())
        pred[i] = (score > 0.5).astype(int)
    return pred


# ---------------------------------------------------------------- MLP head
def train_mlp(Etr, Ytr, Eva, Yva, epochs=600, hid=256, lr=1e-3, wd=1e-2, seed=7):
    torch.manual_seed(seed)
    Xtr = torch.tensor(Etr, dtype=torch.float32)
    Ttr = torch.tensor(Ytr, dtype=torch.float32)
    Xva = torch.tensor(Eva, dtype=torch.float32)
    pos = Ttr.sum(0)
    neg = len(Ttr) - pos
    pw = (neg / pos.clamp(min=1.0)).clamp(1.0, 30.0)
    net = nn.Sequential(nn.Linear(Etr.shape[1], hid), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(hid, N_RULES))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(net(Xtr), Ttr)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = (net(Xva) > 0).int().numpy()
    return pred, float(loss.detach())


# ---------------------------------------------------------------- GRU decoder
class Img2Blueprint(nn.Module):
    def __init__(self, img_dim, vocab_size, emb=64, hid=256):
        super().__init__()
        self.proj = nn.Linear(img_dim, hid)
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab_size)

    def forward(self, img, tgt_in):
        h0 = torch.tanh(self.proj(img)).unsqueeze(0)  # (1, B, H)
        out, _ = self.gru(self.emb(tgt_in), h0)
        return self.head(out)


def build_vocab(tok_lists):
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for toks in tok_lists:
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
    return vocab


def train_decoder(Etr, tok_tr, Eva, tok_va, epochs=40, batch=32, hid=256, lr=1e-3):
    torch.manual_seed(0)
    vocab = build_vocab(tok_tr)
    itos = {i: t for t, i in vocab.items()}
    pad, bos, eos = 0, 1, 2

    def enc(toks):
        ids = [bos] + [vocab[t] for t in toks] + [eos]
        return ids

    seqs_tr = [enc(t) for t in tok_tr]
    maxlen = max(len(s) for s in seqs_tr)
    Xtr = torch.zeros(len(seqs_tr), maxlen, dtype=torch.long)
    Ytr = torch.full((len(seqs_tr), maxlen), pad, dtype=torch.long)
    for i, s in enumerate(seqs_tr):
        Xtr[i, :len(s)] = torch.tensor(s)
        if len(s) > 1:
            Ytr[i, :len(s) - 1] = torch.tensor(s[1:])

    Etr_t = torch.tensor(Etr, dtype=torch.float32)
    model = Img2Blueprint(Etr.shape[1], len(vocab), emb=64, hid=hid)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss(ignore_index=pad)

    model.train()
    n = len(Etr_t)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            inp = Xtr[idx, :-1]
            tgt = Ytr[idx, :-1]
            logits = model(Etr_t[idx], inp)
            loss = lossf(logits.reshape(-1, len(vocab)), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

    # greedy decode on val
    model.eval()
    Eva_t = torch.tensor(Eva, dtype=torch.float32)
    exact = tok_acc = tok_tot = parse_ok = 0
    rule_tp = rule_fp = rule_fn = 0
    with torch.no_grad():
        for i in range(len(Eva_t)):
            img = Eva_t[i:i + 1]
            inp = torch.tensor([[bos]])
            out_toks = []
            h = torch.tanh(model.proj(img)).unsqueeze(0)
            for _ in range(maxlen):
                emb = model.emb(inp) if inp.shape[1] == 1 else model.emb(inp[:, -1:])
                if inp.shape[1] == 1:
                    o, h = model.gru(emb, h)
                else:
                    o, h = model.gru(emb, h)
                logit = model.head(o[:, -1, :])
                nxt = int(logit.argmax(-1))
                if nxt == eos or nxt == pad:
                    break
                out_toks.append(itos[nxt])
                inp = torch.cat([inp, torch.tensor([[nxt]])], dim=1)
            tgt_toks = tok_va[i]
            tok_tot += len(tgt_toks)
            # token accuracy aligned from start
            for j, t in enumerate(tgt_toks):
                if j < len(out_toks) and out_toks[j] == t:
                    tok_acc += 1
            if out_toks == tgt_toks:
                exact += 1
            try:
                got = parse_blueprint_text(" ".join(out_toks))
                want = parse_blueprint_text(" ".join(tgt_toks))
                parse_ok += 1
                gr = {(c["root_word"], r) for c in got["concepts"] for r in c["rule_ids"]}
                wr = {(c["root_word"], r) for c in want["concepts"] for r in c["rule_ids"]}
                rule_tp += len(gr & wr)
                rule_fp += len(gr - wr)
                rule_fn += len(wr - gr)
            except Exception:  # noqa: BLE001
                pass
    nval = max(1, len(tok_va))
    prec = rule_tp / max(1, rule_tp + rule_fp)
    rec = rule_tp / max(1, rule_tp + rule_fn)
    rf1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "n_train": len(tok_tr), "n_val": len(tok_va), "vocab": len(vocab),
        "epochs": epochs, "exact_match": round(exact / nval, 4),
        "token_accuracy": round(tok_acc / max(1, tok_tot), 4),
        "parse_ok_rate": round(parse_ok / nval, 4),
        "rule_set_f1": round(rf1, 4),
        "train_loss_final": round(float(loss.detach()), 4),
    }, model, vocab


def embed_finetuned(synth, dev):
    """Embed images with the fine-tuned CLIP vision encoder (models/vision_encoder_finetuned.pt)."""
    from finetune_vision import build_model, preprocess, MODEL_OUT
    import vision_encoder as ve
    cache_ft = os.path.join(BASE_DIR, "vision_embed_cache_800_finetuned.npz")
    if os.path.exists(cache_ft):
        return np.load(cache_ft)["E_syn"]
    proc = ve.load_processor()
    X = preprocess(proc, synth)
    model, _ = build_model(4)
    ckpt = torch.load(MODEL_OUT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(dev).eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            xb = X[i:i + 32].to(dev).float()
            f = ve.image_features(model, xb)
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu().numpy())
    E = np.concatenate(feats, axis=0)
    np.savez(cache_ft, E_syn=E)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--encoder", choices=["frozen", "finetuned"], default="frozen")
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:800]
    if args.encoder == "finetuned":
        dev = __import__("device_utils").get_device(args.device)
        print("encoder: fine-tuned CLIP vision tower on", dev, flush=True)
        E = embed_finetuned(synth, dev)
    else:
        E = np.load(CACHE)["E_syn"]
    assert len(E) == len(synth), (len(E), len(synth))
    Y = rule_labels(synth)
    toks = [blueprint_tokens(r["blueprint"]) for r in synth]

    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val_idx = np.array(idx[:n_val])
    tr_idx = np.array(idx[n_val:])

    # 1) kNN
    pred = knn_predict(E[tr_idx], Y[tr_idx], E[val_idx], k=5)
    print("kNN(5) rules:", micro_macro(pred, Y[val_idx]))
    knn_res = micro_macro(pred, Y[val_idx])

    # 2) MLP
    pred_mlp, loss = train_mlp(E[tr_idx], Y[tr_idx], E[val_idx], Y[val_idx])
    print("MLP rules:", micro_macro(pred_mlp, Y[val_idx]))
    mlp_res = micro_macro(pred_mlp, Y[val_idx])

    # 3) GRU blueprint decoder
    tok_tr = [toks[i] for i in tr_idx]
    tok_va = [toks[i] for i in val_idx]
    dec_res, model, vocab = train_decoder(E[tr_idx], tok_tr, E[val_idx], tok_va, epochs=args.epochs)
    print("GRU decoder:", json.dumps(dec_res))
    if args.encoder == "finetuned":
        model_out = os.path.join(BASE_DIR, "models", "vision_blueprint_decoder_finetuned.pt")
        report_path = os.path.join(BASE_DIR, "vision_decoder_report_finetuned.json")
        enc_label = "CLIP ViT-B/32 fine-tuned vision tower (DirectML)"
    else:
        model_out = MODEL_OUT
        report_path = REPORT
        enc_label = "CLIP ViT-B/32 (frozen, cached embeddings)"
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "hid": 256,
                "img_dim": E.shape[1]}, model_out)

    report = {"encoder": enc_label,
              "n_images": len(synth), "n_train": int(len(tr_idx)), "n_val": int(len(val_idx)),
              "knn_rules": knn_res, "mlp_rules": mlp_res, "gru_decoder": dec_res}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report ->", report_path)
    print("model  ->", model_out)


if __name__ == "__main__":
    main()
