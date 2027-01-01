"""Phase 4: transformer blueprint decoder with cross-attention over CLIP patch tokens.

The GRU decoder only saw the pooled 512-d image embedding (token acc 0.80, exact 0).
This decoder sees the full 7x7 patch-token grid (49 x 768 + CLS) from the fine-tuned
CLIP vision tower and attends to it with a small TransformerDecoder:

    memory = patch tokens (B, 50, 768)  ->  Linear(768 -> d)
    decoder = Embedding + learned pos, 3 norm-first TransformerDecoderLayers
              (4 heads, d=256, batch_first) with causal mask
    head    = Linear(d -> vocab) -> blueprint token sequence

Same 640/160 split as the other probes. Trains on CPU (tiny model; DirectML was
numerically untrustworthy for T5 but works for CLIP — kept CPU here for safety).

Usage:  python decoder_transformer.py [--epochs 80] [--device dml|cpu]
Saves:  models/vision_blueprint_decoder_transformer.pt
Writes: vision_decoder_report_transformer.json
"""
import os
import sys
import json
import time
import random
import argparse

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_utils as du
from train_compiler import parse_blueprint_text
from vision_decoder import blueprint_tokens
from finetune_vision import build_model, preprocess, MODEL_OUT as ENC_OUT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
PATCH_CACHE = os.path.join(BASE_DIR, "vision_patch_cache_800_finetuned.npz")
REPORT = os.path.join(BASE_DIR, "vision_decoder_report_transformer.json")
MODEL_OUT = os.path.join(BASE_DIR, "models", "vision_blueprint_decoder_transformer.pt")


def load_synth():
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    return [r for r in recs if r["source"] == "synthetic"][:800]


@torch.no_grad()
def extract_patches(synth, dev):
    if os.path.exists(PATCH_CACHE):
        z = np.load(PATCH_CACHE)
        return z["patches"]
    import vision_encoder as ve
    proc = ve.load_processor()
    X = preprocess(proc, synth)
    model, _ = build_model(12)
    ckpt = torch.load(ENC_OUT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(dev).eval()
    feats = []
    for i in range(0, len(X), 32):
        xb = X[i:i + 32].to(dev).float()
        out = model.vision_model(pixel_values=xb).last_hidden_state  # (B, 50, 768)
        feats.append(out.cpu().half().numpy())
    P = np.concatenate(feats, axis=0)
    np.savez(PATCH_CACHE, patches=P)
    print("patch cache ->", PATCH_CACHE, P.shape, flush=True)
    return P


class CrossAttnDecoder(nn.Module):
    def __init__(self, mem_dim=768, vocab_size=85, d=256, nhead=4, layers=3,
                 max_len=80, dropout=0.1):
        super().__init__()
        self.mem_proj = nn.Linear(mem_dim, d)
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerDecoderLayer(d_model=d, nhead=nhead, dim_feedforward=4 * d,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, mem, tgt_in):
        # mem: (B, 50, mem_dim); tgt_in: (B, T) token ids
        memory = self.mem_proj(mem)
        B, T = tgt_in.shape
        pos = torch.arange(T, device=tgt_in.device)[None, :]
        x = self.emb(tgt_in) + self.pos(pos)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        # tgt_is_causal=False: we pass an explicit bool mask; letting the decoder
        # auto-detect would call torch.full(float('-inf')) on device, which
        # DirectML rejects ("uint8_t overflow").
        out = self.dec(x, memory, tgt_mask=causal, tgt_key_padding_mask=(tgt_in == 0),
                       tgt_is_causal=False)
        return self.head(out)


def build_vocab(tok_lists):
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for toks in tok_lists:
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
    return vocab, {i: t for t, i in vocab.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="dml")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = du.get_device(args.device)
    print("device:", du.device_label(dev), flush=True)

    synth = load_synth()
    P = extract_patches(synth, dev)          # (800, 50, 768) float16
    toks = [blueprint_tokens(r["blueprint"]) for r in synth]

    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val_idx = np.array(idx[:n_val])
    tr_idx = np.array(idx[n_val:])

    tok_tr = [toks[i] for i in tr_idx]
    tok_va = [toks[i] for i in val_idx]
    vocab, itos = build_vocab(tok_tr)
    pad, bos, eos = 0, 1, 2

    def enc(t):
        return [bos] + [vocab[x] for x in t] + [eos]

    seq_tr = [enc(t) for t in tok_tr]
    maxlen = max(len(s) for s in seq_tr)
    Xtr = torch.zeros(len(seq_tr), maxlen, dtype=torch.long)
    Ytr = torch.full((len(seq_tr), maxlen), pad, dtype=torch.long)
    for i, s in enumerate(seq_tr):
        Xtr[i, :len(s)] = torch.tensor(s)
        if len(s) > 1:
            Ytr[i, :len(s) - 1] = torch.tensor(s[1:])

    Mtr = torch.tensor(P[tr_idx].astype(np.float32))
    Mva = torch.tensor(P[val_idx].astype(np.float32))

    torch.manual_seed(args.seed)
    model = CrossAttnDecoder(mem_dim=P.shape[-1], vocab_size=len(vocab), d=256, nhead=4,
                             layers=3, max_len=maxlen + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss(ignore_index=pad)

    model.train()
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(Mtr))
        tot = 0.0
        nb = 0
        for i in range(0, len(Mtr), args.batch_size):
            sel = perm[i:i + args.batch_size]
            logits = model(Mtr[sel], Xtr[sel, :-1])
            loss = lossf(logits.reshape(-1, len(vocab)), Ytr[sel, :-1].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:3d}/{args.epochs} loss={tot/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)

    # greedy decode
    model.eval()
    exact = tok_acc = tok_tot = parse_ok = 0
    rule_tp = rule_fp = rule_fn = 0
    with torch.no_grad():
        for i in range(len(Mva)):
            mem = Mva[i:i + 1]
            ids = [bos]
            for _ in range(maxlen):
                tgt = torch.tensor([ids])
                logits = model(mem, tgt)
                nxt = int(logits[0, -1].argmax())
                if nxt == eos or nxt == pad:
                    break
                ids.append(nxt)
            out_toks = [itos[x] for x in ids[1:]]
            tgt_toks = tok_va[i]
            tok_tot += len(tgt_toks)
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
                rule_tp += len(gr & wr); rule_fp += len(gr - wr); rule_fn += len(wr - gr)
            except Exception:  # noqa: BLE001
                pass
    nval = max(1, len(tok_va))
    prec = rule_tp / max(1, rule_tp + rule_fp)
    rec = rule_tp / max(1, rule_tp + rule_fn)
    rf1 = 2 * prec * rec / max(1e-9, prec + rec)
    res = {"n_train": len(tok_tr), "n_val": len(tok_va), "vocab": len(vocab),
           "epochs": args.epochs, "exact_match": round(exact / nval, 4),
           "token_accuracy": round(tok_acc / max(1, tok_tot), 4),
           "parse_ok_rate": round(parse_ok / nval, 4),
           "rule_set_f1": round(rf1, 4), "train_loss_final": round(float(loss.detach()), 4)}
    print("transformer decoder:", json.dumps(res))
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "maxlen": maxlen,
                "mem_dim": P.shape[-1]}, MODEL_OUT)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"encoder": "fine-tuned CLIP patch tokens (49x768 + CLS)",
                   "decoder": "3-layer TransformerDecoder with cross-attention, d=256, 4 heads",
                   "result": res, "baseline_gru_token_acc": 0.8029,
                   "baseline_gru_exact": 0.0}, f, indent=2)
    print("report ->", REPORT, "| model ->", MODEL_OUT)


if __name__ == "__main__":
    main()
