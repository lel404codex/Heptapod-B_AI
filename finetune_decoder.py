"""Phase 4: joint fine-tune of the CLIP vision encoder + transformer blueprint decoder.

Previous decoder attempts (GRU / TransformerDecoder on frozen or rule-tuned
embeddings) reached token-acc ~0.82 but exact 0 — the encoder was never
optimised for text decoding. This script fine-tunes the whole image->blueprint
model end-to-end on the RX 7900 XT (DirectML):

    images (224²) -> CLIP vision tower (initialised from models/vision_encoder_finetuned.pt)
                  -> 50 patch tokens -> TransformerDecoder cross-attention
                  -> blueprint token sequence

Same 640/160 split (seed 7). Saves the best checkpoint to
models/joint_vision_decoder.pt and a report to finetune_decoder_report.json.

Usage:  python finetune_decoder.py [--epochs 30] [--batch-size 16]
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
import vision_encoder as ve
from train_compiler import parse_blueprint_text
from vision_decoder import blueprint_tokens
from decoder_transformer import CrossAttnDecoder, build_vocab
from finetune_vision import build_model, preprocess, MODEL_OUT as ENC_OUT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
MODEL_OUT = os.path.join(BASE_DIR, "models", "joint_vision_decoder.pt")
REPORT = os.path.join(BASE_DIR, "finetune_decoder_report.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-encoder", type=float, default=5e-6)
    ap.add_argument("--lr-decoder", type=float, default=1e-3)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto")
    args = ap.parse_args()

    dev = du.get_device(args.device)
    print("device:", du.device_label(dev), flush=True)

    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:800]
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
    Xtr_t = torch.zeros(len(seq_tr), maxlen, dtype=torch.long)
    Ytr_t = torch.full((len(seq_tr), maxlen), pad, dtype=torch.long)
    for i, s in enumerate(seq_tr):
        Xtr_t[i, :len(s)] = torch.tensor(s)
        if len(s) > 1:
            Ytr_t[i, :len(s) - 1] = torch.tensor(s[1:])

    proc = ve.load_processor()
    X = preprocess(proc, synth)                    # (800,3,384,384) float16
    Xtr_img, Xva_img = X[tr_idx].to(dev), X[val_idx].to(dev)

    torch.manual_seed(0)
    encoder, _ = build_model(12)
    ck = torch.load(ENC_OUT, map_location="cpu")
    encoder.load_state_dict(ck["state_dict"])
    encoder = encoder.to(dev)
    dec = CrossAttnDecoder(mem_dim=encoder.config.hidden_size, vocab_size=len(vocab),
                           d=256, nhead=4, layers=3, max_len=maxlen + 2).to(dev)

    enc_params = list(encoder.parameters())
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_encoder},
        {"params": dec.parameters(), "lr": args.lr_decoder},
    ], weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss(ignore_index=pad)

    def decode_val():
        encoder.eval(); dec.eval()
        exact = tok_acc = tok_tot = parse_ok = 0
        rule_tp = rule_fp = rule_fn = 0
        with torch.no_grad():
            for s in range(0, len(Xva_img), 32):
                xb = Xva_img[s:s + 32].float()
                mem = encoder.vision_model(pixel_values=xb).last_hidden_state
                B = mem.shape[0]
                ids = torch.full((B, 1), bos, dtype=torch.long, device=dev)
                done = torch.zeros(B, dtype=torch.bool, device=dev)
                seqs = [[] for _ in range(B)]
                for _ in range(maxlen):
                    logits = dec(mem, ids)
                    nxt = logits[:, -1, :].argmax(-1)
                    for j in range(B):
                        if not done[j]:
                            t = int(nxt[j].cpu())
                            if t == eos or t == pad:
                                done[j] = True
                            else:
                                seqs[j].append(itos[t])
                    ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
                    if bool(done.all()):
                        break
                for j, out_toks in enumerate(seqs):
                    i = s + j
                    if i >= len(tok_va):
                        break
                    tgt_toks = tok_va[i]
                    tok_tot += len(tgt_toks)
                    for q, t in enumerate(tgt_toks):
                        if q < len(out_toks) and out_toks[q] == t:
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
        return {"exact_match": round(exact / nval, 4),
                "token_accuracy": round(tok_acc / max(1, tok_tot), 4),
                "parse_ok_rate": round(parse_ok / nval, 4),
                "rule_set_f1": round(rf1, 4)}

    history = []
    best = None
    for ep in range(1, args.epochs + 1):
        encoder.train(); dec.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr_img))
        tot = 0.0
        nb = 0
        for i in range(0, len(Xtr_img), args.batch_size):
            sel = perm[i:i + args.batch_size]
            xb = Xtr_img[sel].float()
            logits_tgt = Xtr_t[sel, :-1].to(dev)
            labels = Ytr_t[sel, :-1].to(dev)
            mem = encoder.vision_model(pixel_values=xb).last_hidden_state
            logits = dec(mem, logits_tgt)
            loss = lossf(logits.reshape(-1, len(vocab)), labels.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        tr_loss = tot / max(1, nb)
        ev = decode_val()
        print(f"epoch {ep:2d}/{args.epochs} loss={tr_loss:.4f} token_acc={ev['token_accuracy']:.3f} "
              f"exact={ev['exact_match']:.3f} parse={ev['parse_ok_rate']:.2f} "
              f"rule_f1={ev['rule_set_f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), **ev})
        if best is None or ev["rule_set_f1"] > best["rule_set_f1"]:
            best = ev
            torch.save({"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                        "decoder": {k: v.detach().cpu() for k, v in dec.state_dict().items()},
                        "vocab": vocab, "maxlen": maxlen, "val": ev}, MODEL_OUT)

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"device": du.device_label(dev), "epochs": args.epochs,
                   "lr_encoder": args.lr_encoder, "lr_decoder": args.lr_decoder,
                   "history": history, "best": best}, f, indent=2)
    print("best:", best)
    print("report ->", REPORT, "| model ->", MODEL_OUT)


if __name__ == "__main__":
    main()
