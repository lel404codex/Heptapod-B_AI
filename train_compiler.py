"""Step 3: fine-tune google-t5/t5-small as the semantic compiler.

Takes the synthetic tier of Dataset/pairs.jsonl and learns:

    input : "compile: <human phrase>"
    target: brace-free blueprint serialization
            "river|2|[]|subject ; give|2|[]|- ; voice|1|[11]|object"

NOTE on the target format: t5-small's sentencepiece vocabulary maps "{" and "}"
to <unk>, so a literal JSON object cannot be decoded by this tokenizer. The
pipes/brackets format above is fully representable and losslessly converts to
{"concepts":[{"root_word":...,"weight":...,"rule_ids":[...],"role":...}]} via
parse_blueprint_text().

Saves the model + tokenizer to models/compiler_t5_small/ and writes
models/compiler_metrics.json with validation exact-match / valid-format rates.

Training defaults to CPU: DirectML (torch-directml) runs T5 forward/backward
but its numerics diverge from CPU (verified), so T5 training there is unreliable.
(--device dml is kept for inference experiments only.)

Usage:
    python train_compiler.py                 # default 12 epochs
    python train_compiler.py --epochs 40 --device cpu
    python train_compiler.py --eval-only     # evaluate a saved model
    python train_compiler.py --predict "river give small voice"
"""
import os
import json
import argparse
import random

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import device_utils as du


def serialize_blueprint(bp):
    """{"concepts":[...]} -> "word|weight|[rules]|role ; ..." (t5-safe chars)."""
    parts = []
    for c in bp["concepts"]:
        w = c.get("weight", 1)
        if isinstance(w, float) and w.is_integer():
            w = int(w)
        rules = "[" + ",".join(str(r) for r in (c.get("rule_ids") or [])) + "]"
        role = c.get("role") or "-"
        parts.append(f"{c['root_word']}|{w}|{rules}|{role}")
    return " ; ".join(parts)


def parse_blueprint_text(txt):
    """Inverse of serialize_blueprint; raises ValueError on malformed text."""
    concepts = []
    for part in txt.split(";"):
        part = part.strip()
        if not part:
            continue
        fields = part.split("|")
        if len(fields) != 4:
            raise ValueError(f"bad concept: {part!r}")
        word = fields[0].strip()
        if not word:
            raise ValueError("empty root_word")
        weight = float(fields[1])
        weight = int(weight) if weight.is_integer() else weight
        rules_s = fields[2].strip()
        if not (rules_s.startswith("[") and rules_s.endswith("]")):
            raise ValueError(f"bad rule list: {rules_s!r}")
        inner = rules_s[1:-1].strip()
        rules = [int(x) for x in inner.split(",")] if inner else []
        role = fields[3].strip()
        role = "" if role in ("-", "") else role
        concepts.append({"root_word": word, "weight": weight, "rule_ids": rules, "role": role})
    if not concepts:
        raise ValueError("no concepts")
    return {"concepts": concepts}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
MODEL_DIR = os.path.join(BASE_DIR, "models", "compiler_t5_small")
METRICS = os.path.join(BASE_DIR, "models", "compiler_metrics.json")
MODEL_NAME = "google-t5/t5-small"
MAX_IN = 64
MAX_OUT = 192


def load_pairs():
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    out = []
    for r in recs:
        if r.get("source") != "synthetic":
            continue
        concepts = r.get("blueprint", {}).get("concepts", [])
        if not concepts:
            continue
        bp = {"concepts": concepts}
        target = serialize_blueprint(bp)
        out.append({"input": "compile: " + r["phrase"], "target": target,
                    "blueprint": bp, "phrase": r["phrase"]})
    return out


def make_collate(tokenizer):
    def collate(batch):
        inp = tokenizer([b["input"] for b in batch], padding=True, truncation=True,
                        max_length=MAX_IN, return_tensors="pt")
        lab = tokenizer([b["target"] for b in batch], padding=True, truncation=True,
                        max_length=MAX_OUT, return_tensors="pt").input_ids
        lab[lab == tokenizer.pad_token_id] = -100
        return {"input_ids": inp.input_ids, "attention_mask": inp.attention_mask, "labels": lab}
    return collate


def split_data(data, val_frac=0.1, seed=7):
    rng = random.Random(seed)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    n_val = max(8, int(len(data) * val_frac))
    val = [data[i] for i in idx[:n_val]]
    train = [data[i] for i in idx[n_val:]]
    return train, val


@torch.no_grad()
def evaluate(model, tokenizer, data, max_n=None, batch_size=16):
    model.eval()
    dev = next(model.parameters()).device
    rows = data if max_n is None else data[:max_n]
    exact = valid = 0
    rule_tp = rule_fp = rule_fn = 0
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        enc = tokenizer([ex["input"] for ex in chunk], padding=True, truncation=True,
                        max_length=MAX_IN, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=MAX_OUT, num_beams=1, do_sample=False)
        for ex, g in zip(chunk, gen):
            txt = tokenizer.decode(g.cpu(), skip_special_tokens=True).strip()
            try:
                got = parse_blueprint_text(txt)
                valid += 1
                if got == ex["blueprint"]:
                    exact += 1
                got_rules = {(c["root_word"], r) for c in got["concepts"] for r in c["rule_ids"]}
                want_rules = {(c["root_word"], r) for c in ex["blueprint"]["concepts"]
                              for r in c["rule_ids"]}
                rule_tp += len(got_rules & want_rules)
                rule_fp += len(got_rules - want_rules)
                rule_fn += len(want_rules - got_rules)
            except Exception:  # noqa: BLE001
                pass
    n = max(1, len(rows))
    prec = rule_tp / max(1, rule_tp + rule_fp)
    rec = rule_tp / max(1, rule_tp + rule_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"n": len(rows), "valid_format": valid / n, "exact_match": exact / n,
            "rule_set_f1": f1}


@torch.no_grad()
def predict_phrase(model, tokenizer, phrase):
    """Compile one human phrase -> blueprint dict using a saved t5 model."""
    model.eval()
    dev = next(model.parameters()).device
    enc = tokenizer("compile: " + phrase, return_tensors="pt", truncation=True, max_length=MAX_IN)
    enc = {k: v.to(dev) for k, v in enc.items()}
    gen = model.generate(**enc, max_new_tokens=MAX_OUT, num_beams=1, do_sample=False)
    txt = tokenizer.decode(gen[0].cpu(), skip_special_tokens=True).strip()
    return parse_blueprint_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="cpu",
                    help="CPU is the default: DirectML (torch-directml) produces "
                         "numerically divergent T5 forward/gradients on the RX 7900 XT "
                         "(verified against CPU), so T5 training there is unreliable. "
                         "dml/auto remain for inference experiments.")
    ap.add_argument("--eval-samples", type=int, default=64,
                    help="cap on validation samples used by each evaluate() call")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--predict", type=str, default=None,
                    help="compile one phrase with the saved t5 model and print the blueprint")
    args = ap.parse_args()

    device = du.get_device(args.device)
    du.patch_transformers_for_dml()
    print("device:", du.device_label(device), flush=True)

    if args.predict is not None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
        bp = predict_phrase(model, tokenizer, args.predict)
        print(json.dumps(bp, ensure_ascii=False))
        return

    torch.manual_seed(42)
    random.seed(42)

    data = load_pairs()
    train, val = split_data(data)
    print(f"pairs: {len(data)} (train {len(train)} / val {len(val)})")

    src_dir = MODEL_DIR if args.eval_only else MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(src_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(src_dir).to(device)

    if args.eval_only:
        m = evaluate(model, tokenizer, val, max_n=args.eval_samples)
        print("eval:", m)
        return

    collate = make_collate(tokenizer)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            opt.step()
            total += float(out.loss.detach())
        avg = total / max(1, len(loader))
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            m = evaluate(model, tokenizer, val, max_n=args.eval_samples)
            print(f"epoch {epoch:2d}/{args.epochs}  loss={avg:.4f}  "
                  f"valid_format={m['valid_format']*100:.1f}%  "
                  f"exact={m['exact_match']*100:.1f}%  rule_f1={m['rule_set_f1']:.2f}", flush=True)

    final = evaluate(model, tokenizer, val, max_n=args.eval_samples)
    model.to("cpu")  # DirectML tensors cannot be serialized directly
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    metrics = {"model": MODEL_NAME, "n_train": len(train), "n_val": len(val),
               "device": du.device_label(device), "epochs": args.epochs, "eval": final}
    os.makedirs(os.path.dirname(METRICS), exist_ok=True)
    with open(METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("saved ->", MODEL_DIR)
    print("metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
