#!/usr/bin/env python3
"""Train the Matt Smith (Eleventh Doctor) sarcastic calculator model (ARCH_WORD1 = 7).

Trains a fast 1-layer whole-word ternary GRU (H=192, E=64, K=32, L=1) on
host/lm/snark/dialogues.jsonl, attaches 11-bit SEC_NGRAM + curated SEC_FACTS,
exports host/lm/snark/snark-lang-full.pt, and writes bin/AILANG.8xv + bin/AILANG1.8xv.
"""

import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "host"))
sys.path.insert(0, str(ROOT / "host" / "lm"))

import intref  # noqa: E402
from tokenizer import SPECIAL, PAD, USER, BOT, END, NUM  # noqa: E402

WORD_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!:;()\-+=*/]")
SNARK_DIR = ROOT / "host" / "lm" / "snark"
CONVBIN = "/Users/acagliano/CEdev/bin/convbin"


def tern(w, quant=True):
    if not quant:
        return w
    s = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    q = (w / s).round().clamp(-1, 1) * s
    return w + (q - w).detach()


def i8(x, quant=True):
    if not quant:
        return x
    q = (x.clamp(-1, 1) * 127.0).round() / 127.0
    return x + (q - x).detach()


class SnarkGRU1(nn.Module):
    """ARCH_WORD1 = 7: 1-layer whole-word ternary GRU (E=64, H=192, K=32, arbitrary V<=2048)."""

    def __init__(self, V, E=64, H=192, K=32):
        super().__init__()
        self.V, self.E, self.H, self.K = V, E, H, K
        self.embed = nn.Parameter(torch.randn(V, E) * 0.25)
        self.lbias = nn.Parameter(torch.zeros(V))
        self.ix1 = nn.Linear(E, 3 * H)
        self.hh1 = nn.Linear(H, 3 * H)
        self.out = nn.Linear(H, E)
        self.key = nn.Linear(H, K, bias=False)
        self.query = nn.Linear(H, K, bias=False)
        self.ctx = nn.Linear(E, E, bias=False)

    def rows(self, quant=True):
        return tern(torch.tanh(self.embed), quant)

    def forward(self, tokens, quant=True, exact=False):
        B, T = tokens.shape
        H = self.H
        et = self.rows(quant)
        xs = i8(et[tokens], quant)
        wi = tern(self.ix1.weight, quant)
        wh = tern(self.hh1.weight, quant)
        if exact:
            h = torch.zeros(B, H, device=tokens.device)
            hs_list = []
            for t in range(T):
                gi = F.linear(xs[:, t], wi, self.ix1.bias)
                gh = F.linear(i8(h, quant), wh, self.hh1.bias)
                r = torch.sigmoid(gi[:, :H] + gh[:, :H])
                z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
                n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
                h = i8(n + z * (h - n), quant)
                hs_list.append(h)
            hs = torch.stack(hs_list, dim=1)
        else:
            h0 = torch.zeros(1, B, H, device=tokens.device)
            hs, _ = torch._VF.gru(xs, h0, [wi, wh, self.ix1.bias, self.hh1.bias],
                                  True, 1, 0.0, self.training, False, True)
            hs = i8(hs, quant)

        q = i8(torch.tanh(F.linear(hs, tern(self.query.weight, quant))), quant)
        k = i8(torch.tanh(F.linear(hs, tern(self.key.weight, quant))), quant)
        sc = torch.bmm(q, k.transpose(1, 2)) * 3.0303
        idx = torch.arange(T, device=tokens.device)
        causal = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < 128)
        valid_k = (tokens >= len(SPECIAL)).unsqueeze(1) & causal.unsqueeze(0)
        has_any = valid_k.any(dim=-1, keepdim=True)
        sc = sc.masked_fill(~valid_k, -1e9)
        w = F.softmax(sc, dim=-1) * has_any.float()
        c = i8(torch.bmm(w, xs), quant)

        e = torch.tanh(F.linear(hs, tern(self.out.weight, quant), self.out.bias))
        e = e + torch.tanh(F.linear(c, tern(self.ctx.weight, quant))) * has_any.float()
        e = i8(e.clamp(-1, 1), quant)
        return F.linear(e, et) + self.lbias


def build_vocab(dialogues, max_v=2048):
    cnt = Counter()
    for turns in dialogues:
        for t in turns:
            for w in WORD_TOK_RE.findall(t.lower()):
                if 1 <= len(w) <= 16 and all(32 <= ord(c) < 127 and not ("A" <= c <= "Z") for c in w):
                    cnt[w] += 1
    words = [w for w, _ in cnt.most_common(max_v - len(SPECIAL))]
    for p in ".,?!:;()-+=*/":
        if p not in words and len(words) < max_v - len(SPECIAL):
            words.append(p)
    return list(SPECIAL) + words


def encode_dialogue(turns, w2i):
    ids, mask = [], []
    for idx, text in enumerate(turns):
        toks = [w2i.get(w, NUM) for w in WORD_TOK_RE.findall(text.lower())]
        if idx % 2 == 0:
            seq = [USER] + toks + [BOT]
            ids.extend(seq)
            mask.extend([0] * len(seq))
        else:
            seq = toks + [END]
            ids.extend(seq)
            mask.extend([1] * len(seq))
    return ids, mask


def make_batches(encoded, batch_size, rng):
    order = list(range(len(encoded)))
    rng.shuffle(order)
    batches = []
    for i in range(0, len(order), batch_size):
        chunk = [encoded[j] for j in order[i:i + batch_size]]
        max_len = max(len(x[0]) for x in chunk)
        xs = torch.full((len(chunk), max_len), PAD, dtype=torch.long)
        ys = torch.full((len(chunk), max_len), -100, dtype=torch.long)
        for b, (ids, msk) in enumerate(chunk):
            L = len(ids)
            xs[b, :L] = torch.tensor(ids, dtype=torch.long)
            for pos in range(L - 1):
                if msk[pos + 1]:
                    ys[b, pos] = ids[pos + 1]
        batches.append((xs, ys))
    return batches


def train_stage(model, encoded, epochs, lr, quant, exact, batch_size, rng, label):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * ((len(encoded) + batch_size - 1) // batch_size)
    step = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        batches = make_batches(encoded, batch_size, rng)
        loss_sum = 0.0
        n_tok = 0
        for xs, ys in batches:
            step += 1
            if step < max(1, total_steps // 20):
                cur_lr = lr * step / max(1, total_steps // 20)
            else:
                prog = (step - total_steps // 20) / max(1, total_steps - total_steps // 20)
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            logits = model(xs, quant=quant, exact=exact)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            cnt = int((ys != -100).sum().item())
            loss_sum += loss.item() * cnt
            n_tok += cnt
        avg_loss = loss_sum / max(1, n_tok)
        if ep == 1 or ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"[{label}] ep {ep:2d}/{epochs}  loss={avg_loss:.4f}  ppl={math.exp(min(20, avg_loss)):.2f}  ({time.time()-t0:.1f}s)", flush=True)


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    rng = random.Random(42)

    dlg_path = SNARK_DIR / "dialogues.jsonl"
    facts_path = SNARK_DIR / "facts.json"
    dialogues = [json.loads(line) for line in open(dlg_path) if line.strip()]
    facts_raw = json.load(open(facts_path))

    vocab = build_vocab(dialogues, max_v=700)
    w2i = {w: i for i, w in enumerate(vocab)}
    print(f"Loaded {len(dialogues)} dialogues, vocab V={len(vocab)}", flush=True)

    encoded = [encode_dialogue(d, w2i) for d in dialogues]
    encoded = [(ids[:96], msk[:96]) for ids, msk in encoded if any(msk[:96])]

    H, E, K = 128, 64, 32
    model = SnarkGRU1(V=len(vocab), E=E, H=H, K=K)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SnarkGRU1 single-8xp (ARCH_WORD1=7): V={len(vocab)} E={E} H={H} K={K} params={n_params:,}", flush=True)

    # 3-stage training: float warm-up -> ternary QAT -> exact-int8 polish
    train_stage(model, encoded, epochs=16, lr=6e-3, quant=False, exact=False, batch_size=64, rng=rng, label="float")
    train_stage(model, encoded, epochs=14, lr=2.5e-3, quant=True, exact=False, batch_size=64, rng=rng, label="qat  ")
    train_stage(model, encoded, epochs=4, lr=8e-4, quant=True, exact=True, batch_size=64, rng=rng, label="int8 ")

    ck = {
        "word_level": True,
        "layers": 1,
        "V": len(vocab),
        "H": H,
        "E": E,
        "K": K,
        "max_reply": 128,
        "vocab": vocab,
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }

    cards = [(item["kw"], item["text"]) for item in facts_raw]
    facts_blob = intref.pack_facts(cards)
    ck["lang_facts"] = facts_blob

    ck_path = SNARK_DIR / "snark-lang-full.pt"
    torch.save(ck, ck_path)
    print(f"\nSaved checkpoint -> {ck_path} ({ck_path.stat().st_size:,} B)")
    print(f"  SEC_FACTS: {len(facts_blob):,} B ({len(cards)} cards)")

    im = intref.Model(ck)
    raw = im.pack("AILANG", title="Snark", version=7)
    single_path = SNARK_DIR / "AILANG_SINGLE.bin"
    single_path.write_bytes(raw)
    print(f"  Exported single model blob: {single_path.relative_to(ROOT)} ({len(raw):,} B raw, {len(raw)/1024:.1f} KiB)")

    print("\n=== Sample Replies (exact intref eZ80 arithmetic) ===")
    test_prompts = [
        "Hi",
        "Who are you?",
        "Are you intelligent?",
        "Why are you so slow?",
        "2+2",
        "solve 3x+4=19",
        "how many variables in the equation 9x+7y",
        "derivative of x^3+2x",
        "I'm bored in math class",
        "Tell me a joke",
        "Roast me",
        "Do you like bow ties?",
        "Are you alive?",
        "How do you work?",
        "I'm tired",
        "You're rude",
        "Goodnight",
    ]
    for p in test_prompts:
        text, toks, _, _ = im.reply([0] * im.hidden, p, True, 0x5EED84)
        src = "math/fact" if not toks else f"GRU ({len(toks)}w)"
        print(f"  [{src:9s}] {p} -> {text}")


if __name__ == "__main__":
    main()
