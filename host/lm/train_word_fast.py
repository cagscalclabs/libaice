"""Train & export ARCH_WORD1 = 7 (fast 1-layer whole-word E=64, H=192, L=1, K=32, V=2048)
base language model (2 AppVars: AILANG + AILANG1) and 5 U=64 subject experts.

Runs gently on CPU (~6-8 min total with 4 threads, nice -n 15).
"""
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import fact_cards  # noqa: E402
import intref  # noqa: E402
from tokenizer import normalize, PAD, USER, BOT, END, NUM, SPECIAL  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT_DIR = HERE / "word_v6"
PACK_DIR = HERE / "packs_v6"

V, E, H, K = 2048, 64, 192, 32
WORD_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!:;()\-+=*/]")

SUBJECT_SPECS = [
    ("math", 2, "AIMATH", "Math",
     "Answer math questions directly, accurately, and concisely."),
    ("science", 3, "AISCI", "Science",
     "Explain science concepts clearly and concisely using accurate physical and biological principles."),
    ("ez80", 4, "AIEZ80", "eZ80 / TI-84+ CE",
     "Answer TI-84+ CE eZ80 assembly and CEdev questions accurately using ADL mode conventions."),
    ("blue", 5, "AIBLUE", "CE Security",
     "Give clear defensive TI-84+ CE security guidance: verify hashes, use backups, and test in CEmu."),
    ("red", 6, "AIRED", "CE Red Team",
     "Give authorized TI-84+ CE security testing guidance: fuzz in CEmu, respect scope, and disclose responsibly."),
]

REFUSAL_PHRASES = (
    "can't give", "cannot give", "won't give", "cannot pick", "can't pick",
    "can't just give", "without giving", "give away the", "not give the answer",
    "cannot provide the answer", "tell me when you are ready", "key point:",
    "try working it step by step", "i can't answer", "i cannot answer",
)


def is_clean_turns(turns):
    for i, t in enumerate(turns):
        if i % 2 == 1:
            low = t.lower()
            if any(p in low for p in REFUSAL_PHRASES):
                return False
    return True


def build_vocab():
    v5 = json.loads((HERE / "word_v5" / "word_v5.vocab.json").read_text())
    assert len(v5) == V
    # Guarantee every single digit 0..9 and letter a..z is present for OOV splitting.
    need = [c for c in "0123456789abcdefghijklmnopqrstuvwxyz" if c not in set(v5)]
    vocab = list(v5)
    for idx, ch in enumerate(need):
        vocab[V - 1 - idx] = ch
    assert len(set(vocab)) == V
    return vocab


def make_encoder(vocab):
    w2i = {w: i for i, w in enumerate(vocab)}

    def encode(text):
        s = normalize(text, True)
        ids = []
        for m in WORD_TOK_RE.finditer(s):
            w = m.group(0)
            tid = w2i.get(w)
            if tid is not None:
                ids.append(tid)
            else:
                parts = re.findall(r"[0-9]+|[a-z]+", w)
                if len(parts) > 1:
                    for p in parts:
                        ids.append(w2i.get(p, NUM))
                else:
                    ids.append(NUM)
        return ids

    return encode


def load_jsonl_turns(path, subject=None):
    out = []
    if not path.exists():
        return out
    is_dir = path.name == "directed.jsonl"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        key = d.get("key", "")
        subj = key.split("|")[0]
        if subject is not None and subj != subject:
            continue
        val = d.get("value", [])
        if is_dir and len(val) >= 3 and isinstance(val[0], str):
            if is_clean_turns(val[1:]):
                out.append((val[0], val[1:]))
        else:
            turns = [t for t in val if isinstance(t, str)]
            if len(turns) >= 2 and is_clean_turns(turns):
                out.append((None, turns))
    return out


def encode_dialogues(items, encode_fn):
    seqs = []
    for dirs, turns in items:
        ids = []
        mask = []
        if dirs:
            dids = encode_fn(dirs)
            ids += [USER] + dids + [BOT, END]
            mask += [0.0] * (len(dids) + 3)
        for i, t in enumerate(turns):
            tids = encode_fn(t)
            if i % 2 == 0:
                ids += [USER] + tids + [BOT]
                mask += [0.05] * (len(tids) + 2)
            else:
                ids += tids + [END]
                mask += [1.0] * (len(tids) + 1)
        if len(ids) >= 6:
            seqs.append((torch.tensor(ids, dtype=torch.long),
                         torch.tensor(mask, dtype=torch.float32)))
    return seqs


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


class WordGRU1(nn.Module):
    """ARCH_WORD1 = 7: 1-layer whole-word ternary GRU (E=64, H=192, K=32, V=2048)."""

    def __init__(self, expert=0):
        super().__init__()
        self.expert = expert
        self.embed = nn.Parameter(torch.randn(V, E) * 0.25)
        self.lbias = nn.Parameter(torch.zeros(V))
        self.ix1 = nn.Linear(E, 3 * H)
        self.hh1 = nn.Linear(H, 3 * H)
        self.out = nn.Linear(H, E)
        self.key = nn.Linear(H, K, bias=False)
        self.query = nn.Linear(H, K, bias=False)
        self.ctx = nn.Linear(E, E, bias=False)
        if expert:
            self.xw = nn.Linear(H, expert)
            self.xp = nn.Linear(expert, E)
            nn.init.zeros_(self.xp.bias)
            nn.init.zeros_(self.xp.weight)

    def rows(self, quant=True):
        return tern(torch.tanh(self.embed), quant)

    def forward(self, tokens, quant=True, exact=False):
        B, T = tokens.shape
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

        # Causal attention over content words (tok >= 5), tril(0) matching arch 7 in gen.inc.
        q = i8(torch.tanh(F.linear(hs, tern(self.query.weight, quant))), quant)
        k = i8(torch.tanh(F.linear(hs, tern(self.key.weight, quant))), quant)
        sc = torch.bmm(q, k.transpose(1, 2)) * 3.0303
        # Valid keys: content words (tok >= 5) within causal window [t-127, t].
        idx = torch.arange(T, device=tokens.device)
        causal = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < 128)
        valid_k = (tokens >= len(SPECIAL)).unsqueeze(1) & causal.unsqueeze(0)
        has_any = valid_k.any(dim=-1, keepdim=True)
        sc = sc.masked_fill(~valid_k, -1e9)
        w = F.softmax(sc, dim=-1) * has_any.float()
        c = i8(torch.bmm(w, xs), quant)

        e = torch.tanh(F.linear(hs, tern(self.out.weight, quant), self.out.bias))
        e = e + torch.tanh(F.linear(c, tern(self.ctx.weight, quant))) * has_any.float()
        if self.expert:
            xu = i8(torch.tanh(F.linear(hs, tern(self.xw.weight, quant), self.xw.bias)), quant)
            e = e + torch.tanh(F.linear(xu, tern(self.xp.weight, quant), self.xp.bias))
        e = i8(e.clamp(-1, 1), quant)
        logits = F.linear(e, et) + self.lbias
        return logits


def sample_batch(seqs, batch_size, seq_len, rng):
    xs = torch.zeros(batch_size, seq_len, dtype=torch.long)
    ms = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    n = len(seqs)
    for b in range(batch_size):
        s, m = seqs[rng.randrange(n)]
        L = len(s)
        if L <= seq_len:
            xs[b, :L] = s
            ms[b, :L] = m
        else:
            start = rng.randrange(0, L - seq_len + 1)
            xs[b] = s[start:start + seq_len]
            ms[b] = m[start:start + seq_len]
    return xs, ms


@torch.no_grad()
def eval_loss(model, val_seqs, quant=True, exact=False):
    model.eval()
    rng = random.Random(1234)
    tot, wtot = 0.0, 0.0
    for _ in range(12):
        x, m = sample_batch(val_seqs, 32, 96, rng)
        logits = model(x[:, :-1], quant=quant, exact=exact)
        tgt = x[:, 1:]
        wt = m[:, 1:] * (tgt != PAD).float()
        per = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        tot += (per * wt).sum().item()
        wtot += wt.sum().item()
    model.train()
    return tot / max(wtot, 1.0)


def train_phase(model, train_seqs, val_seqs, steps, lr_max, lr_min, quant, exact, label,
                params=None, batch_size=32, seq_len=96):
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-2)
    rng = random.Random(42 + steps + (1 if quant else 0))
    t0 = time.time()
    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        x, m = sample_batch(train_seqs, batch_size, seq_len, rng)
        opt.zero_grad()
        logits = model(x[:, :-1], quant=quant, exact=exact)
        tgt = x[:, 1:]
        wt = m[:, 1:] * (tgt != PAD).float()
        per = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        loss = (per * wt).sum() / wt.sum().clamp(min=1.0)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 250 == 0 or step == steps:
            vl = eval_loss(model, val_seqs, quant=quant, exact=exact)
            print(f"  [{label}] step {step:4d}/{steps}: train {loss.item():.3f}, val {vl:.3f}, lr {lr:.2e} ({time.time()-t0:.0f}s)", flush=True)


def save_ckpt(model, vocab, path, expert=0, ngram=None, facts=None, lang_facts=None):
    ck = {
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "vocab": vocab,
        "V": V, "E": E, "H": H, "K": K,
        "layers": 1,
        "word_level": True,
        "max_reply": 128,
        "expert": expert,
    }
    if ngram is not None:
        ck["ngram"] = ngram
    if facts is not None:
        ck["facts"] = facts
    if lang_facts is not None:
        ck["lang_facts"] = lang_facts
    torch.save(ck, path)


def to_8xv(name, raw_bytes, out_dir):
    bin_path = out_dir / f"{name}.bin"
    xv_path = out_dir / f"{name}.8xv"
    bin_path.write_bytes(raw_bytes)
    subprocess.run(
        ["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name,
         "-i", str(bin_path), "-o", str(xv_path)],
        check=True,
    )
    release_dir = ROOT / "bin"
    release_dir.mkdir(exist_ok=True)
    (release_dir / f"{name}.8xv").write_bytes(xv_path.read_bytes())
    return xv_path


def main():
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    vocab = build_vocab()
    (OUT_DIR / "word_v6.vocab.json").write_text(json.dumps(vocab))
    encode_fn = make_encoder(vocab)

    v5_qwen = ROOT / "host/distill/out/v5_qwen3/verified_dialogues.jsonl"
    v5_dir = ROOT / "host/distill/out/v5_qwen3/directed.jsonl"
    rag_path = ROOT / "host/open/clean_v3/rag_dialogues.jsonl"
    base_path = ROOT / "host/open/clean_v3/dialogues.jsonl"
    dist_path = ROOT / "host/open/clean_v3/distilled_clean.jsonl"

    qwen_items = load_jsonl_turns(v5_qwen)
    dir_items = load_jsonl_turns(v5_dir)
    rag_items = load_jsonl_turns(rag_path)
    base_items = load_jsonl_turns(base_path)
    dist_items = load_jsonl_turns(dist_path)

    # Balanced, 100% refusal-free base corpus (no tutoring-refusal upsampling!).
    all_items = base_items + qwen_items + dir_items + rag_items + dist_items
    rng = random.Random(7)
    rng.shuffle(all_items)
    val_items = all_items[:400]
    train_items = all_items[400:]

    print(f"Encoding {len(train_items)} clean refusal-free train / {len(val_items)} val dialogues (V={V}, E={E}, H={H}, L=1)...", flush=True)
    train_seqs = encode_dialogues(train_items, encode_fn)
    val_seqs = encode_dialogues(val_items, encode_fn)

    model = WordGRU1(expert=0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"WordGRU1 (ARCH_WORD1=7): {n_params:,} params (~{n_params/5/1024:.1f} KiB ternary)", flush=True)

    train_phase(model, train_seqs, val_seqs, steps=2000, lr_max=2.5e-3, lr_min=2e-4,
                quant=False, exact=False, label="float-warm")
    train_phase(model, train_seqs, val_seqs, steps=3000, lr_max=1.5e-3, lr_min=1e-4,
                quant=True, exact=False, label="tern-QAT")
    train_phase(model, train_seqs, val_seqs, steps=200, lr_max=3e-4, lr_min=5e-5,
                quant=True, exact=True, label="exact-polish", batch_size=24, seq_len=80)

    base_pt = OUT_DIR / "word-v6-lang.pt"
    save_ckpt(model, vocab, base_pt)

    # Build clean base 11-bit SEC_NGRAM (1024) + general SEC_FACTS (core cards) and export 2-AppVar AILANG + AILANG1.
    n_cards, n_kw = fact_cards.verify()
    core_cards = [(c.keywords, c.text) for c in fact_cards.CARDS if c.subject == "core"]
    core_facts_blob = intref.pack_facts(core_cards)

    lang_im = intref.Model(torch.load(base_pt, map_location="cpu", weights_only=False))
    base_turns = [t for _, t in (base_items[:5000] + qwen_items + rag_items)]
    base_ng = lang_im.build_ngram(base_turns, max_entries=1024)
    base_ng_cnt = struct.unpack_from("<H", base_ng, 0)[0]

    base_full_pt = OUT_DIR / "word-v6-lang-full.pt"
    save_ckpt(model, vocab, base_full_pt, ngram=base_ng, lang_facts=core_facts_blob)

    lang_im_full = intref.Model(torch.load(base_full_pt, map_location="cpu", weights_only=False))
    parts = lang_im_full.pack_parts("AILANG", title="Language v6", version=6)
    main_bytes = parts["AILANG"]
    lang_crc = struct.unpack_from("<I", main_bytes, len(main_bytes) - 4)[0]
    for pname, pbytes in parts.items():
        assert len(pbytes) <= 65500, f"{pname} too big: {len(pbytes)}"
        xv = to_8xv(pname, pbytes, PACK_DIR)
        extra = f" [ngram={base_ng_cnt} ({len(base_ng)} B), facts={len(core_cards)} ({len(core_facts_blob)} B), crc={lang_crc:#010x}]" if pname == "AILANG" else ""
        print(f"{pname:8s}: {len(pbytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B){extra}", flush=True)

    # Remove stale AILANG2/AILANG3 from bin/ if present (ARCH_WORD1 uses only 2 AppVars!).
    for old in ("AILANG2.8xv", "AILANG3.8xv"):
        p = ROOT / "bin" / old
        if p.exists():
            p.unlink()

    # Train & export all 5 U=64 subject experts.
    print(f"\nTraining 5 U=64 subject experts (fact_cards: {n_cards} cards, {n_kw} kw)...", flush=True)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for subj, sid, pack_name, title, dirs in SUBJECT_SPECS:
        s_items = (
            load_jsonl_turns(v5_qwen, subject=subj) * 2
            + load_jsonl_turns(rag_path, subject=subj) * 2
            + load_jsonl_turns(v5_dir, subject=subj) * 2
            + load_jsonl_turns(dist_path, subject=subj)
        )
        rng.shuffle(s_items)
        s_val = encode_dialogues(s_items[:120], encode_fn)
        s_trn = encode_dialogues(s_items[120:], encode_fn)

        exp_m = WordGRU1(expert=64)
        exp_m.load_state_dict(base_state, strict=False)
        for name_p, p in exp_m.named_parameters():
            p.requires_grad = name_p.startswith("xw.") or name_p.startswith("xp.")
        exp_params = [p for p in exp_m.parameters() if p.requires_grad]

        b_val = eval_loss(model, s_val, quant=True, exact=True)
        train_phase(exp_m, s_trn, s_val, steps=500, lr_max=2e-3, lr_min=1e-4,
                    quant=True, exact=False, label=f"exp-{subj}", params=exp_params)
        e_val = eval_loss(exp_m, s_val, quant=True, exact=True)
        print(f"  -> {subj}: base exact {b_val:.3f} -> expert exact {e_val:.3f}", flush=True)

        exp_pt = OUT_DIR / f"word-v6-subj-{subj}.pt"
        save_ckpt(exp_m, vocab, exp_pt, expert=64)

        scards = [(c.keywords, c.text) for c in fact_cards.CARDS if c.subject == subj]
        facts_blob = intref.pack_facts(scards)
        subj_turns = [t for _, t in (
            load_jsonl_turns(v5_qwen, subject=subj)
            + load_jsonl_turns(rag_path, subject=subj)
            + load_jsonl_turns(v5_dir, subject=subj)
        )]
        im = intref.Model(torch.load(exp_pt, map_location="cpu", weights_only=False))
        ng_blob = im.build_ngram(subj_turns, max_entries=1024)
        ng_cnt = struct.unpack_from("<H", ng_blob, 0)[0]

        exp_full_pt = OUT_DIR / f"word-v6-subj-{subj}-full.pt"
        save_ckpt(exp_m, vocab, exp_full_pt, expert=64, ngram=ng_blob, facts=facts_blob, lang_facts=core_facts_blob)

        pack_bytes = im.subject_pack(
            pack_name, lang_crc, (sid,), title, directions=dirs, version=6,
            ngram=ng_blob, facts=facts_blob,
        )
        assert len(pack_bytes) <= 65500, f"{pack_name} too big: {len(pack_bytes)}"
        xv = to_8xv(pack_name, pack_bytes, PACK_DIR)
        print(f"{pack_name:8s}: {len(pack_bytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B) "
              f"[U=64, ngram={ng_cnt}, facts={len(scards)}]", flush=True)

    # Quick sanity replies using exact integer reference!
    print("\n=== Quick ARCH_WORD1 exact-int8 sample replies ===", flush=True)
    m_base = intref.Model(torch.load(OUT_DIR / "word-v6-lang-full.pt", map_location="cpu", weights_only=False))
    for q in [
        "hey there. whats up",
        "what is the sun",
        "how is your day",
        "HOW MANY VARIABLES IN THE EQUATION 9x+7y",
        "just tell me the answer to 3x+4=19",
        "derivative of 3x^2 + 5x - 7",
        "tell me a story about a dog",
    ]:
        h = [0] * m_base.state_len
        txt, _, _, _ = m_base.reply(h, q, True, 0x5EED84, mem=[])
        print(f"  {q} -> {txt}", flush=True)


if __name__ == "__main__":
    main()
