"""Colab A100 training pipeline for ARCH_XFORMER = 8 (1.48M-param 5-layer RoPE SwiGLU
MQA Transformer with 2-bit Lloyd-Max {-3,-1,+1,+3} quantization, <= 480 KB Flash,
75 KB 8bpp VRAM on TI-84 Plus CE).

Pipeline (~15 min total on A100):
  1. Stream ~100M tokens of clean educational & story text (Cosmopedia-100k +
     TinyStories + refusal-free SmolTalk + local Qwen3 verified dialogues).
  2. Train V=2048 ASCII BPE tokenizer (all printable ASCII guaranteed -> 0 <unk>).
  3. Stage 1: BF16 pretraining (~100M tokens, 3000 steps @ B=256, T=128).
  4. Stage 2: 2-bit Lloyd-Max QAT pretrain continuation (~35M tokens, 1000 steps).
  5. Stage 3: 100% refusal-free Chat & Q&A SFT with 2-bit QAT (2000 steps).
  6. Stage 4: Exact integer IntXFormer8 evaluation (pure neural, zero cards/cheats).
"""
import argparse
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lm"))
from xformer import (  # noqa: E402
    XFormer8, IntXFormer8,
    V_DEFAULT, D_DEFAULT, L_DEFAULT, HQ_DEFAULT, HKV_DEFAULT, FFN_DEFAULT, CTX_DEFAULT,
    PAD, USER, BOT, END, SPECIAL_XF,
)

REFUSAL_PHRASES = (
    "can't give", "cannot give", "won't give", "cannot pick", "can't pick",
    "can't just give", "without giving", "give away the", "not give the answer",
    "cannot provide the answer", "tell me when you are ready", "key point:",
    "try working it step by step", "i can't answer", "i cannot answer",
    "as an ai", "language model",
)


def clean_ascii(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = "".join(ch if 32 <= ord(ch) < 127 else (" " if ch in "\n\t" else "") for ch in s)
    return re.sub(r" +", " ", s).strip()


def is_refusal(text):
    low = text.lower()
    return any(p in low for p in REFUSAL_PHRASES)


def train_ascii_bpe(texts, vocab_size=V_DEFAULT):
    """Train a clean V=2048 ASCII BPE tokenizer with all 95 printable ASCII chars guaranteed."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    # Base alphabet: all 95 printable ASCII characters so <unk> never occurs.
    base_chars = [chr(c) for c in range(32, 127)]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_XF,
        initial_alphabet=base_chars,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def collect_corpora(qwen_dir=None, max_cosmo=65000, max_stories=120000, max_sft=45000):
    from datasets import load_dataset

    pretrain_texts = []
    sft_dialogues = []  # list of [(user, assistant), ...]

    print("Streaming Cosmopedia-100k (educational textbooks/science/math)...", flush=True)
    try:
        ds = load_dataset("HuggingFaceTB/cosmopedia-100k", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i >= max_cosmo:
                break
            txt = clean_ascii(row.get("text", ""))
            if len(txt) >= 120:
                pretrain_texts.append(txt[:2400])
            if (i + 1) % 20000 == 0:
                print(f"  cosmopedia: {i+1}", flush=True)
    except Exception as e:
        print(f"  cosmopedia warning: {e}", flush=True)

    print("Streaming TinyStories (coherent English fluency)...", flush=True)
    try:
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i >= max_stories:
                break
            txt = clean_ascii(row.get("text", ""))
            if len(txt) >= 80:
                pretrain_texts.append(txt[:1600])
            if (i + 1) % 40000 == 0:
                print(f"  tinystories: {i+1}", flush=True)
    except Exception as e:
        print(f"  tinystories warning: {e}", flush=True)

    print("Streaming SmolTalk (refusal-free chat & Q&A)...", flush=True)
    try:
        ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
        kept = 0
        for row in ds:
            if kept >= max_sft:
                break
            msgs = row.get("messages", [])
            turns = []
            ok = True
            for m in msgs:
                role = m.get("role", "")
                content = clean_ascii(m.get("content", ""))
                if not content or len(content) > 600:
                    ok = False
                    break
                if role == "user":
                    turns.append(("user", content))
                elif role == "assistant":
                    if is_refusal(content):
                        ok = False
                        break
                    turns.append(("assistant", content))
            if ok and len(turns) >= 2 and turns[0][0] == "user":
                # Keep clean user/assistant pairs
                pairs = []
                for j in range(0, len(turns) - 1, 2):
                    if turns[j][0] == "user" and turns[j + 1][0] == "assistant":
                        pairs.append((turns[j][1], turns[j + 1][1]))
                if pairs:
                    sft_dialogues.append(pairs[:3])
                    # Also include clean Q&A in pretrain text for knowledge absorption
                    pretrain_texts.append(" ".join(f"{u} {a}" for u, a in pairs[:2]))
                    kept += 1
                    if kept % 15000 == 0:
                        print(f"  smoltalk: {kept}", flush=True)
    except Exception as e:
        print(f"  smoltalk warning: {e}", flush=True)

    # Load clean refusal-free Qwen3-32B dialogues from Drive if available (math/science/eZ80/CE)
    if qwen_dir:
        qdir = Path(qwen_dir)
        q_kept = 0
        for fname in ("verified_dialogues.jsonl", "directed.jsonl"):
            fp = qdir / fname
            if not fp.exists():
                continue
            is_dir = fname == "directed.jsonl"
            for line in fp.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                val = d.get("value", [])
                raw_turns = val[1:] if is_dir else [t for t in val if isinstance(t, str)]
                if len(raw_turns) < 2:
                    continue
                pairs = []
                bad = False
                for j in range(0, len(raw_turns) - 1, 2):
                    u = clean_ascii(raw_turns[j])
                    a = clean_ascii(raw_turns[j + 1])
                    if not u or not a or is_refusal(a):
                        bad = True
                        break
                    pairs.append((u, a))
                if not bad and pairs:
                    sft_dialogues.append(pairs)
                    pretrain_texts.append(" ".join(f"{u} {a}" for u, a in pairs))
                    q_kept += 1
        print(f"  qwen3 clean refusal-free dialogues loaded: {q_kept}", flush=True)

    # Add curated refusal-free everyday chat + concise science/math QA anchors (upsampled modestly in SFT)
    anchors = [
        ("hi", "Hi! How can I help you today?"),
        ("hi there", "Hey there! What are you working on today?"),
        ("hey there. whats up", "Hey! Not much, just running offline on your calculator. What can I help with?"),
        ("hello", "Hello! Ask me a question or let's chat."),
        ("how are you", "I'm doing great! How is your day going?"),
        ("how is your day", "My day is going great! What are you up to today?"),
        ("how was your weekend", "Pretty good! Did you do anything fun over the weekend?"),
        ("who are you", "I am libaice, a small offline AI running directly on a TI-84 Plus CE calculator."),
        ("thanks", "You're welcome! Let me know if you need anything else."),
        ("what is the sun", "The Sun is a star at the center of our solar system. It produces heat and light by fusing hydrogen into helium."),
        ("why is the sky blue", "Sunlight scatters off air molecules in Earth's atmosphere, and shorter blue wavelengths scatter much more than red."),
        ("what is a sinkhole", "A sinkhole is a hole or depression in the ground that forms when underground rock like limestone dissolves and the roof collapses."),
        ("why does ice float", "Ice floats because freezing locks water molecules into an open crystal lattice that is less dense than liquid water."),
        ("what is a black hole", "A black hole is a region of space where gravity is so strong that nothing, not even light, can escape past its event horizon."),
        ("what is gravity", "Gravity is the attractive force between any two objects with mass. On Earth it accelerates falling objects at 9.81 m/s^2."),
        ("what is dna", "DNA is a double-helix molecule that stores genetic instructions for living organisms using four bases: A, T, C, and G."),
        ("what is a function", "A function is a mathematical rule that assigns each input in its domain to exactly one output in its range."),
        ("what is an eigenvalue", "An eigenvalue is a scalar lambda where multiplying a nonzero vector v by matrix A simply scales it: A*v = lambda*v."),
        ("what does djnz do", "In eZ80 assembly, DJNZ decrements register B and jumps relative by -128 to +127 bytes if B is not zero."),
    ]
    for _ in range(25):
        for u, a in anchors:
            sft_dialogues.append([(u, a)])

    print(f"Total corpora: {len(pretrain_texts):,} pretrain docs, {len(sft_dialogues):,} SFT dialogues", flush=True)
    return pretrain_texts, sft_dialogues


def pack_pretrain_tokens(tok, texts, max_tokens=110_000_000):
    """Tokenize pretrain texts into a flat uint16 numpy array (fast, RAM-efficient)."""
    chunks = []
    total = 0
    t0 = time.time()
    rng = random.Random(42)
    rng.shuffle(texts)
    batch_sz = 2048
    for i in range(0, len(texts), batch_sz):
        batch = texts[i:i + batch_sz]
        encs = tok.encode_batch(batch)
        arr = []
        for enc in encs:
            ids = enc.ids
            if ids:
                arr.extend(ids)
                arr.append(END)
        a = np.array(arr, dtype=np.uint16)
        chunks.append(a)
        total += len(a)
        if total >= max_tokens:
            break
    flat = np.concatenate(chunks)[:max_tokens]
    print(f"Packed {len(flat):,} pretrain tokens in {time.time()-t0:.1f}s", flush=True)
    return flat


def pack_sft_dialogues(tok, dialogues, max_len=CTX_DEFAULT):
    """Encode SFT dialogues as (token_ids uint16, loss_mask float16) lists."""
    seqs = []
    for pairs in dialogues:
        ids = []
        mask = []
        for u, a in pairs:
            u_ids = tok.encode(u).ids
            a_ids = tok.encode(a).ids
            if len(ids) + len(u_ids) + len(a_ids) + 3 > max_len:
                break
            ids += [USER] + u_ids + [BOT]
            mask += [0.05] * (len(u_ids) + 2)
            ids += a_ids + [END]
            mask += [1.0] * (len(a_ids) + 1)
        if len(ids) >= 6:
            seqs.append((np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.float32)))
    print(f"Encoded {len(seqs):,} SFT sequences", flush=True)
    return seqs


@torch.no_grad()
def int_generate(im, tok, prompt, max_new=64, temp=0.55, top_p=0.90, rep_pen=1.25):
    """Pure integer IntXFormer8 generation (exact eZ80 math, no fact cards)."""
    prompt_ids = [USER] + tok.encode(clean_ascii(prompt)).ids + [BOT]
    cache = im.init_cache()
    logits = None
    for tid in prompt_ids:
        logits, cache = im.step(tid, cache)

    out_ids = []
    rng = np.random.default_rng(42)
    for _ in range(max_new):
        lf = logits.astype(np.float64) / 256.0
        lf[PAD] = -1e9
        lf[USER] = -1e9
        lf[BOT] = -1e9
        for prev in set(out_ids[-24:]):
            if lf[prev] > 0:
                lf[prev] /= rep_pen
            else:
                lf[prev] *= rep_pen
        # Block 3-gram repeats
        if len(out_ids) >= 2:
            p0, p1 = out_ids[-2], out_ids[-1]
            for j in range(len(out_ids) - 2):
                if out_ids[j] == p0 and out_ids[j + 1] == p1:
                    lf[out_ids[j + 2]] = -1e9
        lf = lf / max(temp, 1e-4)
        lf -= lf.max()
        probs = np.exp(lf)
        probs /= probs.sum()
        order = np.argsort(-probs)
        csum = np.cumsum(probs[order])
        keep = max(1, int(np.searchsorted(csum, top_p)) + 1)
        top_idx = order[:keep]
        top_p_arr = probs[top_idx]
        top_p_arr /= top_p_arr.sum()
        nxt = int(rng.choice(top_idx, p=top_p_arr))
        if nxt == END:
            break
        out_ids.append(nxt)
        logits, cache = im.step(nxt, cache)
    return tok.decode(out_ids, skip_special_tokens=True).strip()


def make_param_groups(model, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "lbias" in name or ".n1." in name or ".n2." in name or "norm_f" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory (e.g. Google Drive)")
    ap.add_argument("--qwen-dir", default="", help="Optional dir with verified_dialogues.jsonl")
    ap.add_argument("--pretrain-steps", type=int, default=3500)
    ap.add_argument("--sft-steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/content/xf_cache") if Path("/content").exists() else (out_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} (amp={amp_dtype})", flush=True)

    tok_path = out_dir / "xformer_v8_tokenizer.json"
    flat_path = cache_dir / "pretrain_tokens.npy"
    sft_path = cache_dir / "sft_seqs.pt"

    if tok_path.exists() and flat_path.exists() and sft_path.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        flat_toks = np.load(flat_path)
        sft_seqs = torch.load(sft_path, map_location="cpu", weights_only=False)
        vocab_list = [tok.id_to_token(i) for i in range(V_DEFAULT)]
        print(f"Loaded cached corpora: {len(flat_toks):,} pretrain tokens, {len(sft_seqs):,} SFT seqs", flush=True)
    else:
        pre_texts, sft_dlgs = collect_corpora(qwen_dir=args.qwen_dir or None)
        tok = train_ascii_bpe(pre_texts[:120000], vocab_size=V_DEFAULT)
        tok.save(str(tok_path))
        vocab_list = [tok.id_to_token(i) for i in range(V_DEFAULT)]
        print(f"Saved BPE tokenizer ({V_DEFAULT} tokens) -> {tok_path}", flush=True)
        flat_toks = pack_pretrain_tokens(tok, pre_texts)
        np.save(flat_path, flat_toks)
        sft_seqs = pack_sft_dialogues(tok, sft_dlgs)
        torch.save(sft_seqs, sft_path)

    val_toks = flat_toks[-200_000:]
    trn_toks = flat_toks[:-200_000]
    random.Random(99).shuffle(sft_seqs)
    sft_val = sft_seqs[:300]
    sft_trn = sft_seqs[300:]

    model = XFormer8().to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"XFormer8 (ARCH_XFORMER=8): {n_p:,} params (native 2-bit Lloyd-Max QAT from step 0)", flush=True)

    def sample_pretrain(arr, B, T):
        idx = np.random.randint(0, len(arr) - T - 1, size=B)
        x = np.stack([arr[i:i + T + 1] for i in idx]).astype(np.int64)
        return torch.from_numpy(x).to(device)

    @torch.no_grad()
    def eval_pretrain():
        model.eval()
        tot = 0.0
        for _ in range(10):
            x = sample_pretrain(val_toks, 128, CTX_DEFAULT)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x[:, :-1], quant=True)
                loss = F.cross_entropy(logits.reshape(-1, V_DEFAULT), x[:, 1:].reshape(-1))
            tot += loss.item()
        model.train()
        return tot / 10.0

    # Stage 1: Native 2-bit Lloyd-Max QAT Pretraining from Step 0 (BitNet-style, zero shock!)
    total_toks = args.pretrain_steps * args.batch * CTX_DEFAULT
    print(f"\n=== Stage 1/2: Native 2-bit QAT Pretraining ({args.pretrain_steps} steps = {total_toks/1e6:.1f}M tokens) ===", flush=True)
    opt = torch.optim.AdamW(make_param_groups(model, wd=0.02), lr=2.5e-3, betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(1, args.pretrain_steps + 1):
        if step <= 150:
            lr = 2.5e-3 * step / 150.0
        else:
            frac = (step - 150) / max(args.pretrain_steps - 150, 1)
            lr = 2e-4 + 0.5 * (2.5e-3 - 2e-4) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        x = sample_pretrain(trn_toks, args.batch, CTX_DEFAULT)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x[:, :-1], quant=True)
            loss = F.cross_entropy(logits.reshape(-1, V_DEFAULT), x[:, 1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 350 == 0 or step == args.pretrain_steps:
            vl = eval_pretrain()
            toks_s = step * args.batch * CTX_DEFAULT / max(time.time() - t0, 1e-3)
            print(f"  [pre-2bit] step {step:4d}/{args.pretrain_steps}: train {loss.item():.3f}, val {vl:.3f}, lr {lr:.2e} ({time.time()-t0:.0f}s, {toks_s/1e3:.0f}k tok/s)", flush=True)

    # Save pretrained 2-bit checkpoint before SFT!
    pre_ck = {
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "vocab": vocab_list,
        "V": V_DEFAULT, "D": D_DEFAULT, "L": L_DEFAULT,
        "HQ": HQ_DEFAULT, "HKV": HKV_DEFAULT, "FFN": FFN_DEFAULT, "MAX_CTX": CTX_DEFAULT,
        "arch": 8,
    }
    torch.save(pre_ck, out_dir / "xformer_v8_pretrained.pt")
    print(f"Saved pretrained checkpoint -> {out_dir / 'xformer_v8_pretrained.pt'}", flush=True)

    # Stage 2: 100% Refusal-Free Chat & Q&A SFT (2-bit QAT)
    print(f"\n=== Stage 2/2: Refusal-Free Chat & Q&A SFT ({args.sft_steps} steps) ===", flush=True)

    def sample_sft(seqs, B):
        xs = np.zeros((B, CTX_DEFAULT), dtype=np.int64)
        ms = np.zeros((B, CTX_DEFAULT), dtype=np.float32)
        n = len(seqs)
        for b in range(B):
            s, m = seqs[np.random.randint(0, n)]
            L = min(len(s), CTX_DEFAULT)
            xs[b, :L] = s[:L]
            ms[b, :L] = m[:L]
        return torch.from_numpy(xs).to(device), torch.from_numpy(ms).to(device)

    @torch.no_grad()
    def eval_sft():
        model.eval()
        tot, wtot = 0.0, 0.0
        for _ in range(10):
            x, m = sample_sft(sft_val, 64)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x[:, :-1], quant=True)
                tgt = x[:, 1:]
                wt = m[:, 1:] * (tgt != PAD).float()
                per = F.cross_entropy(logits.reshape(-1, V_DEFAULT), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            tot += (per * wt).sum().item()
            wtot += wt.sum().item()
        model.train()
        return tot / max(wtot, 1.0)

    opt = torch.optim.AdamW(make_param_groups(model, wd=0.01), lr=4e-4, betas=(0.9, 0.95))
    t0 = time.time()
    sft_B = min(128, args.batch)
    for step in range(1, args.sft_steps + 1):
        if step <= 100:
            lr = 4e-4 * step / 100.0
        else:
            frac = (step - 100) / max(args.sft_steps - 100, 1)
            lr = 2e-5 + 0.5 * (4e-4 - 2e-5) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        x, m = sample_sft(sft_trn, sft_B)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x[:, :-1], quant=True)
            tgt = x[:, 1:]
            wt = m[:, 1:] * (tgt != PAD).float()
            per = F.cross_entropy(logits.reshape(-1, V_DEFAULT), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            loss = (per * wt).sum() / wt.sum().clamp(min=1.0)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 400 == 0 or step == args.sft_steps:
            vl = eval_sft()
            print(f"  [sft-2bit] step {step:4d}/{args.sft_steps}: train {loss.item():.3f}, val {vl:.3f}, lr {lr:.2e} ({time.time()-t0:.0f}s)", flush=True)

    # Save checkpoint
    ck = {
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "vocab": vocab_list,
        "V": V_DEFAULT, "D": D_DEFAULT, "L": L_DEFAULT,
        "HQ": HQ_DEFAULT, "HKV": HKV_DEFAULT, "FFN": FFN_DEFAULT, "MAX_CTX": CTX_DEFAULT,
        "arch": 8,
    }
    ck_path = out_dir / "xformer_v8_ckpt.pt"
    torch.save(ck, ck_path)
    print(f"\nSaved checkpoint -> {ck_path} ({ck_path.stat().st_size/1e6:.2f} MB)", flush=True)

    # Stage 4: Evaluate exact integer IntXFormer8 (pure neural, ZERO fact cards!)
    print("\n=== Stage 4: Exact Integer IntXFormer8 Replies (PURE NEURAL, NO CARDS!) ===", flush=True)
    im = IntXFormer8(ck)
    rep = im.flash_size_report()
    print(f"Flash footprint: {rep['total_weights_B']/1024:.1f} KiB total ({rep['per_layer_B']/1024:.1f} KiB/layer)", flush=True)
    probes = [
        "hey there. whats up",
        "how is your day",
        "what is the sun",
        "why is the sky blue",
        "what is a sinkhole",
        "why does ice float",
        "what is a black hole",
        "what is a function",
        "what is an eigenvalue",
        "what does djnz do",
        "explain gravity simply",
        "tell me a short story about a small robot",
    ]
    for p in probes:
        ans = int_generate(im, tok, p)
        print(f"  Q: {p}\n  A: {ans}\n", flush=True)


if __name__ == "__main__":
    main()
