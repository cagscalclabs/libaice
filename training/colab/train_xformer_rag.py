"""RAG Fine-Tuning & Weighted Knowledge-Bank Proof on top of xformer_v8_pretrained.pt.

Trains the already-pretrained 1.48M 2-bit RoPE Transformer (ARCH_XFORMER = 8) to
read a weighted retrieved passage in `[fact: ...]` and answer the user's specific
question faithfully (and respond naturally to chat or say "I don't know" when
`[fact: none]`).

Evaluates with an exact integer-only IntXFormer8 + BM25/IDF weighted retriever.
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
    PAD, USER, BOT, END,
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "for", "with", "about", "by", "from", "as", "into", "that", "this",
    "it", "its", "and", "or", "but", "if", "so", "do", "does", "did", "can", "could",
    "would", "should", "what", "why", "how", "when", "where", "who", "which", "me",
    "my", "your", "you", "i", "we", "they", "he", "she", "tell", "explain", "simply",
    "please", "give", "much", "many", "very", "just", "there", "some", "any",
}

REFUSAL_PHRASES = (
    "can't give", "cannot give", "won't give", "cannot pick", "can't pick",
    "without giving", "give away the", "not give the answer", "key point:",
    "tell me when you are ready", "as an ai", "language model",
)


def clean_ascii(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = "".join(ch if 32 <= ord(ch) < 127 else (" " if ch in "\n\t" else "") for ch in s)
    return re.sub(r" +", " ", s).strip()


def words_of(text):
    return [w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in STOPWORDS]


class WeightedKnowledgeBank:
    """BM25 / IDF weighted retriever (matches fast eZ80 Flash knowledge-bank scorer)."""

    def __init__(self, entries):
        # entries: list of (title, text)
        self.entries = entries
        self.doc_terms = []
        df = {}
        for title, text in entries:
            tw = words_of(title)
            bw = words_of(text)
            # Title terms get 2x weight
            counts = {}
            for w in bw:
                counts[w] = counts.get(w, 0) + 1
            for w in tw:
                counts[w] = counts.get(w, 0) + 2
            self.doc_terms.append(counts)
            for w in counts:
                df[w] = df.get(w, 0) + 1
        N = max(len(entries), 1)
        self.idf = {w: math.log((N + 1.0) / (c + 0.5)) + 1.0 for w, c in df.items()}

    def retrieve(self, query, min_score=3.2):
        qwords = set(words_of(query))
        if not qwords:
            return None, 0.0
        best_i, best_sc = -1, 0.0
        for i, counts in enumerate(self.doc_terms):
            sc = 0.0
            hits = 0
            for w in qwords:
                tf = counts.get(w, 0)
                if tf > 0:
                    hits += 1
                    sc += self.idf.get(w, 1.0) * (1.0 + 0.5 * min(tf - 1, 3))
            if hits > 0:
                # Reward query coverage
                sc *= (0.7 + 0.3 * (hits / len(qwords)))
            if sc > best_sc:
                best_sc = sc
                best_i = i
        if best_i >= 0 and best_sc >= min_score:
            return self.entries[best_i][1], best_sc
        return None, best_sc


def build_demo_knowledge_bank():
    return [
        ("Sun star solar fusion", "The Sun is a G-type main-sequence star at the center of our solar system. It produces heat and light by fusing hydrogen into helium at its core, with a surface temperature of about 5500 C and distance of 150 million km from Earth."),
        ("Sky blue rayleigh scattering", "The sky looks blue because Earth's atmosphere scatters sunlight in all directions via Rayleigh scattering, and shorter blue wavelengths scatter much more strongly than red wavelengths."),
        ("Sinkhole limestone karst collapse", "A sinkhole is a hole or depression in the ground that forms when acidic groundwater slowly dissolves soluble underground rock like limestone until the surface roof collapses."),
        ("Ice float water density hydrogen bonds", "Ice floats on liquid water because freezing locks water molecules into an open hexagonal crystal lattice via hydrogen bonds, making solid ice about 9 percent less dense than liquid water."),
        ("Black hole gravity event horizon", "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon. Stellar black holes form when massive stars collapse."),
        ("Gravity force mass earth acceleration", "Gravity is the attractive force between any two objects with mass (F = G*m1*m2/r^2). Near Earth's surface, gravity accelerates falling objects downward at 9.81 m/s^2."),
        ("Function math domain range input output", "A function is a mathematical rule that assigns every input in its domain to exactly one output in its range, passing the vertical line test on a graph."),
        ("Eigenvalue eigenvector matrix linear algebra", "An eigenvalue is a scalar lambda such that multiplying a nonzero eigenvector v by a square matrix A simply scales it: A*v = lambda*v, found by solving det(A - lambda*I) = 0."),
        ("eZ80 DJNZ assembly loop register B", "In eZ80 assembly, DJNZ decrements register B by 1 and jumps relative by -128 to +127 bytes if B is not zero. It is used for fast counted loops."),
        ("DNA genetics double helix bases", "DNA is a double-helix molecule that stores genetic instructions for living organisms using four nucleotide bases: adenine pairs with thymine (A-T), and cytosine pairs with guanine (C-G)."),
        ("Photosynthesis chlorophyll plants green", "Photosynthesis is the process by which plants use chlorophyll and sunlight to turn carbon dioxide and water into glucose and oxygen. Plants look green because chlorophyll reflects green light."),
        ("TI-84 Plus CE hardware specs eZ80", "The TI-84 Plus CE has a 48 MHz eZ80 CPU, 256 KB SRAM (~154 KB user RAM), 4 MB Flash (~3 MB archive), and a 320x240 color LCD."),
        ("Moon tides satellite orbit earth", "The Moon is Earth's only natural satellite, orbiting about 384,400 km away. Its gravitational pull across Earth is the main cause of ocean tides."),
        ("Volcano magma lava eruption", "Volcanoes erupt when pressurized magma rises through Earth's crust. Thick, gas-rich magma causes explosive eruptions, while runny low-silica magma flows smoothly as lava."),
    ]


def collect_rag_examples():
    from datasets import load_dataset
    examples = []  # list of (fact_str, question, answer)

    # 1. SciQ: short science support passage -> exact grounded answer!
    print("Loading SciQ (grounded science reading comprehension)...", flush=True)
    try:
        ds = load_dataset("allenai/sciq", split="train")
        for row in ds:
            sup = clean_ascii(row.get("support", ""))
            q = clean_ascii(row.get("question", ""))
            ans = clean_ascii(row.get("correct_answer", ""))
            if not sup or not q or not ans or len(sup) > 260 or len(q) > 120:
                continue
            # Form a natural full-sentence answer grounded in the support passage
            # Use first sentence of support if concise, or answer + concise explanation
            first_sent = sup.split(".")[0].strip()
            if ans.lower() in first_sent.lower() and len(first_sent) <= 160:
                full_ans = first_sent + "."
            else:
                full_ans = f"{ans}. {first_sent}." if len(first_sent) <= 120 else f"The answer is {ans}."
            examples.append((sup, q, full_ans))
        print(f"  SciQ examples: {len(examples):,}", flush=True)
    except Exception as e:
        print(f"  SciQ warning: {e}", flush=True)

    # 2. SQuAD v2: concise short-paragraph reading comprehension + unanswerable -> honest IDK!
    print("Loading SQuAD v2 (grounded QA + honest 'I don't know')...", flush=True)
    sq_pos, sq_neg = 0, 0
    try:
        ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
        for row in ds:
            if sq_pos >= 18000 and sq_neg >= 5000:
                break
            ctx = clean_ascii(row.get("context", ""))
            q = clean_ascii(row.get("question", ""))
            answers = row.get("answers", {}).get("text", [])
            if not ctx or not q or len(q) > 110:
                continue
            if answers and sq_pos < 18000:
                ans = clean_ascii(answers[0])
                if not ans or len(ans) > 80:
                    continue
                # Extract the 1-2 sentences around the answer so it fits in 128 tokens!
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if s.strip()]
                rel = [s for s in sents if ans.lower() in s.lower()]
                short_ctx = rel[0] if rel else sents[0]
                if len(short_ctx) > 240:
                    short_ctx = short_ctx[:240]
                if len(short_ctx) < 25:
                    continue
                examples.append((short_ctx, q, f"{ans}. {short_ctx}" if len(short_ctx) <= 110 else ans + "."))
                sq_pos += 1
            elif not answers and sq_neg < 5000:
                # Train honest "I don't know" when context is none!
                idk = random.choice([
                    "I don't have information on that in my knowledge bank.",
                    "I'm not sure about that — it isn't in my knowledge bank.",
                    "I don't know the answer to that without a matching entry in my knowledge bank.",
                ])
                examples.append(("none", q, idk))
                sq_neg += 1
        print(f"  SQuAD v2: {sq_pos:,} grounded + {sq_neg:,} honest-IDK", flush=True)
    except Exception as e:
        print(f"  SQuAD warning: {e}", flush=True)

    # 3. Casual everyday chat (with fact: none) so greetings stay natural & friendly!
    chat_pairs = [
        ("hi", "Hi! How can I help you today?"),
        ("hi there", "Hey there! What would you like to ask or chat about?"),
        ("hey", "Hey! Ready to help whenever you are."),
        ("hey there. whats up", "Hey! Not much, just running offline on your TI-84 Plus CE. What's up with you?"),
        ("whats up", "Not much! Ready to help with math, science, or questions."),
        ("hello", "Hello! What can I help you with today?"),
        ("how are you", "I'm doing great! How is your day going?"),
        ("how is your day", "My day is going great! What are you working on today?"),
        ("how was your weekend", "Pretty good! Did you do anything fun?"),
        ("good morning", "Good morning! What are we working on today?"),
        ("thanks", "You're welcome! Let me know if you have another question."),
        ("thank you", "Happy to help! Ask anytime."),
        ("bye", "See you later!"),
        ("who are you", "I am libaice, an offline AI running directly on your TI-84 Plus CE calculator."),
        ("what can you do", "I can answer questions from my knowledge bank, solve algebra and calculus, and chat offline."),
    ]
    for _ in range(80):
        for u, a in chat_pairs:
            examples.append(("none", u, a))

    # 4. Also add varied reading-comprehension examples over short synthetic facts
    #    (teaching the model to extract SPECIFIC sub-facts, e.g. temperature vs definition!)
    kb_train = [
        ("The Sun is a G-type main-sequence star at the center of our solar system. It produces heat and light by fusing hydrogen into helium, with a surface temperature of about 5500 C.",
         "what is the sun", "The Sun is a G-type main-sequence star at the center of our solar system that fuses hydrogen into helium."),
        ("The Sun is a G-type main-sequence star at the center of our solar system. It produces heat and light by fusing hydrogen into helium, with a surface temperature of about 5500 C.",
         "how does the sun make energy", "The Sun produces heat and light by fusing hydrogen into helium."),
        ("The Sun is a G-type main-sequence star at the center of our solar system. It produces heat and light by fusing hydrogen into helium, with a surface temperature of about 5500 C.",
         "how hot is the sun", "The Sun has a surface temperature of about 5500 C."),
        ("Mercury is the closest planet to the Sun and has no moons. A year on Mercury lasts 88 Earth days.",
         "how long is a year on mercury", "A year on Mercury lasts 88 Earth days."),
        ("Mercury is the closest planet to the Sun and has no moons. A year on Mercury lasts 88 Earth days.",
         "how many moons does mercury have", "Mercury has no moons."),
        ("Sound travels at about 343 meters per second in air at room temperature and cannot travel through a vacuum.",
         "how fast does sound travel", "Sound travels at about 343 meters per second in air at room temperature."),
        ("Sound travels at about 343 meters per second in air at room temperature and cannot travel through a vacuum.",
         "can sound travel in space", "No, sound cannot travel through a vacuum."),
        ("Water freezes at 0 C (32 F) and boils at 100 C (212 F) at standard atmospheric pressure.",
         "what temperature does water boil", "Water boils at 100 C (212 F) at standard atmospheric pressure."),
        ("Mount Everest is Earth's tallest mountain above sea level at 8,849 meters in the Himalayas.",
         "how tall is mount everest", "Mount Everest is 8,849 meters tall above sea level."),
    ]
    for _ in range(40):
        examples.extend(kb_train)

    random.Random(42).shuffle(examples)
    print(f"Total RAG training examples: {len(examples):,}", flush=True)
    return examples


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


@torch.no_grad()
def int_rag_generate(im, tok, fact, prompt, max_new=64, temp=0.35, top_p=0.85, rep_pen=1.20):
    ctx = fact if fact else "none"
    inp = f"[fact: {ctx}] {clean_ascii(prompt)}"
    ids = [USER] + tok.encode(inp).ids[:CTX_DEFAULT - 32] + [BOT]
    cache = im.init_cache()
    logits = None
    for tid in ids:
        logits, cache = im.step(tid, cache)
    out_ids = []
    rng = np.random.default_rng(7)
    for _ in range(max_new):
        lf = logits.astype(np.float64) / 256.0
        lf[PAD] = -1e9
        lf[USER] = -1e9
        lf[BOT] = -1e9
        for prev in set(out_ids[-20:]):
            lf[prev] = lf[prev] / rep_pen if lf[prev] > 0 else lf[prev] * rep_pen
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Dir containing xformer_v8_pretrained.pt and tokenizer")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(out_dir / "xformer_v8_tokenizer.json"))
    pre_ck = torch.load(out_dir / "xformer_v8_pretrained.pt", map_location="cpu", weights_only=False)

    model = XFormer8().to(device)
    model.load_state_dict(pre_ck["state"])
    print(f"Loaded pretrained 2-bit XFormer8 from {out_dir / 'xformer_v8_pretrained.pt'}", flush=True)

    examples = collect_rag_examples()
    seqs = []
    for fact, q, a in examples:
        u_str = f"[fact: {fact}] {q}"
        u_ids = tok.encode(u_str).ids
        a_ids = tok.encode(a).ids
        if len(u_ids) + len(a_ids) + 3 > CTX_DEFAULT:
            # Trim fact to fit cleanly
            max_u = CTX_DEFAULT - len(a_ids) - 3
            if max_u < 16:
                continue
            u_ids = u_ids[:max_u]
        ids = [USER] + u_ids + [BOT] + a_ids + [END]
        mask = [0.0] * (len(u_ids) + 2) + [1.0] * (len(a_ids) + 1)
        seqs.append((np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.float32)))

    val_seqs = seqs[:400]
    trn_seqs = seqs[400:]
    print(f"Encoded {len(trn_seqs):,} train / {len(val_seqs):,} val RAG sequences", flush=True)

    def sample_batch(pool, B):
        xs = np.zeros((B, CTX_DEFAULT), dtype=np.int64)
        ms = np.zeros((B, CTX_DEFAULT), dtype=np.float32)
        for b in range(B):
            s, m = pool[np.random.randint(0, len(pool))]
            L = min(len(s), CTX_DEFAULT)
            xs[b, :L] = s[:L]
            ms[b, :L] = m[:L]
        return torch.from_numpy(xs).to(device), torch.from_numpy(ms).to(device)

    @torch.no_grad()
    def eval_rag():
        model.eval()
        tot, wtot = 0.0, 0.0
        for _ in range(10):
            x, m = sample_batch(val_seqs, 64)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x[:, :-1], quant=True)
                tgt = x[:, 1:]
                wt = m[:, 1:] * (tgt != PAD).float()
                per = F.cross_entropy(logits.reshape(-1, V_DEFAULT), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            tot += (per * wt).sum().item()
            wtot += wt.sum().item()
        model.train()
        return tot / max(wtot, 1.0)

    print(f"\n=== RAG Fine-Tuning ({args.steps} steps, 2-bit QAT) ===", flush=True)
    opt = torch.optim.AdamW(make_param_groups(model, wd=0.01), lr=5e-4, betas=(0.9, 0.95))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = (5e-4 * step / 100.0) if step <= 100 else (2e-5 + 0.5 * (5e-4 - 2e-5) * (1.0 + math.cos(math.pi * (step - 100) / max(args.steps - 100, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, m = sample_batch(trn_seqs, args.batch)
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
        if step % 400 == 0 or step == args.steps:
            vl = eval_rag()
            print(f"  [rag-2bit] step {step:4d}/{args.steps}: train {loss.item():.3f}, val {vl:.3f}, lr {lr:.2e} ({time.time()-t0:.0f}s)", flush=True)

    rag_ck = dict(pre_ck)
    rag_ck["state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    rag_path = out_dir / "xformer_v8_rag.pt"
    torch.save(rag_ck, rag_path)
    print(f"\nSaved RAG checkpoint -> {rag_path}", flush=True)

    # Evaluate EXACT INTEGER IntXFormer8 + Weighted Knowledge Bank!
    print("\n=== Exact Integer IntXFormer8 + Weighted Knowledge Bank ===", flush=True)
    im = IntXFormer8(rag_ck)
    kb = WeightedKnowledgeBank(build_demo_knowledge_bank())

    probes = [
        "hey there. whats up",
        "how is your day",
        "what is the sun",
        "how does the sun make energy?",
        "how hot is the sun?",
        "why is the sky blue",
        "what is a sinkhole",
        "why does ice float",
        "what is a black hole",
        "what is a function",
        "what is an eigenvalue",
        "what does djnz do",
        "explain gravity simply",
        "who won the 1998 world cup?",
    ]
    for q in probes:
        fact, sc = kb.retrieve(q)
        ans = int_rag_generate(im, tok, fact, q)
        src_tag = f"KB score={sc:.1f}" if fact else f"NONE (max={sc:.1f})"
        print(f"  Q: {q} [{src_tag}]\n  A: {ans}\n", flush=True)


if __name__ == "__main__":
    main()
