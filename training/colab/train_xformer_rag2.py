import math, random, re, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lm"))
sys.path.insert(0, str(HERE))
from xformer import XFormer8, IntXFormer8, V_DEFAULT, CTX_DEFAULT, PAD, USER, BOT, END
from train_xformer_rag import WeightedKnowledgeBank, build_demo_knowledge_bank, clean_ascii, words_of

def split_sents(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 20]

def make_q_from_sent(sent):
    """Turn a definitional/factual sentence into a natural question."""
    m = re.match(r"^(?:A |An |The )?([A-Za-z0-9 -]{2,32}?) (?:is|are) (?:a |an |the )?", sent)
    if m:
        subj = m.group(1).strip()
        verb = "are" if " are " in sent[:len(subj)+12] else "is"
        return random.choice([f"what {verb} {subj.lower()}?", f"explain {subj.lower()}", f"tell me about {subj.lower()}"])
    ws = words_of(sent)
    if len(ws) >= 2:
        return random.choice([f"explain {ws[0]} and {ws[1]}", f"what about {ws[0]} {ws[1]}?", f"tell me about {ws[0]}"])
    return "summarize this fact"

def collect_clean_rag():
    from datasets import load_dataset
    examples = []

    # 1. SciQ: ONLY clean full-sentence answers grounded in concise support (<= 200 chars)
    print("Loading SciQ (full-sentence grounded QA)...", flush=True)
    for row in load_dataset("allenai/sciq", split="train"):
        sup = clean_ascii(row.get("support",""))
        q = clean_ascii(row.get("question",""))
        ans = clean_ascii(row.get("correct_answer",""))
        if not sup or not q or not ans or len(q) > 100: continue
        sents = split_sents(sup)
        if not sents: continue
        rel = [s for s in sents if ans.lower() in s.lower()]
        ctx = " ".join(sents[:2])[:200]
        target = (rel[0] if rel else sents[0])[:180]
        if len(ctx) >= 30 and len(target) >= 20:
            examples.append((ctx, q, target))
    print(f"  SciQ full-sentence: {len(examples):,}", flush=True)

    # 2. Cosmopedia-100k: 1-2 sentence clean fact extraction & selective sentence QA!
    print("Streaming Cosmopedia-100k (clean sentence-grounded RAG)...", flush=True)
    c_cnt = 0
    for row in load_dataset("HuggingFaceTB/cosmopedia-100k", split="train", streaming=True):
        if c_cnt >= 22000: break
        txt = clean_ascii(row.get("text",""))
        sents = [s for s in split_sents(txt[:700]) if 30 <= len(s) <= 150]
        if not sents: continue
        if len(sents) >= 2 and len(sents[0]) + len(sents[1]) + 1 <= 210:
            ctx = sents[0] + " " + sents[1]
            # 50% ask about full fact, 25% ask about sent 1, 25% ask about sent 2
            r = random.random()
            if r < 0.5:
                examples.append((ctx, make_q_from_sent(sents[0]), ctx))
            elif r < 0.75:
                examples.append((ctx, make_q_from_sent(sents[0]), sents[0]))
            else:
                examples.append((ctx, make_q_from_sent(sents[1]), sents[1]))
        else:
            ctx = sents[0]
            examples.append((ctx, make_q_from_sent(ctx), ctx))
        c_cnt += 1
    print(f"  Cosmopedia RAG: {c_cnt:,}", flush=True)

    # 3. SQuAD v2 UNANSWERABLES ONLY -> honest IDK when [fact: none] (zero 1-word spans!)
    print("Loading SQuAD v2 unanswerables (honest IDK)...", flush=True)
    sn = 0
    for row in load_dataset("rajpurkar/squad_v2", split="train", streaming=True):
        if sn >= 4500: break
        q = clean_ascii(row.get("question",""))
        if not row.get("answers",{}).get("text") and q and len(q) <= 100:
            idk = random.choice([
                "I don't have information on that in my knowledge bank.",
                "I'm not sure about that - it isn't in my knowledge bank.",
            ])
            examples.append(("none", q, idk))
            sn += 1
    print(f"  Honest IDK: {sn:,}", flush=True)

    # 4. Everyday chat ([fact: none])
    chats = [
        ("hi", "Hi! How can I help you today?"),
        ("hi there", "Hey there! What would you like to ask or chat about?"),
        ("hey", "Hey! Ready to help whenever you are."),
        ("hey there. whats up", "Hey! Not much, just running offline on your TI-84 Plus CE. What's up with you?"),
        ("hello", "Hello! What can I help you with today?"),
        ("how are you", "I'm doing great! How is your day going?"),
        ("how is your day", "My day is going great! What are you working on today?"),
        ("how was your weekend", "Pretty good! Did you do anything fun?"),
        ("thanks", "You're welcome! Let me know if you have another question."),
        ("bye", "See you later!"),
        ("who are you", "I am libaice, an offline AI running directly on your TI-84 Plus CE calculator."),
    ]
    for _ in range(100):
        for u, a in chats: examples.append(("none", u, a))

    random.Random(42).shuffle(examples)
    return examples

@torch.no_grad()
def int_rag_gen(im, tok, fact, prompt, max_new=56, temp=0.10):
    ctx = fact[:200] if fact else "none"
    inp = f"[fact: {ctx}] {clean_ascii(prompt)}"
    ids = [USER] + tok.encode(inp).ids[:CTX_DEFAULT - 48] + [BOT]
    cache = im.init_cache()
    logits = None
    for tid in ids: logits, cache = im.step(tid, cache)
    out_ids, rng = [], np.random.default_rng(7)
    for _ in range(min(max_new, CTX_DEFAULT - len(ids) - 1)):
        lf = logits.astype(np.float64) / 256.0
        lf[PAD] = lf[USER] = lf[BOT] = -1e9
        if len(out_ids) >= 2:
            p0, p1 = out_ids[-2], out_ids[-1]
            for j in range(len(out_ids) - 2):
                if out_ids[j] == p0 and out_ids[j+1] == p1: lf[out_ids[j+2]] = -1e9
        if temp <= 0.05:
            nxt = int(np.argmax(lf))
        else:
            lf = lf / temp; lf -= lf.max()
            probs = np.exp(lf); probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
        if nxt == END: break
        out_ids.append(nxt); logits, cache = im.step(nxt, cache)
    return tok.decode(out_ids, skip_special_tokens=True).strip()

out_dir = Path("/content/drive/MyDrive/libaice_xformer_v8")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(out_dir / "xformer_v8_tokenizer.json"))
pre_ck = torch.load(out_dir / "xformer_v8_pretrained.pt", map_location="cpu", weights_only=False)
model = XFormer8().to(device); model.load_state_dict(pre_ck["state"])

exs = collect_clean_rag()
seqs = []
for fact, q, a in exs:
    u_ids, a_ids = tok.encode(f"[fact: {fact}] {q}").ids, tok.encode(a).ids
    if len(u_ids) + len(a_ids) + 3 > CTX_DEFAULT: continue
    seqs.append((np.array([USER]+u_ids+[BOT]+a_ids+[END], np.uint16), np.array([0.0]*(len(u_ids)+2)+[1.0]*(len(a_ids)+1), np.float32)))
val_s, trn_s = seqs[:400], seqs[400:]
print(f"Encoded {len(trn_s):,} train / {len(val_s):,} val full-sentence RAG sequences", flush=True)

def sbatch(pool, B):
    xs, ms = np.zeros((B, CTX_DEFAULT), np.int64), np.zeros((B, CTX_DEFAULT), np.float32)
    for b in range(B):
        s, m = pool[np.random.randint(0, len(pool))]; L = min(len(s), CTX_DEFAULT)
        xs[b,:L], ms[b,:L] = s[:L], m[:L]
    return torch.from_numpy(xs).to(device), torch.from_numpy(ms).to(device)

decay = [p for n,p in model.named_parameters() if p.ndim > 1 and "lbias" not in n]
nodec = [p for n,p in model.named_parameters() if p.ndim <= 1 or "lbias" in n]
opt = torch.optim.AdamW([{"params":decay,"weight_decay":0.01},{"params":nodec,"weight_decay":0.0}], lr=6e-4, betas=(0.9,0.95))
t0 = time.time()
for step in range(1, 2001):
    lr = (6e-4*step/100.0) if step <= 100 else (2e-5 + 0.5*(6e-4-2e-5)*(1.0 + math.cos(math.pi*(step-100)/1900.0)))
    for g in opt.param_groups: g["lr"] = lr
    x, m = sbatch(trn_s, 128); opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp, enabled=(device.type=="cuda")):
        logits = model(x[:,:-1], quant=True); tgt = x[:,1:]; wt = m[:,1:]*(tgt!=PAD).float()
        loss = (F.cross_entropy(logits.reshape(-1, V_DEFAULT), tgt.reshape(-1), reduction="none").reshape(tgt.shape)*wt).sum()/wt.sum().clamp(min=1.0)
    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 400 == 0:
        model.eval()
        with torch.no_grad():
            tot = wtot = 0.0
            for _ in range(10):
                vx, vm = sbatch(val_s, 64)
                with torch.autocast(device_type=device.type, dtype=amp, enabled=(device.type=="cuda")):
                    vl = model(vx[:,:-1], quant=True); vt = vx[:,1:]; vw = vm[:,1:]*(vt!=PAD).float()
                    p = F.cross_entropy(vl.reshape(-1, V_DEFAULT), vt.reshape(-1), reduction="none").reshape(vt.shape)
                tot += (p*vw).sum().item(); wtot += vw.sum().item()
        model.train()
        print(f"  [rag2-2bit] step {step:4d}/2000: train {loss.item():.3f}, val {tot/max(wtot,1):.3f} ({time.time()-t0:.0f}s)", flush=True)

rag_ck = dict(pre_ck); rag_ck["state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
torch.save(rag_ck, out_dir / "xformer_v8_rag2.pt")

print("\n=== Exact Integer IntXFormer8 (Full-Sentence RAG2) + Weighted KB ===", flush=True)
im = IntXFormer8(rag_ck); kb = WeightedKnowledgeBank(build_demo_knowledge_bank())
for q in [
    "hey there. whats up", "how is your day", "what is the sun", "how does the sun make energy?",
    "how hot is the sun?", "why is the sky blue", "what is a sinkhole", "why does ice float",
    "what is a black hole", "what is a function", "what is an eigenvalue", "what does djnz do",
    "explain gravity simply", "who won the 1998 world cup?",
]:
    fact, sc = kb.retrieve(q)
    ans = int_rag_gen(im, tok, fact, q, temp=0.05)
    print(f"  Q: {q} [{'KB '+f'{sc:.1f}' if fact else 'NONE'}]\n  A: {ans}\n", flush=True)

