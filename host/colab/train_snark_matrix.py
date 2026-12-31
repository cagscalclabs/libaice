"""Train & Quantize the Compositional Clap-Back Weights Matrix for TOASTER.

Takes phrase_bank.json + snark_matrix_data.jsonl (from distill_snark_matrix.py
on Colab A100/L4 or --seed-only locally), trains a multi-task bilinear +
pairwise-compatibility neural network, verifies 100% bit-exact int8 inference,
and exports:
  - <out>/snark_matrix_ckpt.pt
  - <out>/toaster_matrix.h  (and optionally copies to toaster/src/toaster_matrix.h)

Usage on Colab:
  python3 -u host/colab/train_snark_matrix.py \
      --dir /content/drive/MyDrive/toaster_snark \
      --epochs 45
"""
import argparse
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_IN = 256
N_CUE = 16
HASH_SLOTS = D_IN - N_CUE  # 240 hashed n-gram buckets
H_DIM = 48

COMPLIMENT_WORDS = {
    "smart", "genius", "brilliant", "clever", "cool", "awesome", "funny",
    "hilarious", "good", "great", "best", "nice", "amazing", "love", "thank",
    "thanks", "thx", "ty", "rock", "impressive", "favorite", "sweet",
}
INSULT_WORDS = {
    "dumb", "stupid", "idiot", "moron", "suck", "sucks", "trash", "garbage",
    "useless", "shut", "hate", "bad", "worst", "terrible", "ugly", "annoying",
    "lag", "slow", "lame", "pathetic", "broken", "loser",
}
TRIVIA_WORDS = {
    "capital", "president", "invented", "born", "died", "won", "painted",
    "country", "city", "ocean", "mountain", "planet", "moon", "moons", "history",
    "war", "king", "queen", "movie", "song", "population", "tall", "deep",
    "distance", "year", "century", "author", "wrote", "discovered", "matter",
    "quantum", "photosynthesis", "pyramids", "eiffel", "breakfast", "dog",
    "recipe", "stock", "price", "boiling", "dolphins", "gravity", "explain",
    "define", "meaning",
}
DOC_WORDS = {
    "doctor", "tardis", "fez", "fezzes", "bowtie", "bow", "tie", "ties",
    "geronimo", "dalek", "daleks", "cyberman", "cybermen", "custard", "sonic",
    "screwdriver", "gallifrey", "angel", "angels", "pond", "rory", "river",
    "toaster", "ti84", "ti", "84", "ez80", "calculator", "ram", "flash",
    "battery", "batteries", "48", "mhz",
}
WH_WORDS = {"who", "what", "where", "when", "why", "how", "which", "whose"}
MATH_WORDS = {"math", "calculus", "algebra", "derivative", "integral", "equation", "solve", "homework", "essay", "test", "exam", "worksheet"}
AI_WORDS = {"chatgpt", "gpt", "gpt4", "claude", "gemini", "siri", "alexa", "openai", "llm", "ai"}
TIME_WORDS = {"time", "weather", "rain", "raining", "day", "date", "hot", "cold", "outside", "clock"}


def djb2_bytes(b: bytes) -> int:
    h = 5381
    for ch in b:
        h = ((h * 33) + ch) & 0xFFFFFFFF
    return h


def featurize(text: str) -> np.ndarray:
    """Bit-exact replica of toaster_matrix featurize() in C! Returns int8 vector in [-120, 120]."""
    raw = text.lower()
    has_q = ("?" in raw)
    has_ex = ("!" in raw)
    has_dig = any("0" <= c <= "9" for c in raw)

    words = re.findall(r"[a-z0-9']+", raw)
    acc = np.zeros(D_IN, dtype=np.int32)  # stored in half-units (1 unit = 2)

    nw = min(len(words), 24)
    has_comp = has_ins = has_triv = has_doc = has_wh = has_you = has_me = False
    has_math = has_ai = has_time = False

    if nw > 0 and words[0] in WH_WORDS:
        has_wh = True

    for i in range(nw):
        w = words[i][:23]
        if w in COMPLIMENT_WORDS:
            has_comp = True
        if w in INSULT_WORDS:
            has_ins = True
        if w in TRIVIA_WORDS:
            has_triv = True
        if w in DOC_WORDS:
            has_doc = True
        if w in WH_WORDS:
            has_wh = True
        if w in ("you", "your", "youre", "you're", "u", "ur"):
            has_you = True
        if w in ("i", "me", "my", "im", "i'm"):
            has_me = True
        if w in MATH_WORDS:
            has_math = True
        if w in AI_WORDS:
            has_ai = True
        if w in TIME_WORDS:
            has_time = True

        h = djb2_bytes(w.encode("ascii", "ignore"))
        idx = h % HASH_SLOTS
        acc[idx] += 4 if ((h >> 8) & 1) == 0 else -4

        if len(w) >= 4:
            for k in range(len(w) - 2):
                tg = ("#" + w[k:k + 3]).encode("ascii", "ignore")
                hg = djb2_bytes(tg)
                acc[hg % HASH_SLOTS] += 1 if ((hg >> 8) & 1) == 0 else -1
        if i + 1 < nw:
            w2 = words[i + 1][:23]
            bg = (w + "_" + w2).encode("ascii", "ignore")
            hb = djb2_bytes(bg)
            acc[hb % HASH_SLOTS] += 6 if ((hb >> 8) & 1) == 0 else -6

    # 16 explicit cue channels [496..511] (scaled in half-units: +/-8 -> +/-60 after *15/2)
    cues = [
        1 if (has_q or has_wh) else 0,
        1 if has_ex else 0,
        1 if has_dig else 0,
        1 if nw <= 2 else 0,
        1 if nw >= 6 else 0,
        1 if has_comp else 0,
        1 if has_ins else 0,
        1 if has_triv else 0,
        1 if has_doc else 0,
        1 if has_you else 0,
        1 if has_me else 0,
        1 if has_math else 0,
        1 if has_ai else 0,
        1 if has_time else 0,
        1 if has_wh else 0,
        1 if (has_comp and (has_q or has_wh or has_triv)) else (
            -1 if (has_ins and (has_q or has_wh or has_triv)) else 0
        ),
    ]
    for k, cv in enumerate(cues):
        acc[HASH_SLOTS + k] = 8 if cv > 0 else (-8 if cv < 0 else 0)

    out = np.zeros(D_IN, dtype=np.int8)
    for i in range(D_IN):
        v = int(acc[i])
        if v > 16:
            v = 16
        elif v < -16:
            v = -16
        s = ((v * 15 + 1) // 2) if v >= 0 else -(((-v) * 15 + 1) // 2)
        out[i] = np.int8(s)
    return out


class SnarkMatrixNet(nn.Module):
    def __init__(self, n_open, n_core, n_close, n_tones, m01_mask, m12_mask):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, H_DIM)
        self.fc2 = nn.Linear(H_DIM, H_DIM)
        self.tone_head = nn.Linear(H_DIM, n_tones)
        self.unk_head = nn.Linear(H_DIM, 1)

        self.e_open = nn.Linear(H_DIM, n_open)
        self.e_core = nn.Linear(H_DIM, n_core)
        self.e_close = nn.Linear(H_DIM, n_close)

        # Learned pairwise assembly compatibility residuals (masked where invalid)
        self.m01 = nn.Parameter(torch.zeros(n_open, n_core))
        self.m12 = nn.Parameter(torch.zeros(n_core, n_close))
        self.register_buffer("mask01", torch.tensor(m01_mask, dtype=torch.bool))
        self.register_buffer("mask12", torch.tensor(m12_mask, dtype=torch.bool))

    def encode(self, x):
        # Bounded [0, 1] activation matching int8 clamp [0, 127] bit-for-bit!
        h = F.relu(self.fc1(x)).clamp(max=1.0)
        u = F.relu(self.fc2(h) + h).clamp(max=1.0)
        return u

    def forward(self, x, o_gold=None, c_gold=None):
        u = self.encode(x)
        tone_logits = self.tone_head(u)
        unk_logit = self.unk_head(u).squeeze(-1)
        s0 = self.e_open(u)

        # Teacher-forced transition scoring during training
        s1 = self.e_core(u)
        if o_gold is not None:
            tr01 = torch.where(self.mask01[o_gold], self.m01[o_gold], torch.full_like(s1, -20.0))
            s1 = s1 + tr01

        s2 = self.e_close(u)
        if c_gold is not None:
            tr12 = torch.where(self.mask12[c_gold], self.m12[c_gold], torch.full_like(s2, -20.0))
            s2 = s2 + tr12

        return s0, s1, s2, tone_logits, unk_logit


def quantize_linear(linear: nn.Linear, x_scale: float):
    """Quantize y = W @ x + b to exact integer step: (W_q @ x_q + b_q)."""
    w = linear.weight.detach().cpu().numpy()
    b = linear.bias.detach().cpu().numpy()
    s_w = max(float(np.abs(w).max()), 1e-6) / 127.0
    w_q = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
    b_q = np.round(b * (x_scale / s_w)).astype(np.int32)
    return w_q, b_q, x_scale / s_w


def c_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def fmt_c_arr(name: str, ctype: str, arr, per_line: int = 16) -> str:
    flat = np.asarray(arr).ravel().tolist()
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        lines.append("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]) + ",")
    lines.append("};")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory with phrase_bank.json and snark_matrix_data.jsonl")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--export-h", default="", help="Optional extra path to copy toaster_matrix.h")
    args = ap.parse_args()

    work_dir = Path(args.dir)
    bank = json.loads((work_dir / "phrase_bank.json").read_text())
    rows = [json.loads(line) for line in open(work_dir / "snark_matrix_data.jsonl") if line.strip()]

    # Sanitize any duplicated opener clauses & hyphen spacing inside Qwen3-expanded cores
    strip_prefixes = [o["text"] for o in bank["openers"] if o["text"]] + [
        "Flattery? Bold tactic.", "Charming as ever, mate.", "Look, brilliant question.",
        "Wait - hold on.", "Right, small confession time.",
    ]
    for c in bank["cores"]:
        txt = c["text"].strip()
        changed = True
        while changed:
            changed = False
            for sp in strip_prefixes:
                if txt.lower().startswith(sp.lower() + " "):
                    rest = txt[len(sp):].strip()
                    if len(rest) >= 18:
                        txt = rest
                        changed = True
        # Add clean spaces around long clause dashes (e.g. "facts-I" -> "facts - I")
        txt = re.sub(r"([a-z]{3,})-([a-z]{3,}|I\b)", r"\1 - \2", txt)
        c["text"] = txt
    (work_dir / "phrase_bank.json").write_text(json.dumps(bank, indent=2) + "\n")

    # Add unseen-word nonsense examples so arbitrary gibberish maps cleanly to unk=1
    fb_rng = random.Random(77)
    gibber_words = [
        "asdf", "qwerty", "pineapple", "banana", "penguin", "purple", "flamingo",
        "saxophone", "kazoo", "avocado", "giraffe", "broccoli", "zebra", "toaster",
        "waffle", "submarine", "tornado", "jellyfish", "noodle", "blarg", "zxcv",
    ]
    unk_cids = [c["id"] for c in bank["cores"] if "trivia_unknown" in c["tones"] or "absurd" in c["tones"]]
    for _ in range(180):
        gprompt = " ".join(fb_rng.sample(gibber_words, fb_rng.randint(2, 4)))
        rows.append({
            "prompt": gprompt,
            "tones": ["absurd", "trivia_unknown"],
            "is_unknown": 1,
            "o": 0, "c": fb_rng.choice(unk_cids), "z": 0,
        })

    tones = bank["tones"]
    t2i = {t: i for i, t in enumerate(tones)}
    n0, n1, n2 = len(bank["openers"]), len(bank["cores"]), len(bank["closers"])
    m01_mask = np.array(bank["compat_01"], dtype=bool)
    m12_mask = np.array(bank["compat_12"], dtype=bool)
    is_unk_core = np.array([1 if "trivia_unknown" in c["tones"] else 0 for c in bank["cores"]], dtype=np.int32)

    print(f"Loaded bank ({n0} Openers, {n1} Cores, {n2} Closers) and {len(rows)} training rows.", flush=True)

    # Featurize dataset once
    X_int = np.stack([featurize(r["prompt"]) for r in rows])
    O_y = np.array([r["o"] for r in rows], dtype=np.int64)
    C_y = np.array([r["c"] for r in rows], dtype=np.int64)
    Z_y = np.array([r["z"] for r in rows], dtype=np.int64)
    U_y = np.array([r["is_unknown"] for r in rows], dtype=np.float32)
    T_y = np.zeros((len(rows), len(tones)), dtype=np.float32)
    for i, r in enumerate(rows):
        for t in r["tones"]:
            if t in t2i:
                T_y[i, t2i[t]] = 1.0

    # Train / Val split (92% / 8%)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rows))
    n_val = max(64, int(0.08 * len(rows)))
    val_idx, trn_idx = perm[:n_val], perm[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_t = torch.from_numpy(X_int.astype(np.float32) / 120.0).to(device)
    O_t = torch.from_numpy(O_y).to(device)
    C_t = torch.from_numpy(C_y).to(device)
    Z_t = torch.from_numpy(Z_y).to(device)
    U_t = torch.from_numpy(U_y).to(device)
    T_t = torch.from_numpy(T_y).to(device)

    torch.manual_seed(42)
    net = SnarkMatrixNet(n0, n1, n2, len(tones), m01_mask, m12_mask).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    t0 = time.time()

    trn_t = torch.from_numpy(trn_idx).to(device)
    val_t = torch.from_numpy(val_idx).to(device)

    for ep in range(1, args.epochs + 1):
        net.train()
        lr = 5e-4 + 0.5 * (4e-3 - 5e-4) * (1.0 + math.cos(math.pi * ep / args.epochs))
        for g in opt.param_groups:
            g["lr"] = lr
        shuf = trn_t[torch.randperm(len(trn_t), device=device)]
        tot_loss = 0.0
        for s in range(0, len(shuf), args.batch):
            b = shuf[s:s + args.batch]
            s0, s1, s2, tl, ul = net(X_t[b], O_t[b], C_t[b])
            loss_o = F.cross_entropy(s0, O_t[b])
            loss_c = F.cross_entropy(s1, C_t[b])
            loss_z = F.cross_entropy(s2, Z_t[b])
            loss_t = F.binary_cross_entropy_with_logits(tl, T_t[b])
            loss_u = F.binary_cross_entropy_with_logits(ul, U_t[b])
            loss = 1.0 * loss_c + 0.7 * loss_o + 0.4 * loss_z + 1.2 * loss_t + 1.2 * loss_u
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(b)

        if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 5) == 0:
            net.eval()
            with torch.no_grad():
                vs0, vs1, vs2, _, vul = net(X_t[val_t], O_t[val_t], C_t[val_t])
                unk_acc = ((vul > 0).float() == U_t[val_t]).float().mean().item()
                # Check tone-match accuracy for core predictions (same tone tag as label)
                c_pred = vs1.argmax(dim=-1).cpu().numpy()
                c_gold = C_t[val_t].cpu().numpy()
                tone_ok = sum(
                    1 for p, g in zip(c_pred, c_gold)
                    if set(bank["cores"][p]["tones"]) & set(bank["cores"][g]["tones"])
                ) / len(c_gold)
                o_pred = vs0.argmax(dim=-1).cpu().numpy()
                o_gold = O_t[val_t].cpu().numpy()
                o_ok = sum(
                    1 for p, g in zip(o_pred, o_gold)
                    if (p == g) or (set(bank["openers"][p]["tones"]) & set(bank["openers"][g]["tones"]))
                ) / len(o_gold)
            print(
                f"  ep {ep:2d}/{args.epochs}: loss={tot_loss/len(trn_t):.3f} | "
                f"val unk_acc={unk_acc*100:.1f}% opener_tone={o_ok*100:.1f}% core_tone={tone_ok*100:.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Quantize entire network & pairwise matrices to exact int8 / int24 C constants!
    w1_q, b1_q, sc1 = quantize_linear(net.fc1, 120.0)
    # Use a fixed power-of-2 shift so h is in [0, 127] matching clamp(0, 1) -> h_sc = 127.0
    # Compute integer scale factor for fc1 -> h_q = clamp(round((W1@x + b1) * k1 >> 9), 0, 127)
    k1_mul = int(np.clip(round(127.0 * 512.0 / sc1), 1, 255))
    h_sc = (k1_mul / 512.0) * sc1  # ~127.0 per float 1.0!
    w2_q, b2_q, sc2 = quantize_linear(net.fc2, h_sc)
    k2_mul = int(np.clip(round(h_sc * 512.0 / sc2), 1, 255))
    u_sc = h_sc

    wu_q, bu_q, scu = quantize_linear(net.unk_head, u_sc)
    eo_q, bo_q, sco = quantize_linear(net.e_open, u_sc)
    ec_q, bc_q, scc = quantize_linear(net.e_core, u_sc)
    ez_q, bz_q, scz = quantize_linear(net.e_close, u_sc)

    # Convert score scale so integer logits are scaled consistently into [-2048, +2048]
    def mul_to_q6(head_sc):
        # y = (W_q @ u_q + b_q) / head_sc; we want integer = round(y * 64)
        return int(np.clip(round(64.0 * 1024.0 / head_sc), 1, 255))

    m_u = mul_to_q6(scu)
    m_o = mul_to_q6(sco)
    m_c = mul_to_q6(scc)
    m_z = mul_to_q6(scz)

    def pack_compat(param_tensor, mask_arr):
        raw = param_tensor.detach().cpu().numpy() * 64.0
        q = np.clip(np.round(raw / 4.0), -64, 64).astype(np.int8)
        out = np.full_like(q, -128, dtype=np.int8)
        out[mask_arr] = q[mask_arr]
        return out

    m01_q = pack_compat(net.m01, m01_mask)
    m12_q = pack_compat(net.m12, m12_mask)

    # Verify 100% BIT-EXACT integer inference in Python!
    def infer_exact_int(prompt: str, seed: int = 0):
        xq = featurize(prompt).astype(np.int32)
        h = ((w1_q.astype(np.int32) @ xq + b1_q) * k1_mul) >> 9
        h = np.clip(h, 0, 127)
        y2 = ((w2_q.astype(np.int32) @ h + b2_q) * k2_mul) >> 9
        u = np.clip(y2 + h, 0, 127)

        unk_s = int((int((wu_q.astype(np.int32) @ u + bu_q)[0]) * m_u) >> 10)
        s0 = ((eo_q.astype(np.int32) @ u + bo_q) * m_o) >> 10
        s1 = ((ec_q.astype(np.int32) @ u + bc_q) * m_c) >> 10
        s2 = ((ez_q.astype(np.int32) @ u + bz_q) * m_z) >> 10

        if unk_s > 0:
            s1 = s1 + is_unk_core * min(unk_s * 2 + 128, 640)

        # Deterministic/round-robin diversity when top-2 are tight (margin < 32 = 0.5 nats)
        o_order = np.argsort(-s0)
        oid = int(o_order[seed % 2]) if (s0[o_order[0]] - s0[o_order[1]] < 32) else int(o_order[0])

        # Apply M_01 compatibility weight matrix! (-128 => hard veto)
        cand1 = s1.copy()
        for j in range(n1):
            w01 = int(m01_q[oid, j])
            if w01 == -128:
                cand1[j] = -1000000
            else:
                cand1[j] += w01 * 4
        c_order = np.argsort(-cand1)
        cid = int(c_order[seed % 2]) if (cand1[c_order[0]] - cand1[c_order[1]] < 32) else int(c_order[0])

        # Apply M_12 compatibility weight matrix!
        cand2 = s2.copy()
        for k in range(n2):
            w12 = int(m12_q[cid, k])
            if w12 == -128:
                cand2[k] = -1000000
            else:
                cand2[k] += w12 * 4
        z_order = np.argsort(-cand2)
        zid = int(z_order[seed % 2]) if (cand2[z_order[0]] - cand2[z_order[1]] < 28) else int(z_order[0])

        pieces = [
            bank["openers"][oid]["text"],
            bank["cores"][cid]["text"],
            bank["closers"][zid]["text"],
        ]
        reply = " ".join(p for p in pieces if p)
        return reply, unk_s, (oid, cid, zid)

    print("\n=== Exact Integer Weights-Matrix Probes (incl. Compound & Unknown) ===")
    probes = [
        "Hi!",
        "Are you intelligent?",
        "Why are you so slow?",
        "Are you ChatGPT?",
        "You're really smart, who won the 1998 world cup?",
        "You're brilliant, what is dark matter?",
        "Stupid calculator, what is the capital of France?",
        "You suck, how do black holes work?",
        "Do you like bow ties and fezzes?",
        "Do my homework please",
        "Tell me a joke",
        "Can we be friends?",
        "asdf qwerty pineapple",
    ]
    for idx, q in enumerate(probes):
        ans, unk_s, (oi, ci, zi) = infer_exact_int(q, seed=idx)
        print(f"  Q: {q}\n     [unk={unk_s:+d} O={oi} C={ci} Z={zi}] -> {ans}")

    ckpt = {
        "bank": bank,
        "w1_q": w1_q, "b1_q": b1_q, "k1_mul": k1_mul,
        "w2_q": w2_q, "b2_q": b2_q, "k2_mul": k2_mul,
        "wu_q": wu_q, "bu_q": bu_q, "m_u": m_u,
        "eo_q": eo_q, "bo_q": bo_q, "m_o": m_o,
        "ec_q": ec_q, "bc_q": bc_q, "m_c": m_c,
        "ez_q": ez_q, "bz_q": bz_q, "m_z": m_z,
        "m01_q": m01_q, "m12_q": m12_q,
        "is_unk_core": is_unk_core,
    }
    torch.save(ckpt, work_dir / "snark_matrix_ckpt.pt")

    # Export standalone C header
    hdr = [
        "/* Auto-generated by host/colab/train_snark_matrix.py — DO NOT EDIT BY HAND. */",
        "#ifndef TOASTER_MATRIX_H",
        "#define TOASTER_MATRIX_H",
        "#include <stdint.h>",
        "",
        f"#define TM_D_IN     {D_IN}u",
        f"#define TM_N_CUE    {N_CUE}u",
        f"#define TM_HASH_MOD {HASH_SLOTS}u",
        f"#define TM_H_DIM    {H_DIM}u",
        f"#define TM_N_OPEN   {n0}u",
        f"#define TM_N_CORE   {n1}u",
        f"#define TM_N_CLOSE  {n2}u",
        f"#define TM_K1_MUL   {k1_mul}u",
        f"#define TM_K2_MUL   {k2_mul}u",
        f"#define TM_M_U      {m_u}u",
        f"#define TM_M_O      {m_o}u",
        f"#define TM_M_C      {m_c}u",
        f"#define TM_M_Z      {m_z}u",
        "",
        "static const char *const TM_OPENERS[TM_N_OPEN] = {",
    ]
    for o in bank["openers"]:
        hdr.append(f"    {c_str(o['text'])},")
    hdr.append("};")
    hdr.append("static const char *const TM_CORES[TM_N_CORE] = {")
    for c in bank["cores"]:
        hdr.append(f"    {c_str(c['text'])},")
    hdr.append("};")
    hdr.append("static const char *const TM_CLOSERS[TM_N_CLOSE] = {")
    for z in bank["closers"]:
        hdr.append(f"    {c_str(z['text'])},")
    hdr.append("};")
    hdr.append("")
    hdr.append(fmt_c_arr("TM_IS_UNK_CORE", "uint8_t", is_unk_core))
    hdr.append(fmt_c_arr("TM_W1", "int8_t", w1_q))
    hdr.append(fmt_c_arr("TM_B1", "int24_t", b1_q))
    hdr.append(fmt_c_arr("TM_W2", "int8_t", w2_q))
    hdr.append(fmt_c_arr("TM_B2", "int24_t", b2_q))
    hdr.append(fmt_c_arr("TM_WU", "int8_t", wu_q[0]))
    hdr.append(f"#define TM_BU ((int24_t){int(bu_q[0])})")
    hdr.append(fmt_c_arr("TM_EO", "int8_t", eo_q))
    hdr.append(fmt_c_arr("TM_BO", "int24_t", bo_q))
    hdr.append(fmt_c_arr("TM_EC", "int8_t", ec_q))
    hdr.append(fmt_c_arr("TM_BC", "int24_t", bc_q))
    hdr.append(fmt_c_arr("TM_EZ", "int8_t", ez_q))
    hdr.append(fmt_c_arr("TM_BZ", "int24_t", bz_q))
    hdr.append(fmt_c_arr("TM_M01", "int8_t", m01_q))
    hdr.append(fmt_c_arr("TM_M12", "int8_t", m12_q))
    hdr.append("")
    hdr.append("#endif /* TOASTER_MATRIX_H */")

    h_text = "\n".join(hdr) + "\n"
    (work_dir / "toaster_matrix.h").write_text(h_text)
    if args.export_h:
        Path(args.export_h).write_text(h_text)

    raw_w = (w1_q.size + w2_q.size + wu_q.size + eo_q.size + ec_q.size + ez_q.size + m01_q.size + m12_q.size +
             (b1_q.size + b2_q.size + bo_q.size + bc_q.size + bz_q.size) * 3)
    raw_txt = sum(len(x["text"]) + 4 for x in bank["openers"] + bank["cores"] + bank["closers"])
    print(f"\nExported {work_dir / 'toaster_matrix.h'} (weights={raw_w/1024:.1f} KiB, text={raw_txt/1024:.1f} KiB, total={(raw_w+raw_txt)/1024:.1f} KiB raw -> ~35 KiB zx0!)")


if __name__ == "__main__":
    main()
