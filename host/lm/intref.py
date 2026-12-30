"""Bit-exact integer reference for the calculator's generative engine.

This file defines the arithmetic. src/gen.inc must produce exactly the same
tokens and hidden states for the same pack, prompt and seed. Change both or
neither.

Integer formats
  activations   int8, value v/127 (inputs to every matrix and the hidden state)
  pre-activation int16, value v/256 (Q8), saturated to +-32767
  gates r, z    uint8, value v/256 (sigmoid table)
  logits        int24, value v/16129

Matrices are ternary: one trit per weight, five trits per byte in input
order (code = sum d_j * 3**j, digit 0 = 0, 1 = +1, 2 = -1), rows padded with
zero trits to a multiple of five. Row j's float scale s_j is stored as an
8-bit multiplier M_j and shift k_j so that

    pre_j = rshift(S_j * M_j, k_j) + bias_j,   S_j = sum_i trit_ji * x_i

where rshift(a, k) = (a + 2**(k-1)) >> k (arithmetic, round half up) and
M_j ~ s_j * 256/127 * 2**k_j. S_j * M_j always fits in signed 24 bits:
|S| <= 195 * 127 and M <= 255.

Attention (arch 2): every user-turn token s keeps key k_s = act8(KEY h_s),
h_s the state after reading it, for the last 128 such tokens. At a reply
position with state h, q = act8(QUERY h), score_s = q . k_s, and

    w_s   = EXP[min(255, (min(best - score_s, 360000) * 46) >> 16)] >> 4
    ctx_i = round(sum_s w_s * row(token_s)_i / sum_s w_s), halves away from 0
    pre   = sat16(OUT h + CTX ctx)  (CTX has no bias)

act8 is a matrix whose scale targets int8 units (v/127) instead of Q8,
clamped to +-127. 46 / 65536 ~ 16 * 4 / (16129 * sqrt(32)) matches the
trained softmax temperature. The copy gate g = SIG[COPY h] picks, when the
low byte of the next RNG draw is below g, a user token by weight w_s
instead of the vocabulary; banned and recently used tokens are skipped, and
with none left the vocabulary is sampled as usual.

Subject expert (arch 3: U = 64, arch 4: U = 192, in the subject pack): with
u = act8(XW h), U values, pre = sat16(pre + XP u) after attention. Subject
packs are unsigned for now, so they open with no capability flags: input
numbers become <num> and tokens containing a digit or one of +*/=^<>% are
never sampled or copied.

The language pack also carries the SIG, TANH and EXP tables (halves, as
write_tables lays them out). The library accepts only these exact bytes.

Token ids are renumbered at export: specials first, then pieces sorted by
first character, longest first. The encoder's candidates for a character
are one contiguous id range found through a 96-entry index.
"""
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer import SPECIAL, PAD, USER, BOT, END, NUM, capitalize  # noqa: E402

GROUP = 5
SIG = [min(255, round(256 / (1 + math.exp(-(((i << 3) - 2048 + 4) / 256))))) for i in range(512)]
TANH = [round(127 * math.tanh(((i << 2) - 1024 + 2) / 256)) for i in range(512)]
EXP = [round(4095 * math.exp(-i / 16)) for i in range(256)]
TOPK = 20
PENALTY = 24194          # 1.5 nats in logit units
RECENT = 24              # tokens the penalty looks back over
LOGIT_BIAS_UNIT = 256    # logit bias stored as int16 in units of 256/16129 nats (about 1/63)
LBIAS_MAX = 8000
TAPS = 0xE10000          # 24-bit Galois LFSR, x^24 + x^23 + x^22 + x^17 + 1

# Section types in the pack body (PACKFORMAT.md).
VOCAB, FIRST, EMBED, EMAG, IX, IXP, HH, HHP, OUT, OUTP, LBIAS, ATTN, EXPERT, TABLES = range(1, 15)
ARCH_GRU1, ARCH_ATTN = 1, 2
ARCH_EXPERT = {64: 3, 192: 4}
MASKED = set("0123456789+*/=^<>%")
# With a subject pack open, an input holding one of these (after normalize)
# gets the fixed hint as its reply, fed through the model without sampling.
GUARD = ("just tell me", "the answer", "do it for me", "solve it for me", "do my homework", "just give me")
HINT = "what have you tried so far?"
MEM = 128                # user tokens attention looks back over
ATT_Q, ATT_DMAX = 46, 360000


def rshift(a, k):
    return (a + (1 << (k - 1))) >> k if k else a


def sat16(v):
    return max(-32767, min(32767, v))


def sidx(p):
    return max(0, min(511, (p + 2048) >> 3))


def tidx(p):
    return max(0, min(511, (p + 1024) >> 2))


def scale_params(s, unit=256):
    """8-bit multiplier and shift for float row scale s (value of one trit step).
    unit is the output step: 256 for Q8 pre-activations, 127 for int8."""
    f = s * unit / 127
    for k in range(15, -1, -1):
        m = round(f * (1 << k))
        if m <= 255:
            return max(1, m), k
    return 255, 0


def trits_of(w):
    """Ternary rounding exactly as model.ternary(): per-row absmean scale."""
    scale = np.abs(w).mean(axis=1, keepdims=True).clip(min=1e-5)
    return np.clip(np.round(w / scale), -1, 1).astype(np.int8), scale[:, 0]


def pack_codes(t):
    """(rows, n) trits -> (rows, groups) bytes."""
    rows, n = t.shape
    t = np.pad(t, ((0, 0), (0, -n % GROUP)))
    d = np.where(t == -1, 2, t).reshape(rows, -1, GROUP).astype(np.int32)
    return (d * (3 ** np.arange(GROUP))).sum(-1).astype(np.uint8)


class Layer:
    def __init__(self, w, b=None, unit=256):
        self.trits, scale = trits_of(w)
        if b is None:
            b = np.zeros(len(w))
        mk = [scale_params(s, unit) for s in scale]
        self.M = np.array([m for m, _ in mk], np.int64)
        self.k = np.array([k for _, k in mk], np.int64)
        self.bias = np.array([sat16(round(v * 256)) for v in b], np.int64)

    def __call__(self, x):
        S = self.trits.astype(np.int64) @ np.asarray(x, np.int64)
        out = []
        for s, m, k, b in zip(S, self.M, self.k, self.bias):
            out.append(sat16(rshift(int(s) * int(m), int(k)) + int(b)))
        return out

    def act8(self, x):
        return [max(-127, min(127, v)) for v in self(x)]

    def gates(self):
        """Copy with rows interleaved per unit: new row 3j+g = old row g*H+j."""
        H = len(self.M) // 3
        order = [g * H + j for j in range(H) for g in range(3)]
        out = object.__new__(Layer)
        out.trits, out.M, out.k, out.bias = (a[order] for a in (self.trits, self.M, self.k, self.bias))
        return out

    def params(self):
        out = bytearray()
        for m, k, b in zip(self.M, self.k, self.bias):
            out += struct.pack("<BBh", int(m), int(k), int(b))
        return bytes(out)


class Model:
    """Integer model built from a training checkpoint (host/lm/model.py)."""

    def __init__(self, ck):
        st = {k: v.detach().double().numpy() for k, v in ck["state"].items()}
        assert ck.get("layers", 1) == 1 and ck.get("weights", "ternary") == "ternary"
        self.attend = bool(ck.get("attend"))
        pieces = ck["pieces"]
        n_special = len(SPECIAL)
        order = list(range(n_special)) + sorted(
            range(n_special, len(pieces)), key=lambda i: (pieces[i][0], -len(pieces[i]), pieces[i]))
        self.pieces = [pieces[i] for i in order]
        self.hidden = ck["hidden"]
        t = np.tanh(st["embed"][order])
        self.etrits, escale = trits_of(t)
        self.emag = np.clip(np.round(escale * 127), 1, 127).astype(np.int64)
        self.ix = Layer(st["ix.weight"], st["ix.bias"])
        self.hh = Layer(st["hh.weight"], st["hh.bias"])
        self.out = Layer(st["out.weight"], st["out.bias"])
        self.expert = ck.get("expert", 0)
        if self.expert:
            self.xw = Layer(st["xw.weight"], st["xw.bias"], unit=127)
            self.xp = Layer(st["xp.weight"], st["xp.bias"])
        if self.attend:
            self.key = Layer(st["key.weight"], unit=127)
            self.query = Layer(st["query.weight"], unit=127)
            self.ctx = Layer(st["ctx.weight"])
            self.copy = Layer(st["copy_gate.weight"], st["copy_gate.bias"])
        # +-8000 (127 nats) keeps every logit and logit difference inside signed 24 bits.
        self.lbias = np.array([max(-LBIAS_MAX, min(LBIAS_MAX, round(v * 16129 / LOGIT_BIAS_UNIT))) for v in st["logit_bias"][order]], np.int64)
        self.first = {}
        for i in range(n_special, len(self.pieces)):
            self.first.setdefault(self.pieces[i][0], i)
        # With a subject pack open (unsigned, no numerals flag).
        self.masked = {i for i in range(n_special, len(self.pieces)) if MASKED & set(self.pieces[i])}

    # Tokenizer, as the calculator runs it ------------------------------------
    def encode(self, text, raw_numbers):
        from tokenizer import normalize
        text = normalize(text, raw_numbers)
        ids, i = [], 0
        while i < len(text):
            c = text[i]
            if c == "\x00":
                ids.append(NUM)
                i += 1
                continue
            j = self.first[c]
            while True:
                p = self.pieces[j]
                if text.startswith(p, i) and "\x00" not in p:
                    break
                j += 1
            ids.append(j)
            i += len(self.pieces[j])
        return ids

    # One token ---------------------------------------------------------------
    def row(self, token):
        return (self.etrits[token].astype(np.int64) * self.emag[token]).tolist()

    def step(self, token, h):
        H = self.hidden
        gi, gh = self.ix(self.row(token)), self.hh(h)
        new = []
        for j in range(H):
            r = SIG[sidx(sat16(gi[j] + gh[j]))]
            z = SIG[sidx(sat16(gi[H + j] + gh[H + j]))]
            n = TANH[tidx(sat16(gi[2 * H + j] + rshift(r * gh[2 * H + j], 8)))]
            new.append(n + rshift(z * (h[j] - n), 8))
        return new

    def look(self, h, mem):
        """Attention weights over mem [(token, key)] and the int8 context."""
        q = self.query.act8(h)
        score = [sum(a * b for a, b in zip(q, k)) for _, k in mem]
        best = max(score)
        w = [EXP[min(255, (min(best - x, ATT_DMAX) * ATT_Q) >> 16)] >> 4 for x in score]
        total = sum(w)
        ctx = []
        for i in range(len(self.etrits[0])):
            n = sum(wi * int(self.etrits[t][i]) * int(self.emag[t]) for wi, (t, _) in zip(w, mem))
            c = (2 * abs(n) + total) // (2 * total)
            ctx.append(-c if n < 0 else c)
        return ctx, w

    def logits(self, h, mem=()):
        """Logits, and the attention weights (None without attention memory)."""
        pre, w = self.out(h), None
        if self.attend and mem:
            ctx, w = self.look(h, mem)
            pre = [sat16(a + b) for a, b in zip(pre, self.ctx(ctx))]
        if self.expert:
            pre = [sat16(a + b) for a, b in zip(pre, self.xp(self.xw.act8(h)))]
        e = [TANH[tidx(p)] for p in pre]
        T = self.etrits.astype(np.int64) @ np.array(e, np.int64)
        return (self.emag * T + self.lbias * LOGIT_BIAS_UNIT).tolist(), w

    def remember(self, mem, token, h):
        mem.append((token, self.key.act8(h)))
        del mem[:-MEM]

    # Sampling ------------------------------------------------------------------
    @staticmethod
    def rand24(state):
        for _ in range(24):
            low = state & 1
            state >>= 1
            if low:
                state ^= TAPS
        return state

    @classmethod
    def draw(cls, w, state):
        """Index by weight: smallest 2^k - 1 mask >= total, redraw until below."""
        total = sum(w)
        mask = (1 << total.bit_length()) - 1
        while True:
            state = cls.rand24(state)
            r = state & mask
            if r < total:
                break
        for i, wi in enumerate(w):
            if r < wi:
                return i, state
            r -= wi

    def pick(self, h, mem, out, banned, state, temp_q):
        L, w = self.logits(h, mem)
        if w is not None:
            g = SIG[sidx(self.copy(h)[0])]
            state = self.rand24(state)
            if (state & 255) < g:
                recent = set(out[-RECENT:])
                cw = [wi if t not in banned and t not in recent else 0 for wi, (t, _) in zip(w, mem)]
                if sum(cw):
                    i, state = self.draw(cw, state)
                    return mem[i][0], state
        return self.sample(L, out, banned, state, temp_q)

    def sample(self, L, recent, banned, state, temp_q):
        """temp_q = round(65536 * 16 / (16129 * temperature)); 93 for 0.7."""
        L = list(L)
        for t in set(recent[-RECENT:]):
            L[t] -= PENALTY
        cand = [i for i in range(len(L)) if i not in banned]
        cand.sort(key=lambda i: (-L[i], i))
        top = cand[:TOPK]
        best = L[top[0]]
        w = [EXP[min(255, (min(best - L[i], 180000) * temp_q) >> 16)] for i in top]
        i, state = self.draw(w, state)
        return top[i], state

    def directions(self, h, text, mem=None):
        """Feed a directions turn, <user> text <bot> <end>, numbers raw. As
        ai_Request does before the first request after ai_SetDirections."""
        h = self.step(USER, h)
        for t in self.encode(text, True):
            h = self.step(t, h)
            if self.attend and mem is not None:
                self.remember(mem, t, h)
        return self.step(END, self.step(BOT, h))

    def reply(self, h, prompt, raw_numbers, state, mem=None, temp_q=93, limit=60, capacity=128, banned_extra=(), guard=False):
        """Feed <user> prompt <bot>, sample until <end>. Returns text, tokens, h, rng state.
        mem (attention memory, a list kept by the caller for the session) is updated in place."""
        mem = [] if mem is None else mem
        h = self.step(USER, h)
        for t in self.encode(prompt, raw_numbers):
            h = self.step(t, h)
            if self.attend:
                self.remember(mem, t, h)
        h = self.step(BOT, h)
        banned = {PAD, USER, BOT, NUM, *banned_extra}
        out, text = [], ""
        forced = None
        if guard:
            from tokenizer import normalize
            if any(g in normalize(prompt, raw_numbers) for g in GUARD):
                forced = self.encode(HINT, True)
        for _ in range(limit):
            if forced is not None:
                t = forced.pop(0) if forced else END
            else:
                t, state = self.pick(h, mem, out, banned, state, temp_q)
            if t == END:
                break
            piece = self.pieces[t] if (text or not self.pieces[t].startswith(" ")) else self.pieces[t][1:]
            if len(text) + len(piece) > capacity - 1:
                break
            text += piece
            out.append(t)
            h = self.step(t, h)
        h = self.step(END, h)
        return capitalize(text), out, h, state

    # Pack ----------------------------------------------------------------------
    def sections(self):
        ix, hh = self.ix.gates(), self.hh.gates()
        vocab = bytearray()
        for p in self.pieces[len(SPECIAL):]:
            vocab += bytes([len(p)]) + p.encode("ascii")
        offsets, at = {}, 0
        for i, p in enumerate(self.pieces[len(SPECIAL):], len(SPECIAL)):
            offsets[i] = at
            at += 1 + len(p)
        first = bytearray()
        for c in range(32, 128):
            i = self.first.get(chr(c))
            first += struct.pack("<H", i or 0) + (offsets[i] if i else 0).to_bytes(3, "little")
        return {
            VOCAB: bytes(vocab), FIRST: bytes(first),
            EMBED: pack_codes(self.etrits).tobytes(), EMAG: self.emag.astype(np.uint8).tobytes(),
            # Gate rows interleaved (r, z, n) per unit, as the calculator reads them.
            IX: pack_codes(ix.trits).tobytes(), IXP: ix.params(),
            HH: pack_codes(hh.trits).tobytes(), HHP: hh.params(),
            OUT: pack_codes(self.out.trits).tobytes(), OUTP: self.out.params(),
            LBIAS: b"".join(struct.pack("<h", int(v)) for v in self.lbias),
            TABLES: tables(),
            # KEY, QUERY (int8 units), CTX, COPY: codes then params, sizes from the dims
            **({ATTN: b"".join(pack_codes(m.trits).tobytes() + m.params()
                               for m in (self.key, self.query, self.ctx, self.copy))} if self.attend else {}),
        }

    def expert_sections(self):
        # XW codes and params (int8 units), then XP codes and params
        return {EXPERT: b"".join(pack_codes(m.trits).tobytes() + m.params() for m in (self.xw, self.xp))}

    def subject_pack(self, name, lang_crc, subjects, title, directions="", version=1):
        """Unsigned subject (educational) pack holding this checkpoint's expert."""
        return self.pack(name, title, directions, pack_type=0, version=version, secs=self.expert_sections(),
                         arch=ARCH_EXPERT[self.expert], lang_crc=lang_crc, subjects=subjects)

    def pack(self, name, title="Language", directions="", pack_type=2, version=1,
             secs=None, arch=None, lang_crc=0, subjects=(1,)):
        """Format 3 file bytes for an unsigned pack (PACKFORMAT.md)."""
        secs = self.sections() if secs is None else secs
        if arch is None:
            arch = ARCH_ATTN if self.attend else ARCH_GRU1
        name_b = name.encode("ascii").ljust(8, b"\0")
        head = bytearray()
        head += struct.pack("<H", 0)                        # capability flags
        head += bytes([0])                                  # key id
        head += struct.pack("<H", version)
        head += name_b
        head += bytes([len(subjects), *subjects])
        head += bytes([len(title)]) + title.encode("ascii")
        head += bytes([len(directions)]) + directions.encode("ascii")
        head += bytes([arch])
        head += struct.pack("<I", lang_crc)                 # language pack CRC (0 in the language pack)
        head += struct.pack("<HBBBB", len(self.pieces), 64, self.hidden, 1, 60)
        head += bytes([0])                                  # parts
        head += bytes([len(secs)])
        table_at = 3 + len(head)
        data_at = table_at + 8 * len(secs)
        table, data = bytearray(), bytearray()
        for kind, blob in secs.items():
            table += bytes([kind, 0]) + (data_at + len(data)).to_bytes(3, "little") + len(blob).to_bytes(3, "little")
            data += blob
        body_wo_len = head + table + data
        length = 3 + len(body_wo_len) + 4
        body = length.to_bytes(3, "little") + body_wo_len
        body += struct.pack("<I", zlib.crc32(body))
        return b"LAIP" + bytes([3, pack_type]) + body


def tables():
    """The TABLES section: SIG[0:256], TANH[0:256] as bytes, EXP low bytes, EXP[0:45] high bytes."""
    assert all(SIG[511 - j] == min(255, 256 - SIG[j]) for j in range(256))
    assert all(TANH[511 - j] == -TANH[j] for j in range(256))
    assert all(e < 256 for e in EXP[45:])
    return bytes(SIG[:256] + [v & 255 for v in TANH[:256]] + [e & 255 for e in EXP] + [e >> 8 for e in EXP[:45]])


def write_tables(path):
    """Constant tables for src/gen.inc."""
    def rows(name, values, kind):
        out = [f"{name}:"]
        for i in range(0, len(values), 16):
            out.append(f"    {kind} " + ",".join(str(v) for v in values[i:i+16]))
        return out
    # Halves only: SIG[511 - j] = min(255, 256 - SIG[j]) and TANH[511 - j] =
    # -TANH[j] for j < 256 (both checked here). EXP is below 256 from 45 on.
    assert all(SIG[511 - j] == min(255, 256 - SIG[j]) for j in range(256))
    assert all(TANH[511 - j] == -TANH[j] for j in range(256))
    assert all(e < 256 for e in EXP[45:])
    lines = ["; Generated by host/lm/intref.py --tables. Do not edit."]
    lines += rows("gen_sig_table", SIG[:256], "db")
    lines += rows("gen_tanh_table", [v & 255 for v in TANH[:256]], "db")
    lines += rows("gen_exp_lo", [e & 255 for e in EXP], "db")
    lines += rows("gen_exp_hi", [e >> 8 for e in EXP[:45]], "db")
    Path(path).write_text("\n".join(lines) + "\n")


def compare(ck_path, n=40):
    """Integer vs float model on a few prompts: argmax agreement after the prompt."""
    import model as lm
    from tokenizer import Tokenizer
    ck = torch.load(ck_path, weights_only=True)
    im = Model(ck)
    tok = Tokenizer(ck["pieces"])
    fm = lm.Model(len(tok.pieces), hidden=ck["hidden"], attend=bool(ck.get("attend")))
    fm.load_state_dict(ck["state"])
    fm.eval()
    remap = {p: i for i, p in enumerate(im.pieces)}
    prompts = ["hi there", "what is a sinkhole?", "i feel really stressed about school", "what does a cpu do?",
               "how do i make friends?", "can you recommend a good book?", "tell me about the moon"]
    agree = total = 0
    for p in prompts[:n]:
        ids = [USER] + tok.encode(p, True) + [BOT]
        with torch.no_grad():
            lg, _ = fm(torch.tensor([ids]))
        h, mem = [0] * im.hidden, []
        seq = [remap[tok.pieces[i]] for i in ids]
        for j, t in enumerate(seq):
            h = im.step(t, h)
            if im.attend and 0 < j < len(seq) - 1:
                im.remember(mem, t, h)
        # next-token argmax from float logits at the same position
        f_top = remap[tok.pieces[int(lg[0, -1].argmax())]]
        L, _ = im.logits(h, mem)
        i_top = max(range(len(L)), key=lambda i: L[i])
        agree += f_top == i_top
        total += 1
        text, _, _, _ = im.reply([0] * im.hidden, p, True, 0x5EED84)
        print(f"  {p} -> {text}")
    print(f"first-token argmax agreement {agree}/{total}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--pack", help="write a format 3 language pack here (raw bytes)")
    ap.add_argument("--tables", help="write the constant tables include here and stop")
    args = ap.parse_args()
    if args.tables:
        write_tables(args.tables)
        sys.exit(0)
    compare(args.checkpoint)
    if args.pack:
        b = Model(torch.load(args.checkpoint, weights_only=True)).pack("AILANG")
        Path(args.pack).write_bytes(b)
        print(f"{args.pack}: {len(b)} bytes")
