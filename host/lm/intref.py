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
instead of the vocabulary; special and recently used tokens are skipped, and
with none left the vocabulary is sampled as usual.

Subject expert (arch 3: U = 64, arch 4: U = 192, in the subject pack): with
u = act8(XW h), U values, pre = sat16(pre + XP u) after attention. Nothing
is masked: numbers reach the model as written and every token can be
sampled. Hint-first tutoring is trained behaviour, not a rule.

The language pack also carries the SIG, TANH and EXP tables (halves, as
write_tables lays them out). The library accepts only these exact bytes.

Token ids are renumbered at export: specials first, then pieces sorted by
first character, longest first. The encoder's candidates for a character
are one contiguous id range found through a 96-entry index.
"""
import bisect
from collections import Counter
import math
from pathlib import Path
import re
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
(VOCAB, FIRST, EMBED, EMAG, IX, IXP, HH, HHP, OUT, OUTP, LBIAS, ATTN,
 EXPERT, TABLES, NGRAM, FACTS, IX2, IX2P, HH2, HH2P) = range(1, 21)
ARCH_GRU1, ARCH_ATTN, ARCH_ATTN2, ARCH_WORD2, ARCH_WORD1 = 1, 2, 5, 6, 7
ARCH_EXPERT = {64: 3, 192: 4}
UNK = NUM                # token id 4: <num> in subword archs, <unk> in ARCH_WORD2
MEM = 128                # tokens attention looks back over
ATT_Q, ATT_DMAX = 46, 360000
COPY_FLAG, TOK_MASK = 0x8000, 0x7FFF   # arch 5: bit 15 marks copyable user/fact tokens in T_MEM
MINP_GAP = 40736                       # arch 5: p >= 0.08 * p_max (-ln(0.08) * 16129)
WORD_TEMP_Q = 186                      # arch 6: temperature 0.35 (round(65536*16/(16129*0.35)))
WORD_MINP_GAP = 30599                  # arch 6: p >= 0.15 * p_max (-ln(0.15) * 16129)
WORD_PENALTY = 19355                   # arch 6: 1.2 nats repetition penalty
NGRAM_MAX_ENTRIES = 4096
NGRAM_BOOST_SHIFT = 9                  # arch 1..5: boost6 * 512 logit units (10-bit tok)
WORD_NGRAM_BOOST_SHIFT = 10            # arch 6: boost5 * 1024 logit units (11-bit tok)
FACTS_MAX_CARDS = 512
FACTS_MAX_KW = 32
FACTS_MAX_TEXT = 120
FACTS_MAX_PROMPT_WORDS = 32
FACTS_MIN_SCORE = 2
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
WORD_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!:;()\-+=*/]")


def kw_hash16(word):
    """DJB2-16 keyword hash over lowercase ASCII bytes (5 instructions on eZ80)."""
    h = 5381
    for b in word.encode("ascii"):
        h = ((h * 33) + b) & 0xFFFF
    return h


def extract_prompt_hashes(norm_text):
    """Up to 32 unique DJB2-16 hashes for [a-z0-9]{2,} words in normalized text."""
    seen, out = set(), []
    for m in _WORD_RE.finditer(norm_text):
        h = kw_hash16(m.group(0))
        if h not in seen:
            seen.add(h)
            out.append(h)
            if len(out) >= FACTS_MAX_PROMPT_WORDS:
                break
    return out


def pack_ngram(entries, word_bits=10):
    """Pack sorted [(key, [(tok, boost), ...])] into SEC_NGRAM (section 15) bytes.
    word_bits=10 for V<=1024 (20-bit key, 6-bit boost, shift 9);
    word_bits=11 for V<=2048 (22-bit key, 5-bit boost, shift 10)."""
    entries = sorted(entries, key=lambda e: e[0])
    assert len(entries) <= NGRAM_MAX_ENTRIES
    max_key = (1 << (2 * word_bits)) - 1
    max_tok = (1 << word_bits) - 1
    max_boost = (1 << (16 - word_bits)) - 1
    out = bytearray(struct.pack("<HH", len(entries), 0))
    prev_key = -1
    for key, slots in entries:
        assert 0 <= key <= max_key and key > prev_key, f"invalid/unsorted key {key}"
        prev_key = key
        out += key.to_bytes(3, "little")
        packed_slots = []
        for tok, boost in slots[:4]:
            assert 0 <= tok <= max_tok and 1 <= boost <= max_boost
            packed_slots.append((boost << word_bits) | tok)
        while len(packed_slots) < 4:
            packed_slots.append(0)
        out += struct.pack("<4HB", *packed_slots, 0)
    return bytes(out)


def unpack_ngram(blob, word_bits=10):
    """Parse SEC_NGRAM bytes -> (keys_list, slots_list) for binary search."""
    if not blob:
        return [], []
    max_key = (1 << (2 * word_bits)) - 1
    count, rsvd = struct.unpack_from("<HH", blob, 0)
    assert rsvd == 0 and count <= NGRAM_MAX_ENTRIES and len(blob) == 4 + 12 * count
    keys, slots_list = [], []
    prev_key = -1
    for i in range(count):
        off = 4 + 12 * i
        key = int.from_bytes(blob[off:off + 3], "little")
        s0, s1, s2, s3, pad = struct.unpack_from("<4HB", blob, off + 3)
        assert key <= max_key and key > prev_key and pad == 0
        prev_key = key
        keys.append(key)
        slots_list.append((s0, s1, s2, s3))
    return keys, slots_list


def build_ngram_table(token_seqs, vocab_size=1024, max_entries=2048, word_bits=10):
    """Build pruned 2/3-gram Flash logit boost table from reply token sequences.
    token_seqs: iterable of token id sequences containing <user> ... <bot> reply <end>."""
    boost_shift = WORD_NGRAM_BOOST_SHIFT if word_bits == 11 else NGRAM_BOOST_SHIFT
    max_boost = (1 << (16 - word_bits)) - 1
    tri = {}
    bi = {}
    uni = Counter()
    total_uni = 0
    for seq in token_seqs:
        seq = [int(t) for t in seq]
        in_reply = False
        prev2, prev1 = USER, BOT
        for idx, t in enumerate(seq):
            if t == PAD:
                break
            if t == USER:
                in_reply = False
                continue
            if t == BOT:
                in_reply = True
                prev2 = seq[idx - 1] if idx > 0 and seq[idx - 1] >= len(SPECIAL) else USER
                prev1 = BOT
                continue
            if in_reply:
                if t == END or t >= len(SPECIAL):
                    uni[t] += 1
                    total_uni += 1
                    if 0 <= prev2 < vocab_size and 0 <= prev1 < vocab_size:
                        k3 = (prev2 << word_bits) | prev1
                        d3 = tri.get(k3)
                        if d3 is None:
                            tri[k3] = d3 = Counter()
                        d3[t] += 1
                        k2 = prev1
                        d2 = bi.get(k2)
                        if d2 is None:
                            bi[k2] = d2 = Counter()
                        d2[t] += 1
                if t == END:
                    in_reply = False
                else:
                    prev2, prev1 = prev1, t
    if total_uni == 0:
        return pack_ngram([], word_bits=word_bits)

    def select_candidates(table, min_cnt, budget):
        scored = []
        denom_u = float(total_uni + vocab_size)
        for key, counts in table.items():
            c_ctx = sum(counts.values())
            if c_ctx < min_cnt:
                continue
            cands = []
            for tok, c_tok in counts.items():
                if c_tok < min_cnt or tok >= vocab_size:
                    continue
                p_cond = (c_tok + 0.5) / (c_ctx + 2.0)
                p_uni = (uni[tok] + 1.0) / denom_u
                lift = math.log(max(p_cond / p_uni, 1e-9))
                if lift <= 0.25:
                    continue
                conf = c_tok / (c_tok + 3.0)
                eff_lift = lift * conf
                b = min(max_boost, max(1, round(eff_lift * 16129.0 / (1 << boost_shift))))
                cands.append((c_tok * eff_lift, tok, b))
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], x[1]))
            top4 = cands[:4]
            total_gain = sum(x[0] for x in top4)
            scored.append((total_gain, key, [(tok, b) for _, tok, b in top4]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(key, slots) for _, key, slots in scored[:budget]]

    bi_budget = min(len(bi), max(1, max_entries // 4))
    bi_entries = select_candidates(bi, min_cnt=3, budget=bi_budget)
    tri_budget = max(0, max_entries - len(bi_entries))
    tri_entries = select_candidates(tri, min_cnt=2, budget=tri_budget)
    return pack_ngram(bi_entries + tri_entries, word_bits=word_bits)


def pack_facts(cards):
    """Pack cards [(keywords: [(word, weight)], text)] into SEC_FACTS (section 16) bytes."""
    from tokenizer import normalize
    assert len(cards) <= FACTS_MAX_CARDS
    norm_cards = []
    for kws, text in cards:
        ntext = normalize(text, True)
        tb = ntext.encode("ascii")
        assert 1 <= len(tb) <= FACTS_MAX_TEXT, f"card text length {len(tb)} out of 1..{FACTS_MAX_TEXT}"
        seen_h = {}
        kw_list = []
        for word, weight in kws:
            w = word.lower().strip()
            assert _WORD_RE.fullmatch(w), f"invalid keyword {word!r}"
            assert 1 <= int(weight) <= 3, f"invalid weight {weight}"
            h = kw_hash16(w)
            if h in seen_h:
                seen_h[h] = max(seen_h[h], int(weight))
            else:
                seen_h[h] = int(weight)
                kw_list.append(h)
        assert 1 <= len(kw_list) <= FACTS_MAX_KW
        norm_cards.append(([(h, seen_h[h]) for h in kw_list], tb))

    header = bytearray(struct.pack("<HH", len(norm_cards), 0))
    dir_buf = bytearray()
    rec_buf = bytearray()
    base_off = 4 + 6 * len(norm_cards)
    for kw_entries, tb in norm_cards:
        off = base_off + len(rec_buf)
        dir_buf += off.to_bytes(3, "little") + struct.pack("<BBB", len(kw_entries), len(tb), 0)
        for h, w in kw_entries:
            rec_buf += struct.pack("<HB", h, w)
        rec_buf += tb
    return bytes(header + dir_buf + rec_buf)


def unpack_facts(blob):
    """Parse SEC_FACTS bytes -> list of ([(hash16, weight)], text_str)."""
    if not blob:
        return []
    count, rsvd = struct.unpack_from("<HH", blob, 0)
    assert rsvd == 0 and count <= FACTS_MAX_CARDS
    min_off = 4 + 6 * count
    assert len(blob) >= min_off
    cards = []
    for i in range(count):
        doff = 4 + 6 * i
        off = int.from_bytes(blob[doff:doff + 3], "little")
        n_kw, text_len, flags = struct.unpack_from("<BBB", blob, doff + 3)
        assert flags == 0 and 1 <= n_kw <= FACTS_MAX_KW and 1 <= text_len <= FACTS_MAX_TEXT
        assert off >= min_off and off + 3 * n_kw + text_len <= len(blob)
        kws = []
        pos = off
        for _ in range(n_kw):
            h, w = struct.unpack_from("<HB", blob, pos)
            assert 1 <= w <= 3
            kws.append((h, w))
            pos += 3
        text = blob[pos:pos + text_len].decode("ascii")
        assert all(32 <= ord(c) < 127 for c in text)
        cards.append((kws, text))
    return cards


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
    """Ternary rounding exactly as model.ternary(): per-row absmean scale via torch float32."""
    wt = torch.as_tensor(w, dtype=torch.float32)
    scale = wt.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    tr = (wt / scale).round().clamp(-1, 1).to(torch.int8).numpy()
    return tr, scale[:, 0].double().numpy()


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
        self.bias = np.array([sat16(round(float(v) * unit)) for v in b], np.int64)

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
    """Integer model built from a training checkpoint (host/lm/model.py or WordGRU)."""

    def __init__(self, ck, ngram_blob=None, facts_blob=None):
        st = {k: v.detach().float().numpy() for k, v in ck["state"].items()}
        self.word_level = bool(ck.get("word_level"))
        if self.word_level:
            self.layers = int(ck.get("layers", 2))
            assert self.layers in (1, 2)
            self.v2 = True
            self.attend = True
            self.hidden = int(ck["H"])
            self.embed_width = int(ck["E"])
            self.max_reply = int(ck.get("max_reply", 128))
            pieces = ck["vocab"]
            lbias_key = "lbias"
        else:
            assert ck.get("layers", 1) == 1 and ck.get("weights", "ternary") == "ternary"
            self.v2 = bool(ck.get("v2"))
            self.attend = bool(ck.get("attend")) or self.v2
            self.layers = 1
            self.hidden = ck["hidden"]
            self.embed_width = 64
            self.max_reply = 60
            pieces = ck["pieces"]
            lbias_key = "logit_bias"
        self.state_len = self.hidden * self.layers
        n_special = len(SPECIAL)
        order = list(range(n_special)) + sorted(
            range(n_special, len(pieces)), key=lambda i: (pieces[i][0], -len(pieces[i]), pieces[i]))
        self.pieces = [pieces[i] for i in order]
        t = torch.tanh(ck["state"]["embed"].detach().float())[order].numpy()
        self.etrits, escale = trits_of(t)
        self.emag = np.clip(np.round(escale * 127), 1, 127).astype(np.int64)
        if self.word_level:
            if self.layers == 2:
                self.ix = Layer(st["ix1.weight"], st["ix1.bias"])
                self.hh = Layer(st["hh1.weight"], st["hh1.bias"])
                self.ix2 = Layer(st["ix2.weight"], st["ix2.bias"])
                self.hh2 = Layer(st["hh2.weight"], st["hh2.bias"])
            else:
                self.ix = Layer(st["ix1.weight"], st["ix1.bias"])
                self.hh = Layer(st["hh1.weight"], st["hh1.bias"])
                self.ix2 = self.hh2 = None
        else:
            self.ix = Layer(st["ix.weight"], st["ix.bias"])
            self.hh = Layer(st["hh.weight"], st["hh.bias"])
            self.ix2 = self.hh2 = None
        self.out = Layer(st["out.weight"], st["out.bias"])
        self.expert = ck.get("expert", 0)
        if self.expert:
            self.xw = Layer(st["xw.weight"], st["xw.bias"], unit=127)
            self.xp = Layer(st["xp.weight"], st["xp.bias"])
        if self.attend:
            self.key = Layer(st["key.weight"], unit=127)
            self.query = Layer(st["query.weight"], unit=127)
            self.ctx = Layer(st["ctx.weight"])
            self.copy = None if self.word_level else Layer(st["copy_gate.weight"], st["copy_gate.bias"])
        # +-8000 (127 nats) keeps every logit and logit difference inside signed 24 bits.
        self.lbias = np.array([max(-LBIAS_MAX, min(LBIAS_MAX, round(v * 16129 / LOGIT_BIAS_UNIT))) for v in st[lbias_key][order]], np.int64)
        self.first = {}
        for i in range(n_special, len(self.pieces)):
            self.first.setdefault(self.pieces[i][0], i)
        self.ngram_bits = 11 if self.word_level else 10
        self.ngram_blob = ck.get("ngram") if ngram_blob is None else ngram_blob
        self.ngram_keys, self.ngram_slots = unpack_ngram(self.ngram_blob, word_bits=self.ngram_bits) if self.ngram_blob else ([], [])
        self.facts_blob = ck.get("facts") if facts_blob is None else facts_blob
        self.facts = unpack_facts(self.facts_blob) if self.facts_blob else []
        self.lang_facts_blob = ck.get("lang_facts")
        self.lang_facts = unpack_facts(self.lang_facts_blob) if self.lang_facts_blob else []

    def _lookup_word(self, w):
        if not w or len(w) > 16:
            return UNK
        j = self.first.get(w[0])
        if j is not None:
            wlen = len(w)
            while j < len(self.pieces):
                p = self.pieces[j]
                if p[0] != w[0] or len(p) < wlen:
                    break
                if p == w:
                    return j
                j += 1
        return UNK

    # Tokenizer, as the calculator runs it ------------------------------------
    def encode(self, text, raw_numbers):
        from tokenizer import normalize
        if self.word_level:
            text = normalize(text, True)
            ids = []
            for m in WORD_TOK_RE.finditer(text):
                w = m.group(0)
                tid = self._lookup_word(w)
                if tid != UNK:
                    ids.append(tid)
                else:
                    parts = re.findall(r"[0-9]+|[a-z]+", w)
                    if len(parts) > 1:
                        for part in parts:
                            ids.append(self._lookup_word(part))
                    else:
                        ids.append(UNK)
            return ids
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

    @staticmethod
    def _gru_step(x, h, ix, hh, H):
        gi, gh = ix(x), hh(h)
        new = []
        for j in range(H):
            r = SIG[sidx(sat16(gi[j] + gh[j]))]
            z = SIG[sidx(sat16(gi[H + j] + gh[H + j]))]
            n = TANH[tidx(sat16(gi[2 * H + j] + rshift(r * gh[2 * H + j], 8)))]
            new.append(n + rshift(z * (h[j] - n), 8))
        return new

    def step(self, token, h):
        H = self.hidden
        if self.layers == 2:
            h1 = self._gru_step(self.row(token), h[:H], self.ix, self.hh, H)
            h2 = self._gru_step(h1, h[H:], self.ix2, self.hh2, H)
            return h1 + h2
        return self._gru_step(self.row(token), h, self.ix, self.hh, H)

    def hs_of(self, h):
        if self.layers == 2:
            H = self.hidden
            return [max(-127, min(127, h[j] + h[H + j])) for j in range(H)]
        return h

    def look(self, hs, mem):
        """Attention weights over mem [(token_flags, key)] and the int8 context."""
        q = self.query.act8(hs)
        score = [sum(a * b for a, b in zip(q, k)) for _, k in mem]
        best = max(score)
        w = [EXP[min(255, (min(best - x, ATT_DMAX) * ATT_Q) >> 16)] >> 4 for x in score]
        total = sum(w)
        ctx = []
        for i in range(len(self.etrits[0])):
            n = sum(wi * int(self.etrits[tf & TOK_MASK][i]) * int(self.emag[tf & TOK_MASK])
                    for wi, (tf, _) in zip(w, mem))
            c = (2 * abs(n) + total) // (2 * total)
            ctx.append(-c if n < 0 else c)
        return ctx, w

    def logits(self, h, mem=()):
        """Logits, and the attention weights (None without attention memory)."""
        hs = self.hs_of(h)
        pre, w = self.out(hs), None
        if self.v2:
            # ARCH_ATTN2 (arch 5) & ARCH_WORD2 (arch 6): post-tanh sum clamped once to [-127, 127].
            e = [TANH[tidx(p)] for p in pre]
            if self.attend and mem:
                ctx, w = self.look(hs, mem)
                ec = [TANH[tidx(p)] for p in self.ctx(ctx)]
                e = [a + b for a, b in zip(e, ec)]
            if self.expert:
                ex = [TANH[tidx(p)] for p in self.xp(self.xw.act8(hs))]
                e = [a + b for a, b in zip(e, ex)]
            e = [max(-127, min(127, v)) for v in e]
        else:
            if self.attend and mem:
                ctx, w = self.look(hs, mem)
                pre = [sat16(a + b) for a, b in zip(pre, self.ctx(ctx))]
            if self.expert:
                pre = [sat16(a + b) for a, b in zip(pre, self.xp(self.xw.act8(hs)))]
            e = [TANH[tidx(p)] for p in pre]
        T = self.etrits.astype(np.int64) @ np.array(e, np.int64)
        return (self.emag * T + self.lbias * LOGIT_BIAS_UNIT).tolist(), w

    def remember(self, mem, token, h, copyable=True):
        hs = self.hs_of(h)
        tf = (token | COPY_FLAG) if (self.v2 and not self.word_level and copyable) else token
        mem.append((tf, self.key.act8(hs)))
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

    def apply_ngram(self, L, prev2, prev1):
        """Apply SEC_NGRAM (section 15) boost in place to logit vector L."""
        if not self.ngram_keys:
            return
        bits = self.ngram_bits
        mask = (1 << bits) - 1
        shift = WORD_NGRAM_BOOST_SHIFT if bits == 11 else NGRAM_BOOST_SHIFT
        key = ((prev2 & mask) << bits) | (prev1 & mask)
        idx = bisect.bisect_left(self.ngram_keys, key)
        if idx >= len(self.ngram_keys) or self.ngram_keys[idx] != key:
            if prev2 == 0:
                return
            key2 = prev1 & mask
            idx = bisect.bisect_left(self.ngram_keys, key2)
            if idx >= len(self.ngram_keys) or self.ngram_keys[idx] != key2:
                return
        for slot in self.ngram_slots[idx]:
            if slot:
                tok = slot & mask
                boost = (slot >> bits) << shift
                if tok < len(L):
                    L[tok] += boost

    def match_fact(self, prompt_text):
        """Match best SEC_FACTS (section 16) card: active pack first, then AILANG fallback."""
        if not self.facts and not self.lang_facts:
            return None
        from tokenizer import normalize
        norm = normalize(prompt_text, True)
        p_hashes = set(extract_prompt_hashes(norm))
        if not p_hashes:
            return None
        for bank in (self.facts, self.lang_facts):
            if not bank:
                continue
            best_score, best_text = 0, None
            for kws, text in bank:
                score = sum(w for h, w in kws if h in p_hashes)
                if score > best_score:
                    best_score = score
                    best_text = text
            if best_score >= FACTS_MIN_SCORE:
                return best_text
        return None

    def _ng_ban(self, out, banned):
        """Arch 5 & 6: tokens that would repeat a 3-gram in `out` (excluding already-banned specials)."""
        if not self.v2 or len(out) < 3:
            return set()
        p0, p1 = out[-2], out[-1]
        return {out[j + 2] for j in range(len(out) - 2)
                if out[j] == p0 and out[j + 1] == p1 and out[j + 2] not in banned}

    def pick(self, h, mem, out, banned, state, temp_q, prev2=None, prev1=None):
        L, w = self.logits(h, mem)
        if self.ngram_keys and prev2 is not None and prev1 is not None:
            self.apply_ngram(L, prev2, prev1)
        ng_ban = self._ng_ban(out, banned)
        if w is not None and self.copy is not None:
            g = SIG[sidx(self.copy(h)[0])]
            if self.v2:
                total_w = sum(w)
                user_w_sum = sum(wi for wi, (tf, _) in zip(w, mem) if tf & COPY_FLAG)
                eff_g = (g * user_w_sum) // total_w if total_w else 0
                state = self.rand24(state)
                if (state & 255) < eff_g:
                    recent = set(out[-RECENT:])
                    cw = []
                    for wi, (tf, _) in zip(w, mem):
                        t = tf & TOK_MASK
                        if (tf & COPY_FLAG) and t not in banned and t not in ng_ban:
                            cw.append((wi >> 2) if t in recent else wi)
                        else:
                            cw.append(0)
                    if sum(cw):
                        i, state = self.draw(cw, state)
                        return mem[i][0] & TOK_MASK, state
            else:
                state = self.rand24(state)
                if (state & 255) < g:
                    recent = set(out[-RECENT:])
                    cw = [wi if t not in banned and t not in recent else 0 for wi, (t, _) in zip(w, mem)]
                    if sum(cw):
                        i, state = self.draw(cw, state)
                        return mem[i][0], state
        return self.sample(L, out, banned, state, temp_q, ng_ban=ng_ban)

    def sample(self, L, recent, banned, state, temp_q, ng_ban=None):
        """temp_q = round(65536 * 16 / (16129 * temperature)); 93 for 0.7, 186 for 0.35."""
        L = list(L)
        pen = WORD_PENALTY if self.word_level else PENALTY
        minp_gap = WORD_MINP_GAP if self.word_level else MINP_GAP
        for t in set(recent[-RECENT:]):
            L[t] -= pen
        if ng_ban is None:
            ng_ban = self._ng_ban(recent, banned)
        eff_banned = banned
        if ng_ban:
            trial = banned | ng_ban
            if any(i not in trial for i in range(len(L))):
                eff_banned = trial
        cand = [i for i in range(len(L)) if i not in eff_banned]
        cand.sort(key=lambda i: (-L[i], i))
        top = cand[:TOPK]
        best = L[top[0]]
        w = [EXP[min(255, (min(best - L[i], 180000) * temp_q) >> 16)] for i in top]
        if self.v2:
            for idx in range(1, len(top)):
                if best - L[top[idx]] > minp_gap:
                    w[idx] = 0
        i, state = self.draw(w, state)
        return top[i], state

    @staticmethod
    def word_piece(text, w):
        """Streaming-safe whole-word spacing for ARCH_WORD2."""
        if not text:
            return w
        prev = text[-1]
        c0 = w[0]
        if c0 in ".,?!:;)":
            return w
        if prev in "(-/":
            return w
        if c0 in "-/" and (prev.isalnum() or prev == ")"):
            return w
        return " " + w

    def directions(self, h, text, mem=None):
        """Feed a directions turn, <user> text <bot> <end>, numbers raw. As
        ai_Request does before the first request after ai_SetDirections."""
        h = self.step(USER, h)
        for t in self.encode(text, True):
            h = self.step(t, h)
            if self.attend and mem is not None:
                if not self.word_level or t >= len(SPECIAL):
                    self.remember(mem, t, h, copyable=not self.v2)
        return self.step(END, self.step(BOT, h))

    def reply(self, h, prompt, raw_numbers, state, mem=None, temp_q=None, limit=None, capacity=1024):
        """Check deterministic symbolic math router (<2 ms) and verified SEC_FACTS (<3 ms)
        first; otherwise feed <user> prompt <bot> and sample until <end>.
        Returns text, tokens, h, rng state. mem is updated in place."""
        import math_tool
        math_ans = math_tool.match_math(prompt)
        if math_ans is not None:
            return math_ans[:max(0, capacity - 1)], [], h, state
        card = self.match_fact(prompt)
        if card is not None:
            text = card[:max(0, capacity - 1)]
            return capitalize(text), [], h, state
        if temp_q is None:
            temp_q = WORD_TEMP_Q if self.word_level else 93
        if limit is None:
            limit = self.max_reply
        mem = [] if mem is None else mem
        h = self.step(USER, h)
        prompt_toks = self.encode(prompt, raw_numbers)
        for t in prompt_toks:
            h = self.step(t, h)
            if self.attend:
                if not self.word_level or t >= len(SPECIAL):
                    self.remember(mem, t, h, copyable=True)
        h = self.step(BOT, h)
        prev2 = prompt_toks[-1] if prompt_toks else USER
        prev1 = BOT
        banned = {PAD, USER, BOT, NUM}
        out, text = [], ""
        strict_causal = self.word_level and self.layers == 2
        pending = None
        for _ in range(limit):
            t, state = self.pick(h, mem, out, banned, state, temp_q, prev2=prev2, prev1=prev1)
            if strict_causal and pending is not None:
                # Commit previous reply token AFTER logits (strict causal tril(-1), arch 6).
                self.remember(mem, pending, h, copyable=False)
                pending = None
            if t == END:
                break
            if self.word_level:
                piece = self.word_piece(text, self.pieces[t])
            else:
                piece = self.pieces[t] if (text or not self.pieces[t].startswith(" ")) else self.pieces[t][1:]
            if len(text) + len(piece) > capacity - 1:
                break
            text += piece
            out.append(t)
            h = self.step(t, h)
            if strict_causal:
                pending = t if t >= len(SPECIAL) else None
            elif self.v2:
                if not self.word_level or t >= len(SPECIAL):
                    self.remember(mem, t, h, copyable=False)
            prev2, prev1 = prev1, t
        if strict_causal and pending is not None:
            self.remember(mem, pending, h, copyable=False)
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
        secs = {
            VOCAB: bytes(vocab), FIRST: bytes(first),
            EMBED: pack_codes(self.etrits).tobytes(), EMAG: self.emag.astype(np.uint8).tobytes(),
            # Gate rows interleaved (r, z, n) per unit, as the calculator reads them.
            IX: pack_codes(ix.trits).tobytes(), IXP: ix.params(),
            HH: pack_codes(hh.trits).tobytes(), HHP: hh.params(),
            OUT: pack_codes(self.out.trits).tobytes(), OUTP: self.out.params(),
            LBIAS: b"".join(struct.pack("<h", int(v)) for v in self.lbias),
            TABLES: tables(),
        }
        if self.word_level:
            if self.layers == 2:
                ix2, hh2 = self.ix2.gates(), self.hh2.gates()
                secs[IX2] = pack_codes(ix2.trits).tobytes()
                secs[IX2P] = ix2.params()
                secs[HH2] = pack_codes(hh2.trits).tobytes()
                secs[HH2P] = hh2.params()
            secs[ATTN] = b"".join(pack_codes(m.trits).tobytes() + m.params()
                                  for m in (self.key, self.query, self.ctx))
            if self.ngram_blob:
                secs[NGRAM] = self.ngram_blob
            lf = self.lang_facts_blob if self.lang_facts_blob is not None else (self.facts_blob if not self.expert else None)
            if lf:
                secs[FACTS] = lf
        elif self.attend:
            secs[ATTN] = b"".join(pack_codes(m.trits).tobytes() + m.params()
                                  for m in (self.key, self.query, self.ctx, self.copy))
        return secs

    def build_ngram(self, dialogues_iter, max_entries=2048):
        """Build SEC_NGRAM bytes in THIS model's exported token ID space from
        an iterable of dialogue turn lists [user, bot, ...]."""
        seqs = []
        for turns in dialogues_iter:
            seq = []
            for idx, text in enumerate(turns):
                if isinstance(text, tuple):
                    continue
                if idx % 2 == 0:
                    seq += [USER] + self.encode(text, True) + [BOT]
                else:
                    seq += self.encode(text, True) + [END]
            if seq:
                seqs.append(seq)
        return build_ngram_table(seqs, vocab_size=len(self.pieces),
                                 max_entries=max_entries, word_bits=self.ngram_bits)

    def expert_sections(self, ngram=None, facts=None):
        # XW codes and params (int8 units), then XP codes and params, plus optional SEC_NGRAM/SEC_FACTS
        secs = {EXPERT: b"".join(pack_codes(m.trits).tobytes() + m.params() for m in (self.xw, self.xp))}
        ng = self.ngram_blob if ngram is None else ngram
        fc = self.facts_blob if facts is None else facts
        if ng:
            secs[NGRAM] = ng
        if fc:
            secs[FACTS] = fc
        return secs

    def subject_pack(self, name, lang_crc, subjects, title, directions="", version=1,
                     ngram=None, facts=None):
        """Subject pack holding this checkpoint's expert plus optional SEC_NGRAM/SEC_FACTS."""
        return self.pack(name, title, directions, pack_type=0, version=version,
                         secs=self.expert_sections(ngram=ngram, facts=facts),
                         arch=ARCH_EXPERT[self.expert], lang_crc=lang_crc, subjects=subjects)

    def pack(self, name, title="Language", directions="", pack_type=2, version=1,
             secs=None, arch=None, lang_crc=0, subjects=(1,)):
        """Format 3 single-AppVar file bytes (PACKFORMAT.md)."""
        secs = self.sections() if secs is None else secs
        if arch is None:
            arch = (ARCH_WORD2 if self.layers == 2 else ARCH_WORD1) if self.word_level else (
                ARCH_ATTN2 if self.v2 else (ARCH_ATTN if self.attend else ARCH_GRU1))
        name_b = name.encode("ascii").ljust(8, b"\0")
        head = bytearray()
        head += struct.pack("<H", 0)                        # reserved (2)
        head += bytes([0])                                  # reserved (1)
        head += struct.pack("<H", version)
        head += name_b
        head += bytes([len(subjects), *subjects])
        head += bytes([len(title)]) + title.encode("ascii")
        head += bytes([len(directions)]) + directions.encode("ascii")
        head += bytes([arch])
        head += struct.pack("<I", lang_crc)                 # language pack CRC (0 in the language pack)
        head += struct.pack("<HBBBB", len(self.pieces), self.embed_width, self.hidden, self.layers, self.max_reply)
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

    def pack_parts(self, name="AILANG", title="Language", directions="", version=5,
                   subjects=(1,), ngram=None):
        """Format 3 multi-part language pack -> {appvar_name: bytes}.
        For 1-layer models returns {name: single_pack}.
        For ARCH_WORD2 (4-AppVar) splits across name + name1..name3 (<= 65,500 B each)."""
        if not self.word_level:
            return {name: self.pack(name, title, directions, pack_type=2, version=version, subjects=subjects)}
        secs = self.sections()
        if ngram is not None:
            if ngram:
                secs[NGRAM] = ngram
            else:
                secs.pop(NGRAM, None)
        if self.layers == 2:
            arch_id = ARCH_WORD2
            part_layout = {
                1: (EMBED, EMAG, LBIAS),
                2: (IX, IXP, HH, HHP),
                3: (IX2, IX2P, HH2, HH2P),
            }
        else:
            arch_id = ARCH_WORD1
            part_layout = {
                1: (EMBED, EMAG, LBIAS, HH, HHP),
            }
        name_b = name.encode("ascii").ljust(8, b"\0")
        part_files = {}
        part_descs = []
        sec_part_off = {}  # kind -> (part_num, offset_from_part_body)
        for pnum, kinds in part_layout.items():
            pname = f"{name}{pnum}"
            assert len(pname) <= 8
            pdata = bytearray()
            for kind in kinds:
                blob = secs[kind]
                sec_part_off[kind] = (pnum, 12 + len(pdata))
                pdata += blob
            pbody_len = 3 + 8 + 1 + len(pdata)
            pfile = b"LAIP" + bytes([3, 3]) + pbody_len.to_bytes(3, "little") + name_b + bytes([pnum]) + bytes(pdata)
            assert len(pfile) <= 65500, f"{pname} exceeds 65500 B: {len(pfile)}"
            part_files[pname] = pfile
            part_descs.append((pname.encode("ascii").ljust(8, b"\0"), zlib.crc32(pfile)))

        # Main AppVar (part 0) holds remaining sections + part directory + section table.
        main_kinds = [k for k in secs if k not in sec_part_off]
        head = bytearray()
        head += struct.pack("<H", 0)
        head += bytes([0])
        head += struct.pack("<H", version)
        head += name_b
        head += bytes([len(subjects), *subjects])
        head += bytes([len(title)]) + title.encode("ascii")
        head += bytes([len(directions)]) + directions.encode("ascii")
        head += bytes([arch_id])
        head += struct.pack("<I", 0)
        head += struct.pack("<HBBBB", len(self.pieces), self.embed_width, self.hidden, self.layers, self.max_reply)
        head += bytes([len(part_descs)])
        for pname_b, pcrc in part_descs:
            head += pname_b + struct.pack("<I", pcrc)
        head += bytes([len(secs)])
        table_at = 3 + len(head)
        data_at = table_at + 8 * len(secs)
        table, data = bytearray(), bytearray()
        for kind in main_kinds:
            blob = secs[kind]
            table += bytes([kind, 0]) + (data_at + len(data)).to_bytes(3, "little") + len(blob).to_bytes(3, "little")
            data += blob
        for pnum, kinds in part_layout.items():
            for kind in kinds:
                blob = secs[kind]
                _, poff = sec_part_off[kind]
                table += bytes([kind, pnum]) + poff.to_bytes(3, "little") + len(blob).to_bytes(3, "little")
        body_wo_len = head + table + data
        length = 3 + len(body_wo_len) + 4
        body = length.to_bytes(3, "little") + body_wo_len
        body += struct.pack("<I", zlib.crc32(body))
        main_file = b"LAIP" + bytes([3, 2]) + body
        assert len(main_file) <= 65500, f"{name} exceeds 65500 B: {len(main_file)}"
        return {name: main_file, **part_files}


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
    """Integer vs float model on a few prompts: like-for-like argmax agreement after the prompt."""
    import model as lm
    from tokenizer import Tokenizer
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    im = Model(ck)
    tok = Tokenizer(ck["pieces"])
    fm = lm.Model(len(tok.pieces), hidden=ck["hidden"], attend=bool(ck.get("attend")),
                  expert=ck.get("expert", 0), v2=bool(ck.get("v2")))
    fm.load_state_dict(ck["state"])
    fm.eval()
    remap = {p: i for i, p in enumerate(im.pieces)}
    prompts = ["hi there", "what is a sinkhole?", "i feel really stressed about school", "what does a cpu do?",
               "how do i make friends?", "can you recommend a good book?", "tell me about the moon"]
    agree_nocopy = agree_mix = total = 0
    for p in prompts[:n]:
        ids = [USER] + tok.encode(p, True) + [BOT]
        x = torch.tensor([ids])
        with torch.no_grad():
            lg_mix, _ = fm(x, fast=False)
            rows = fm.rows()
            hs, _ = fm.run(rows[x], torch.zeros(1, fm.hidden), False, 0)
            if fm.v2:
                e = torch.tanh(fm.out(hs))
                if fm.attend:
                    ctx, _ = fm.look(x, hs, rows)
                    e = e + torch.tanh(fm.ctx(ctx))
                if fm.expert:
                    e = e + torch.tanh(fm.xp(lm.int8(fm.xw(hs))))
            else:
                pre = fm.out(hs)
                if fm.expert:
                    pre = pre + fm.xp(lm.int8(fm.xw(hs)))
                if fm.attend:
                    ctx, _ = fm.look(x, hs, rows)
                    pre = pre + fm.ctx(ctx)
                e = torch.tanh(pre)
            lg_nocopy = lm.int8(e) @ rows.T * (fm.embed_width ** -0.5) * 8 + fm.logit_bias
        h, mem = [0] * im.hidden, []
        seq = [remap[tok.pieces[i]] for i in ids]
        for j, t in enumerate(seq):
            h = im.step(t, h)
            if im.attend and 0 < j < len(seq) - 1:
                im.remember(mem, t, h, copyable=True)
        L, w = im.logits(h, mem)
        f_top_nc = remap[tok.pieces[int(lg_nocopy[0, -1].argmax())]]
        i_top_nc = max(range(len(L)), key=lambda i: L[i])
        agree_nocopy += f_top_nc == i_top_nc
        if im.attend and w is not None and sum(w) > 0:
            Lf = np.array(L, dtype=np.float64) / 16129.0
            Lf -= Lf.max()
            p_v = np.exp(Lf)
            p_v /= p_v.sum()
            g_raw = SIG[sidx(im.copy(h)[0])]
            p_c = np.zeros_like(p_v)
            if im.v2:
                u_sum = sum(wi for wi, (tf, _) in zip(w, mem) if tf & COPY_FLAG)
                g = ((g_raw * u_sum) // sum(w)) / 256.0
                if u_sum > 0:
                    for wi, (tf, _) in zip(w, mem):
                        if tf & COPY_FLAG:
                            p_c[tf & TOK_MASK] += wi / float(u_sum)
            else:
                g = g_raw / 256.0
                w_tot = float(sum(w))
                for wi, (tok_id, _) in zip(w, mem):
                    p_c[tok_id] += wi / w_tot
            p_mix = (1.0 - g) * p_v + g * p_c
            i_top_mix = int(p_mix.argmax())
            f_top_mix = remap[tok.pieces[int(lg_mix[0, -1].argmax())]]
            agree_mix += f_top_mix == i_top_mix
        else:
            agree_mix += f_top_nc == i_top_nc
        total += 1
        text, _, _, _ = im.reply([0] * im.hidden, p, True, 0x5EED84)
        print(f"  {p} -> {text}")
    if im.attend:
        print(f"first-token argmax agreement: no-copy {agree_nocopy}/{total}, with-copy-mix {agree_mix}/{total}")
    else:
        print(f"first-token argmax agreement {agree_nocopy}/{total}")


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
        b = Model(torch.load(args.checkpoint, map_location="cpu", weights_only=False)).pack("AILANG")
        Path(args.pack).write_bytes(b)
        print(f"{args.pack}: {len(b)} bytes")
