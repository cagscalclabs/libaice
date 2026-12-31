"""Small recurrent language model trained as the calculator will run it.

Every matrix is ternary with one scale per output row (BitNet-style absmean
rounding), and every matrix input is an int8 activation. Training uses
straight-through fake quantization so the float model learns under the same
rounding. The output layer reuses the embedding rows.
"""
import torch
from torch import nn
import torch.nn.functional as F

ACT = 127.0     # int8 activation steps per unit. Inputs to matrices live in [-1, 1].
QUANT = True    # False trains a full-precision model of the same shape, for comparison.
WEIGHTS = "ternary"   # or "vq": one byte per 5 weights indexes a learned 256-entry codebook
GROUP, CODES = 5, 256
KEY = 32


def ternary(w):
    if not QUANT:
        return w
    scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    q = (w / scale).round().clamp(-1, 1) * scale
    return w + (q - w).detach()


def int8(x):
    if not QUANT:
        return x
    q = (x.clamp(-1, 1) * ACT).round() / ACT
    return x + (q - x).detach()


def vq(w, codebook):
    """Each run of GROUP weights in a row becomes its nearest codebook entry,
    times a per-row scale. Same storage as ternary (one byte per 5 weights)
    and the same lookup-table kernel on the calculator; only the 256 table
    entries are learned instead of fixed to the 243 ternary patterns."""
    if not QUANT:
        return w
    n_out, n_in = w.shape
    pad = -n_in % GROUP
    scale = w.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-5)
    g = F.pad(w / scale, (0, pad)).reshape(n_out, -1, GROUP)
    with torch.no_grad():
        idx = torch.cdist(g.reshape(-1, GROUP), codebook).argmin(1)
    q = codebook[idx].reshape(g.shape)            # gradient reaches the codebook
    q = q + (g - g.detach())                      # straight-through to the weights
    return (q.reshape(n_out, -1)[:, :n_in]) * scale


class Ternary(nn.Module):
    def __init__(self, n_in, n_out, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * n_in ** -0.5)
        self.bias = nn.Parameter(torch.zeros(n_out)) if bias else None
        if WEIGHTS == "vq":
            self.codebook = nn.Parameter(codebook_init(self.weight))

    def quantized(self):
        return vq(self.weight, self.codebook) if WEIGHTS == "vq" else ternary(self.weight)

    def forward(self, x):
        return F.linear(int8(x), self.quantized(), self.bias)


def codebook_init(w):
    """Start from random weight groups, normalized like vq() does."""
    with torch.no_grad():
        scale = w.pow(2).mean(dim=1, keepdim=True).sqrt()
        g = F.pad(w / scale, (0, -w.shape[1] % GROUP)).reshape(-1, GROUP)
        return g[torch.randperm(len(g))[:CODES]].clone()


class Model(nn.Module):
    def __init__(self, vocab, embed=64, hidden=192, layers=1, attend=False, expert=0, v2=False):
        super().__init__()
        assert hidden <= 192 and layers in (1, 2) and expert in (0, 64, 192)
        self.v2 = bool(v2)
        self.attend = bool(attend) or self.v2
        self.expert = expert
        if expert:
            # Subject expert: a correction to the output vector read from the
            # language state, pre += XP . int8(XW . h) (or post-tanh in v2).
            # Trained on a frozen language model, shipped in the subject pack.
            self.xw = Ternary(hidden, expert)
            self.xp = Ternary(expert, embed)
            nn.init.zeros_(self.xp.bias)
        if self.attend:
            # Look back at earlier tokens while replying. Keys are 32 bytes
            # per token; values are the embedding rows already in archive.
            self.key = Ternary(hidden, KEY, bias=False)
            self.query = Ternary(hidden, KEY, bias=False)
            self.ctx = Ternary(embed, embed, bias=False)      # context into the output
            self.copy_gate = Ternary(hidden, 1)              # share of copying a user word
        self.layers = self.active = layers
        self.vocab, self.embed_width, self.hidden = vocab, embed, hidden
        self.embed = nn.Parameter(torch.randn(vocab, embed) * 0.5)
        self.ix = Ternary(embed, 3 * hidden)            # input to reset, update, candidate
        self.hh = Ternary(hidden, 3 * hidden)           # hidden to reset, update, candidate
        self.out = Ternary(hidden, embed)               # hidden to embedding space
        self.logit_bias = nn.Parameter(torch.zeros(vocab))
        with torch.no_grad():
            # Positive update-gate bias encourages longer state retention at init.
            self.ix.bias[hidden:2 * hidden].fill_(1.5)
        if layers == 2:
            self.ix2 = Ternary(hidden, 3 * hidden)
            self.hh2 = Ternary(hidden, 3 * hidden)
            self.mix = nn.Parameter(torch.zeros(1))
            with torch.no_grad():
                self.ix2.bias[hidden:2 * hidden].fill_(1.5)
        if WEIGHTS == "vq":
            self.embed_codes = nn.Parameter(codebook_init(torch.tanh(self.embed)))

    def rows(self):
        """Embedding rows as the calculator stores them, clipped to [-1, 1] by tanh.
        Quantizes per-row magnitude emag = round(scale * 127) / 127 via STE to match intref.py."""
        t = torch.tanh(self.embed)
        if not QUANT:
            return t
        if WEIGHTS == "vq":
            return vq(t, self.embed_codes).clamp(-1, 1)
        scale = t.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        emag = (scale * ACT).round().clamp(1, ACT) / ACT
        q = (t / scale).round().clamp(-1, 1) * emag
        return t + (q - t).detach()

    def layer(self, i):
        """Input and recurrent matrices of layer i (0 or 1)."""
        return (self.ix, self.hh) if i == 0 else (self.ix2, self.hh2)

    def step(self, x, h, w, i=0):
        """One token through layer i. w: that layer's quantized weights."""
        ix, hh = self.layer(i)
        wi, wh = w
        gi = F.linear(int8(x), wi, ix.bias)
        gh = F.linear(int8(h), wh, hh.bias)
        H = self.hidden
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2*H] + gh[:, H:2*H])
        n = torch.tanh(gi[:, 2*H:] + r * gh[:, 2*H:])
        return int8((1 - z) * n + z * h)

    def quantize_gru(self, i=0):
        ix, hh = self.layer(i)
        return ix.quantized(), hh.quantized()

    def fused(self, xs, h, i=0):
        """Layer i through PyTorch's fused kernel. Weights and inputs are
        quantized as on the calculator, but the hidden state is not rounded to
        int8 between steps, so training finishes on the exact path."""
        ix, hh = self.layer(i)
        params = [*self.quantize_gru(i), ix.bias, hh.bias]
        hs, h = torch._VF.gru(int8(xs), h.unsqueeze(0), params, True, 1, 0.0, self.training, False, True)
        return int8(hs), int8(h.squeeze(0))

    def run(self, xs, h, fast, i):
        if fast:
            return self.fused(xs, h, i)
        outs, w = [], self.quantize_gru(i)
        for t in range(xs.shape[1]):
            h = self.step(xs[:, t], h, w, i)
            outs.append(h)
        return torch.stack(outs, 1), h

    def forward(self, tokens, h=None, fast=False, copy_mask=None):
        """tokens: (batch, time). h: (batch, layers * hidden), layer 1 first.
        copy_mask: optional (batch, time) bool tensor marking copyable source tokens
        (user turns + retrieved fact cards, excluding directions turns).
        Returns logits (batch, time, vocab) and the last state.

        Layer 2 (reasoning HIGH) is a correction on layer 1's states:
        the output head reads int8(h1 + mix * h2). With mix at 0 it changes
        nothing, which is how it starts, and layer 1 is frozen while it
        trains, so NORMAL is identical with or without it."""
        B, T = tokens.shape
        H, L = self.hidden, self.active
        if h is None:
            h = tokens.new_zeros(B, L * H, dtype=torch.float)
        rows = self.rows()
        hs, h1 = self.run(rows[tokens], h[:, :H].contiguous(), fast, 0)
        last = [h1]
        if L == 2:
            hs2, h2 = self.run(hs, h[:, H:].contiguous(), fast, 1)
            last.append(h2)
            hs = int8(hs + self.mix * hs2)
        if self.v2:
            # ARCH_ATTN2 (arch 5): post-tanh output combination avoids tanh(pre) saturation wall.
            e = torch.tanh(self.out(hs))
            if self.attend:
                ctx, weights = self.look(tokens, hs, rows)
                e = e + torch.tanh(self.ctx(ctx))
            if self.expert:
                e = e + torch.tanh(self.xp(int8(self.xw(hs))))
        else:
            pre = self.out(hs)
            if self.expert:
                pre = pre + self.xp(int8(self.xw(hs)))
            if self.attend:
                ctx, weights = self.look(tokens, hs, rows)
                pre = pre + self.ctx(ctx)
            e = torch.tanh(pre)
        logits = int8(e) @ rows.T * (self.embed_width ** -0.5) * 8 + self.logit_bias
        if self.attend:
            # Pointer mixture: copy only from copyable content tokens (user turns +
            # retrieved fact cards, excluding directions), and only at reply positions.
            user, dirs_tok = self._attn_masks(tokens)
            from tokenizer import USER, PAD, SPECIAL
            reply_pos = (~user) & (tokens != USER) & (tokens != PAD)
            if copy_mask is not None:
                copy_src = copy_mask.bool() & (tokens >= len(SPECIAL))
            elif self.v2:
                copy_src = user & (~dirs_tok) & (tokens >= len(SPECIAL))
            else:
                copy_src = ~dirs_tok
            copy_w = weights * copy_src.unsqueeze(1).to(weights.dtype)
            copy_mass = copy_w.sum(-1, keepdim=True)
            copy_norm = copy_w / copy_mass.clamp(min=1e-9)
            g_scale = copy_mass if self.v2 else (copy_mass > 0).to(weights.dtype)
            g = torch.sigmoid(self.copy_gate(hs)) * g_scale * reply_pos.unsqueeze(-1).to(weights.dtype)
            copy = torch.zeros_like(logits).scatter_add_(2, tokens.unsqueeze(1).expand(-1, T, -1), copy_norm)
            probs = (1 - g) * torch.softmax(logits, -1) + g * copy
            logits = torch.log(probs.clamp(min=1e-9))
        return logits, torch.cat(last, 1)

    @staticmethod
    def _attn_masks(tokens):
        """Return (user_tokens, directions_tokens) boolean masks of shape (B, T).
        A leading <user> ... <bot> <end> turn (empty reply) is detected as directions."""
        from tokenizer import USER, BOT, END
        mark = (tokens == USER).long() - (tokens == BOT).long()
        user = (mark.cumsum(1) > 0) & (tokens != USER)
        bot_pos = tokens == BOT
        first_bot = bot_pos & (bot_pos.cumsum(1) == 1)
        next_is_end = F.pad(tokens[:, 1:] == END, (0, 1), value=False)
        has_dirs = (first_bot & next_is_end).any(dim=1, keepdim=True)
        dirs_tok = has_dirs & ((tokens == USER).cumsum(1) == 1) & user
        return user, dirs_tok

    def look(self, tokens, hs, rows):
        """Attention from every position to strictly earlier tokens.
        v2 (arch 5): all strictly earlier non-special content tokens (user + directions + bot).
        v1 (arch 2): strictly earlier user-turn tokens only."""
        from tokenizer import SPECIAL
        T = tokens.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril(-1)
        if self.v2:
            src = tokens >= len(SPECIAL)
        else:
            src, _ = self._attn_masks(tokens)
        allowed = causal.unsqueeze(0) & src.unsqueeze(1)
        k, q = int8(self.key(hs)), int8(self.query(hs))
        score = (q @ k.transpose(1, 2)) * (KEY ** -0.5) * 4
        score = score.masked_fill(~allowed, float("-inf"))
        w = torch.softmax(score, -1).nan_to_num(0.0) * allowed.any(-1, keepdim=True)
        return int8(w @ rows[tokens]), w

    def parameters_on_calculator(self):
        n = self.vocab * self.embed_width
        n += sum(m.weight.numel() for m in (self.ix, self.hh, self.out))
        if self.layers == 2:
            n += self.ix2.weight.numel() + self.hh2.weight.numel()
        return n


class _TransformerBlock(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.1):
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.d_head = d_model // heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        p = self.drop.p if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class FloatTeacher(nn.Module):
    """Full-precision teacher sharing the exact same vocabulary as Model,
    for same-vocab soft-logit KL knowledge distillation into the ternary student."""

    def __init__(self, vocab, kind="transformer", d_model=256, layers=4, heads=4,
                 d_ff=None, max_len=1024, dropout=0.1):
        super().__init__()
        self.vocab = vocab
        self.kind = kind
        self.d_model = d_model
        self.layers = layers
        self.heads = heads
        self.d_ff = d_ff or 4 * d_model
        self.max_len = max_len
        self.dropout = dropout
        if kind == "transformer":
            self.embed = nn.Embedding(vocab, d_model)
            self.pos = nn.Embedding(max_len, d_model)
            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([
                _TransformerBlock(d_model, heads, self.d_ff, dropout) for _ in range(layers)
            ])
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=True)
            self.head.weight = self.embed.weight
            nn.init.normal_(self.embed.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
        elif kind == "gru":
            emb = min(d_model, 256)
            self.embed = nn.Embedding(vocab, emb)
            self.drop = nn.Dropout(dropout)
            self.gru = nn.GRU(emb, d_model, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=True)
            nn.init.normal_(self.embed.weight, std=0.02)
            nn.init.normal_(self.head.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
        else:
            raise ValueError(f"unknown teacher kind: {kind}")

    def config(self):
        return dict(vocab=self.vocab, kind=self.kind, d_model=self.d_model, layers=self.layers,
                    heads=self.heads, d_ff=self.d_ff, max_len=self.max_len, dropout=self.dropout)

    def forward(self, tokens, h=None, fast=True):
        B, T = tokens.shape
        if self.kind == "transformer":
            if T > self.max_len:
                raise ValueError(f"sequence length {T} exceeds teacher max_len {self.max_len}")
            pos = torch.arange(T, device=tokens.device).unsqueeze(0)
            x = self.drop(self.embed(tokens) + self.pos(pos))
            for blk in self.blocks:
                x = blk(x)
            return self.head(self.ln_f(x)), None
        x = self.drop(self.embed(tokens))
        y, h = self.gru(x, h)
        return self.head(self.ln_f(y)), h
