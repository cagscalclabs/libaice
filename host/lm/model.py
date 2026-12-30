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
    def __init__(self, vocab, embed=64, hidden=192, layers=1, attend=False, expert=0):
        super().__init__()
        assert hidden <= 192 and layers in (1, 2) and expert in (0, 64, 192)
        self.attend = attend
        self.expert = expert
        if expert:
            # Subject expert: a correction to the output vector read from the
            # language state, pre += XP . int8(XW . h). Trained on a frozen
            # language model, shipped in the subject pack.
            self.xw = Ternary(hidden, expert)
            self.xp = Ternary(expert, embed)
            nn.init.zeros_(self.xp.bias)
        if attend:
            # Look back at the user's words while replying. Keys are 32 bytes
            # per user token; values are the embedding rows already in archive.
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
        if layers == 2:
            self.ix2 = Ternary(hidden, 3 * hidden)
            self.hh2 = Ternary(hidden, 3 * hidden)
            self.mix = nn.Parameter(torch.zeros(1))
        if WEIGHTS == "vq":
            self.embed_codes = nn.Parameter(codebook_init(torch.tanh(self.embed)))

    def rows(self):
        """Embedding rows as the calculator stores them, clipped to [-1, 1] by tanh."""
        if WEIGHTS == "vq":
            return vq(torch.tanh(self.embed), self.embed_codes).clamp(-1, 1)
        return ternary(torch.tanh(self.embed))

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

    def forward(self, tokens, h=None, fast=False):
        """tokens: (batch, time). h: (batch, layers * hidden), layer 1 first.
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
        hs, h1 = self.run(rows[tokens], h[:, :H], fast, 0)
        last = [h1]
        if L == 2:
            hs2, h2 = self.run(hs, h[:, H:], fast, 1)
            last.append(h2)
            hs = int8(hs + self.mix * hs2)
        pre = self.out(hs)
        if self.expert:
            pre = pre + self.xp(int8(self.xw(hs)))
        if self.attend:
            ctx, weights = self.look(tokens, hs, rows)
            pre = pre + self.ctx(ctx)
        e = torch.tanh(pre)
        logits = int8(e) @ rows.T * (self.embed_width ** -0.5) * 8 + self.logit_bias
        if self.attend:
            # Pointer mixture: with probability g, copy a user token by attention weight.
            g = torch.sigmoid(self.copy_gate(hs)) * weights.sum(-1, keepdim=True)   # 0 with nothing to copy
            copy = torch.zeros_like(logits).scatter_add_(2, tokens.unsqueeze(1).expand(-1, tokens.shape[1], -1), weights)
            probs = (1 - g) * torch.softmax(logits, -1) + g * copy
            logits = torch.log(probs.clamp(min=1e-9))
        return logits, torch.cat(last, 1)

    def look(self, tokens, hs, rows):
        """Attention from every position to earlier tokens of user turns.
        Positions with no user token before them get a zero context."""
        from tokenizer import USER, BOT
        mark = (tokens == USER).long() - (tokens == BOT).long()
        user = (mark.cumsum(1) > 0) & (tokens != USER)
        T = tokens.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
        allowed = causal.unsqueeze(0) & user.unsqueeze(1)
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
