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


def ternary(w):
    scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    q = (w / scale).round().clamp(-1, 1) * scale
    return w + (q - w).detach()


def int8(x):
    q = (x.clamp(-1, 1) * ACT).round() / ACT
    return x + (q - x).detach()


class Ternary(nn.Module):
    def __init__(self, n_in, n_out, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * n_in ** -0.5)
        self.bias = nn.Parameter(torch.zeros(n_out)) if bias else None

    def forward(self, x):
        return F.linear(int8(x), ternary(self.weight), self.bias)


class Model(nn.Module):
    def __init__(self, vocab, embed=64, hidden=192):
        super().__init__()
        self.vocab, self.embed_width, self.hidden = vocab, embed, hidden
        self.embed = nn.Parameter(torch.randn(vocab, embed) * 0.5)
        self.ix = Ternary(embed, 3 * hidden)            # input to reset, update, candidate
        self.hh = Ternary(hidden, 3 * hidden)           # hidden to reset, update, candidate
        self.out = Ternary(hidden, embed)               # hidden to embedding space
        self.logit_bias = nn.Parameter(torch.zeros(vocab))

    def rows(self):
        """Embedding rows as the calculator stores them, clipped to [-1, 1] by tanh."""
        return ternary(torch.tanh(self.embed))

    def step(self, x, h):
        gi = self.ix(x)
        gh = self.hh(h)
        H = self.hidden
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2*H] + gh[:, H:2*H])
        n = torch.tanh(gi[:, 2*H:] + r * gh[:, 2*H:])
        return int8((1 - z) * n + z * h)

    def forward(self, tokens, h=None):
        """tokens: (batch, time). Returns logits (batch, time, vocab) and the last state."""
        B, T = tokens.shape
        if h is None:
            h = tokens.new_zeros(B, self.hidden, dtype=torch.float)
        rows = self.rows()
        xs = rows[tokens]
        outs = []
        for t in range(T):
            h = self.step(xs[:, t], h)
            outs.append(h)
        hs = torch.stack(outs, 1)
        e = torch.tanh(self.out(hs))
        logits = int8(e) @ rows.T * (self.embed_width ** -0.5) * 8 + self.logit_bias
        return logits, h

    def parameters_on_calculator(self):
        n = self.vocab * self.embed_width
        n += sum(m.weight.numel() for m in (self.ix, self.hh, self.out))
        return n
