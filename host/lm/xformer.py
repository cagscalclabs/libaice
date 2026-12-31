"""ARCH_XFORMER = 8: 5-layer RoPE SwiGLU MQA Transformer with 2-bit Lloyd-Max
{-3, -1, +1, +3} quantization (4 weights/byte) designed for TI-84 Plus CE
8bpp VRAM ($D52C00-$D657FF, 76,800 B SRAM) and <= 512 KB total Archive Flash.

Dimensions (1,479,680 weights -> ~428 KB total across AILANG + AILANG1..7):
  V = 2048 (ASCII BPE, zero <unk>), D = 160, L = 5, H_Q = 5, H_KV = 1,
  HEAD_DIM = 32, FFN = 352, MAX_CTX = 128.
"""
import math
import struct
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_XFORMER = 8

V_DEFAULT = 2048
D_DEFAULT = 160
L_DEFAULT = 5
HQ_DEFAULT = 5
HKV_DEFAULT = 1
HD_DEFAULT = 32
FFN_DEFAULT = 352
CTX_DEFAULT = 128

# Special tokens (matches tokenizer.py convention)
PAD, USER, BOT, END = 0, 1, 2, 3
SPECIAL_XF = ["<pad>", "<user>", "<bot>", "<end>"]

# Lloyd-Max 2-bit symmetric levels {-3, -1, +1, +3} mapped to codes {0, 1, 2, 3}.
LEVELS_INT = np.array([-3, -1, 1, 3], dtype=np.int8)


def quant2bit_ste(w, quant=True):
    """Per-row 2-bit Lloyd-Max {-3, -1, +1, +3} STE quantization (computed in FP32)."""
    if not quant:
        return w
    wf = w.float()
    a = wf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
    thr = 1.26 * a
    q = torch.where(
        wf >= thr, torch.full_like(wf, 3.0),
        torch.where(
            wf >= 0.0, torch.full_like(wf, 1.0),
            torch.where(wf >= -thr, torch.full_like(wf, -1.0), torch.full_like(wf, -3.0)),
        ),
    )
    s = (wf * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
    qs = (q * s).to(w.dtype)
    return w + (qs - w).detach()


def quant2bit_numpy(w_np):
    """Exact numpy twin of quant2bit_ste -> (codes uint8 [0..3], scale float32 per row)."""
    w = np.asarray(w_np, dtype=np.float32)
    a = np.maximum(np.mean(np.abs(w), axis=-1, keepdims=True), 1e-6)
    thr = 1.26 * a
    codes = np.zeros(w.shape, dtype=np.uint8)
    codes[(w >= -thr) & (w < 0.0)] = 1
    codes[(w >= 0.0) & (w < thr)] = 2
    codes[w >= thr] = 3
    q = LEVELS_INT[codes].astype(np.float32)
    scale = np.sum(w * q, axis=-1) / np.maximum(np.sum(q * q, axis=-1), 1.0)
    return codes, scale.astype(np.float32)


def pack_2bit(codes):
    """Pack codes [rows, cols] (cols % 4 == 0) into 4 weights per byte."""
    r, c = codes.shape
    assert c % 4 == 0
    g = codes.reshape(r, c // 4, 4)
    packed = g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)
    return packed.astype(np.uint8)


def unpack_2bit(packed):
    """Unpack [rows, cols//4] bytes -> levels int8 {-3,-1,+1,+3} of shape [rows, cols]."""
    p = np.asarray(packed, dtype=np.uint8)
    c0 = p & 3
    c1 = (p >> 2) & 3
    c2 = (p >> 4) & 3
    c3 = (p >> 6) & 3
    codes = np.stack([c0, c1, c2, c3], axis=-1).reshape(p.shape[0], -1)
    return LEVELS_INT[codes]


def i8_ste(x, quant=True, scale=1.0):
    """Clamp to [-scale, scale] (zero gradient outside bounds!) and STE-round to 127 levels."""
    xc = x.clamp(-scale, scale)
    if not quant:
        return xc
    q = (xc * (127.0 / scale)).round() * (scale / 127.0)
    return xc + (q - xc).detach()


def build_rope_tables(max_ctx=CTX_DEFAULT, head_dim=HD_DEFAULT, base=10000.0):
    pos = torch.arange(max_ctx, dtype=torch.float32)[:, None]
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = pos * inv[None, :]
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    """x: [B, H, T, HD], cos/sin: [T, HD//2]."""
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack([y0, y1], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x, quant=True):
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt().to(x.dtype)
        w = self.weight.clamp(0.0, 255.0 / 32.0)
        if quant:
            # Quantize gain to Q5 uint8 [0..255] -> [0..7.97]
            wq = (w * 32.0).round() / 32.0
            w = w + (wq - w).detach()
        # Output lives in [-4, 4] -> represented as int8 Q5 (127 = 3.97)
        y = (x / rms) * w
        return i8_ste(y, quant=quant, scale=4.0)


class Q2Linear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        assert n_in % 4 == 0
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * (n_in ** -0.5))

    def forward(self, x, quant=True):
        return F.linear(x, quant2bit_ste(self.weight, quant=quant))


class XFormerBlock(nn.Module):
    def __init__(self, d=D_DEFAULT, hq=HQ_DEFAULT, hkv=HKV_DEFAULT, ffn=FFN_DEFAULT):
        super().__init__()
        assert d % hq == 0 and hq % hkv == 0
        self.hq = hq
        self.hkv = hkv
        self.hd = d // hq
        self.n1 = RMSNorm(d)
        self.wq = Q2Linear(d, d)
        self.wk = Q2Linear(d, hkv * self.hd)
        self.wv = Q2Linear(d, hkv * self.hd)
        self.wo = Q2Linear(d, d)
        self.n2 = RMSNorm(d)
        self.wgate = Q2Linear(d, ffn)
        self.wup = Q2Linear(d, ffn)
        self.wdown = Q2Linear(ffn, d)

    def forward(self, x, cos, sin, quant=True):
        B, T, D = x.shape
        h = self.n1(x, quant=quant)
        q = self.wq(h, quant=quant).view(B, T, self.hq, self.hd).transpose(1, 2)
        k = self.wk(h, quant=quant).view(B, T, self.hkv, self.hd).transpose(1, 2)
        v = self.wv(h, quant=quant).view(B, T, self.hkv, self.hd).transpose(1, 2)
        q = i8_ste(apply_rope(q, cos, sin), quant=quant, scale=4.0)
        k = i8_ste(apply_rope(k, cos, sin), quant=quant, scale=4.0)
        v = i8_ste(v, quant=quant, scale=4.0)

        if self.hkv != self.hq:
            rep = self.hq // self.hkv
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v

        att = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        att = i8_ste(att.transpose(1, 2).contiguous().view(B, T, D), quant=quant, scale=4.0)
        x = i8_ste(x + self.wo(att, quant=quant), quant=quant, scale=8.0)

        h2 = self.n2(x, quant=quant)
        g_pre = i8_ste(self.wgate(h2, quant=quant), quant=quant, scale=4.0)
        u_pre = i8_ste(self.wup(h2, quant=quant), quant=quant, scale=4.0)
        gate = i8_ste(F.silu(g_pre), quant=quant, scale=4.0)
        ff = i8_ste(gate * u_pre, quant=quant, scale=4.0)
        x = i8_ste(x + self.wdown(ff, quant=quant), quant=quant, scale=8.0)
        return x


class XFormer8(nn.Module):
    """ARCH_XFORMER = 8: 5-layer RoPE SwiGLU MQA 2-bit Transformer (~1.48M params)."""

    def __init__(self, vocab_size=V_DEFAULT, d=D_DEFAULT, layers=L_DEFAULT,
                 hq=HQ_DEFAULT, hkv=HKV_DEFAULT, ffn=FFN_DEFAULT, max_ctx=CTX_DEFAULT):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.layers = layers
        self.hq = hq
        self.hkv = hkv
        self.hd = d // hq
        self.ffn = ffn
        self.max_ctx = max_ctx
        self.embed = nn.Parameter(torch.randn(vocab_size, d) * 0.15)
        self.lbias = nn.Parameter(torch.zeros(vocab_size))
        self.blocks = nn.ModuleList([XFormerBlock(d, hq, hkv, ffn) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        cos, sin = build_rope_tables(max_ctx, self.hd)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, tokens, quant=True):
        B, T = tokens.shape
        et = quant2bit_ste(self.embed, quant=quant)
        x = i8_ste(F.embedding(tokens, et), quant=quant, scale=8.0)
        cos = self.cos[:T]
        sin = self.sin[:T]
        for blk in self.blocks:
            x = blk(x, cos, sin, quant=quant)
        x = self.norm_f(x, quant=quant)
        # Tied output head: logits = x @ et^T + lbias
        logits = F.linear(x, et, self.lbias)
        return logits


# ---------------------------------------------------------------------------
# Exact Integer Reference (matches future eZ80 8bpp VRAM implementation)
# ---------------------------------------------------------------------------

def _sat8(v):
    return int(np.clip(v, -127, 127))


def _fixed_scale(scale_f, in_scale, out_scale):
    """Convert float row scale into (M uint8, shift uint8) such that:
    out_int = round((S * M) / 2^shift), where x_int = x_float * 127 / in_scale
    and out_int = out_float * 127 / out_scale.
    So exact multiplier on raw dot sum S = sum(w_level * x_int) is:
      real_mult = scale_f * (in_scale / out_scale)
    Choose shift k in [0..22] and M in [1..255] minimizing relative error.
    """
    real_mult = float(scale_f) * (in_scale / out_scale)
    if real_mult <= 1e-12:
        return 0, 16
    best_m, best_k, best_err = 1, 16, 1e9
    for k in range(0, 23):
        m = int(round(real_mult * (1 << k)))
        if 1 <= m <= 255:
            err = abs(m / (1 << k) - real_mult) / real_mult
            if err < best_err:
                best_m, best_k, best_err = m, k, err
    return best_m, best_k


class IntQ2Layer:
    """2-bit Lloyd-Max {-3,-1,+1,+3} matrix with fixed-point (M, k) per row."""

    def __init__(self, weight_np, in_scale, out_scale):
        codes, scales = quant2bit_numpy(weight_np)
        self.packed = pack_2bit(codes)
        self.levels = unpack_2bit(self.packed).astype(np.int32)
        self.M = np.zeros(len(scales), dtype=np.uint8)
        self.k = np.zeros(len(scales), dtype=np.uint8)
        for i, sc in enumerate(scales):
            m, k = _fixed_scale(sc, in_scale, out_scale)
            self.M[i] = m
            self.k[i] = k

    def __call__(self, x_int8):
        """Exact int32 dot product -> fixed-point shift -> int16 (unclamped) or int8."""
        S = self.levels @ np.asarray(x_int8, dtype=np.int32)
        M = self.M.astype(np.int64)
        k = self.k.astype(np.int64)
        # Round-half-away-from-zero right shift matching eZ80
        prod = S.astype(np.int64) * M
        half = np.where(k > 0, 1 << np.maximum(k - 1, 0), 0)
        res = np.where(prod >= 0, (prod + half) >> k, -((-prod + half) >> k))
        return res.astype(np.int32)

    def params_bytes(self):
        return bytes(b for m, k in zip(self.M, self.k) for b in (int(m), int(k)))

    def code_bytes(self):
        return self.packed.tobytes()


class IntXFormer8:
    """100% integer inference engine for ARCH_XFORMER = 8 (matches eZ80 bit-for-bit)."""

    def __init__(self, ck):
        self.vocab = ck["vocab"]
        self.V = int(ck["V"])
        self.D = int(ck["D"])
        self.L = int(ck["L"])
        self.HQ = int(ck["HQ"])
        self.HKV = int(ck["HKV"])
        self.HD = self.D // self.HQ
        self.FFN = int(ck["FFN"])
        self.MAX_CTX = int(ck.get("MAX_CTX", CTX_DEFAULT))
        st = {k: v.detach().float().numpy() for k, v in ck["state"].items()}

        # Tied embeddings: stored as 2-bit codes + per-row scale (float -> fixed M,k for input & logit)
        ecodes, escales = quant2bit_numpy(st["embed"])
        self.epacked = pack_2bit(ecodes)
        self.elevels = unpack_2bit(self.epacked).astype(np.int32)
        # Input embedding scale: embed * 127 / 8.0 -> int8
        self.em_in = np.zeros(self.V, dtype=np.uint8)
        self.ek_in = np.zeros(self.V, dtype=np.uint8)
        # Output logit scale: (x_norm[scale=4.0] · e_levels) * escale * (4.0/127) -> logits in Q8 (256 = 1 nat)
        self.em_out = np.zeros(self.V, dtype=np.uint8)
        self.ek_out = np.zeros(self.V, dtype=np.uint8)
        for i, sc in enumerate(escales):
            self.em_in[i], self.ek_in[i] = _fixed_scale(sc, 127.0, 8.0)
            self.em_out[i], self.ek_out[i] = _fixed_scale(sc, 4.0, 127.0 / 256.0)
        self.lbias_q8 = np.clip(np.round(st["lbias"] * 256.0), -32767, 32767).astype(np.int32)

        # RoPE Q7 int8 tables
        cos_f, sin_f = build_rope_tables(self.MAX_CTX, self.HD)
        self.cos_q7 = np.clip(np.round(cos_f.numpy() * 127.0), -127, 127).astype(np.int32)
        self.sin_q7 = np.clip(np.round(sin_f.numpy() * 127.0), -127, 127).astype(np.int32)

        # SiLU LUT: maps int8 gate (scale=4.0 -> [-4, 4]) to int8 silu(gate) (scale=4.0)
        xs = np.arange(-128, 128, dtype=np.float32) * (4.0 / 127.0)
        silu_f = xs / (1.0 + np.exp(-xs))
        self.silu_lut = np.clip(np.round(silu_f * (127.0 / 4.0)), -127, 127).astype(np.int32)

        # Exp LUT: EXP[i] = round(255 * exp(-i / 16)) for i = 0..255
        self.exp_lut = np.array([round(255.0 * math.exp(-i / 16.0)) for i in range(256)], dtype=np.int32)

        self.blocks = []
        for l in range(self.L):
            p = f"blocks.{l}."
            blk = {
                "n1": np.clip(np.round(st[p + "n1.weight"] * 32.0), 0, 255).astype(np.int32),
                "wq": IntQ2Layer(st[p + "wq.weight"], 4.0, 4.0),
                "wk": IntQ2Layer(st[p + "wk.weight"], 4.0, 4.0),
                "wv": IntQ2Layer(st[p + "wv.weight"], 4.0, 4.0),
                "wo": IntQ2Layer(st[p + "wo.weight"], 4.0, 8.0),
                "n2": np.clip(np.round(st[p + "n2.weight"] * 32.0), 0, 255).astype(np.int32),
                "wgate": IntQ2Layer(st[p + "wgate.weight"], 4.0, 4.0),
                "wup": IntQ2Layer(st[p + "wup.weight"], 4.0, 4.0),
                "wdown": IntQ2Layer(st[p + "wdown.weight"], 4.0, 8.0),
            }
            self.blocks.append(blk)
        self.norm_f = np.clip(np.round(st["norm_f.weight"] * 32.0), 0, 255).astype(np.int32)

    @staticmethod
    def _rmsnorm(x_int8, gain_q5):
        """Exact integer RMSNorm with 2 fractional bits on rms (fits 24-bit eZ80):
        sum_sq <= 160 * 127^2 = 2,580,640 -> (sum_sq // 10) = 16 * mean_sq <= 258,064.
        rms_q2 = isqrt(16 * mean_sq) = 4 * rms (4x finer resolution!).
        y = round((x * gain_q5 * 4) / rms_q2) -> int8 (scale=4.0).
        """
        x = x_int8.astype(np.int64)
        mean_sq_q4 = int(np.sum(x * x)) // (len(x) // 16)
        rms_q2 = max(1, math.isqrt(mean_sq_q4))
        num = x * gain_q5.astype(np.int64) * 4
        half = rms_q2 >> 1
        y = np.where(num >= 0, (num + half) // rms_q2, -((-num + half) // rms_q2))
        return np.clip(y, -127, 127).astype(np.int32)

    def _rope(self, vec, pos):
        c = self.cos_q7[pos]
        s = self.sin_q7[pos]
        v = vec.reshape(-1, self.HD)
        v0 = v[:, 0::2]
        v1 = v[:, 1::2]
        p0 = v0 * c[None, :] - v1 * s[None, :]
        p1 = v0 * s[None, :] + v1 * c[None, :]
        y0 = np.where(p0 >= 0, (p0 + 64) >> 7, -((-p0 + 64) >> 7))
        y1 = np.where(p1 >= 0, (p1 + 64) >> 7, -((-p1 + 64) >> 7))
        out = np.empty_like(v)
        out[:, 0::2] = np.clip(y0, -127, 127)
        out[:, 1::2] = np.clip(y1, -127, 127)
        return out.reshape(-1)

    def init_cache(self):
        return (
            np.zeros((self.L, self.MAX_CTX, self.HKV * self.HD), dtype=np.int8),
            np.zeros((self.L, self.MAX_CTX, self.HKV * self.HD), dtype=np.int8),
            0,
        )

    def step(self, token, cache):
        """Run 1 token through all L layers, update KV cache in place, return Q8 logits [V]."""
        k_cache, v_cache, pos = cache
        if pos >= self.MAX_CTX:
            # Sliding window: shift left by 1
            k_cache[:, :-1, :] = k_cache[:, 1:, :]
            v_cache[:, :-1, :] = v_cache[:, 1:, :]
            pos = self.MAX_CTX - 1

        # Input embedding (scale=8.0)
        m, k = int(self.em_in[token]), int(self.ek_in[token])
        prod = self.elevels[token].astype(np.int64) * m
        half = (1 << (k - 1)) if k > 0 else 0
        x = np.where(prod >= 0, (prod + half) >> k, -((-prod + half) >> k))
        x = np.clip(x, -127, 127).astype(np.int32)

        for l, blk in enumerate(self.blocks):
            h = self._rmsnorm(x, blk["n1"])
            q = np.clip(blk["wq"](h), -127, 127)
            kv_k = np.clip(blk["wk"](h), -127, 127)
            kv_v = np.clip(blk["wv"](h), -127, 127)
            q = self._rope(q, pos)
            kv_k = self._rope(kv_k, pos)
            k_cache[l, pos] = kv_k.astype(np.int8)
            v_cache[l, pos] = kv_v.astype(np.int8)

            # MQA attention over [0..pos]
            ks = k_cache[l, :pos + 1].astype(np.int32)  # [T, HD] (since HKV=1)
            vs = v_cache[l, :pos + 1].astype(np.int32)  # [T, HD]
            att_out = np.zeros(self.D, dtype=np.int32)
            for head in range(self.HQ):
                qh = q[head * self.HD:(head + 1) * self.HD]
                # Score in float: (q*4/127) · (k*4/127) / sqrt(32) = (q·k) * 16 / (16129 * 5.657) = (q·k) / 5703
                # EXP index = (best - score) * 16 / 5703 ~= ((best - score) * 184) >> 16
                scores = ks @ qh
                best = int(scores.max())
                diff = np.minimum(best - scores, 90000)
                idx = np.minimum((diff * 184) >> 16, 255)
                w = self.exp_lut[idx]
                wsum = max(1, int(w.sum()))
                num = (w[:, None] * vs).sum(axis=0)
                half = wsum >> 1
                ctx = np.where(num >= 0, (num + half) // wsum, -((-num + half) // wsum))
                att_out[head * self.HD:(head + 1) * self.HD] = np.clip(ctx, -127, 127)

            x = np.clip(x + blk["wo"](att_out), -127, 127)

            h2 = self._rmsnorm(x, blk["n2"])
            g = np.clip(blk["wgate"](h2), -127, 127)
            u = np.clip(blk["wup"](h2), -127, 127)
            sg = self.silu_lut[g + 128]
            # (sg * 4/127) * (u * 4/127) -> scale 4.0 -> round(sg * u / 32)
            pff = sg * u
            ff = np.clip(np.where(pff >= 0, (pff + 16) >> 5, -((-pff + 16) >> 5)), -127, 127)
            x = np.clip(x + blk["wdown"](ff), -127, 127)

        xf = self._rmsnorm(x, self.norm_f)
        S = self.elevels @ xf
        M = self.em_out.astype(np.int64)
        K_sh = self.ek_out.astype(np.int64)
        prod = S.astype(np.int64) * M
        half = np.where(K_sh > 0, 1 << np.maximum(K_sh - 1, 0), 0)
        logits = np.where(prod >= 0, (prod + half) >> K_sh, -((-prod + half) >> K_sh))
        logits = logits.astype(np.int32) + self.lbias_q8
        return logits, (k_cache, v_cache, pos + 1)

    def flash_size_report(self):
        embed_b = self.epacked.nbytes + self.V * 6
        layer_b = sum(
            blk["n1"].size + blk["n2"].size + sum(
                len(blk[m].code_bytes()) + len(blk[m].params_bytes())
                for m in ("wq", "wk", "wv", "wo", "wgate", "wup", "wdown")
            )
            for blk in self.blocks
        )
        tables_b = self.cos_q7.size + self.sin_q7.size + 512 + self.D
        return {
            "embed_B": embed_b,
            "layers_B": layer_b,
            "per_layer_B": layer_b // self.L,
            "tables_B": tables_b,
            "total_weights_B": embed_b + layer_b + tables_b,
        }


if __name__ == "__main__":
    m = XFormer8()
    n_p = sum(p.numel() for p in m.parameters())
    x = torch.randint(0, V_DEFAULT, (2, 32))
    y = m(x, quant=True)
    ck = {
        "state": m.state_dict(), "vocab": SPECIAL_XF + [f"w{i}" for i in range(V_DEFAULT - 4)],
        "V": V_DEFAULT, "D": D_DEFAULT, "L": L_DEFAULT, "HQ": HQ_DEFAULT, "HKV": HKV_DEFAULT,
        "FFN": FFN_DEFAULT, "MAX_CTX": CTX_DEFAULT,
    }
    im = IntXFormer8(ck)
    cache = im.init_cache()
    logits, cache = im.step(1, cache)
    rep = im.flash_size_report()
    print(f"XFormer8 (ARCH_XFORMER=8): {n_p:,} params | logits shape {tuple(y.shape)} | int logits range [{logits.min()}, {logits.max()}]")
    print(f"Flash breakdown: {rep} (~{rep['total_weights_B']/1024:.1f} KiB, {rep['per_layer_B']/1024:.1f} KiB/layer)")
