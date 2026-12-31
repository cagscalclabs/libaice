/* ARCH_XFORMER = 8 (5-layer RoPE SwiGLU MQA 2-bit Lloyd-Max Transformer)
 * + Weighted Flash Knowledge Bank + Context-Trigram/Bigram Copy Boost
 * + Symbolic Math Router (<2 ms).
 *
 * 100% integer arithmetic matching host/lm/xformer.py & export_xformer_app.py.
 * Zero Flash App .bss / .data usage when invoked via LibLoad stub! */
#include "aice_internal.h"
#include "fmt_tiny.h"
#include <string.h>

/* Cursor RAM + fast hardware-MLT kernels from app/src/hot_q2.s */
extern void q2_build_lut(uint8_t *lut, const int8_t *x, uint8_t n_groups);
extern void q2_matvec_rows20(const uint8_t *codes, uint24_t row_stride,
                             uint24_t n_rows, const uint8_t *lut,
                             int24_t *acc, uint8_t add_mode);
extern void q2_matvec_rows8(const uint8_t *codes, uint24_t row_stride,
                            uint24_t n_rows, const uint8_t *lut,
                            int24_t *acc);
extern int24_t q2_dot32_i8(const int8_t *a, const int8_t *b);
extern void q2_axpy32_u8_i8(int24_t *acc, uint8_t w, const int8_t *v);
extern void q2_rescale_arr(const int24_t *acc, const uint8_t *params,
                           uint24_t n, int8_t *out, uint8_t add_mode);
extern void q2_rescale_logits(int24_t *logits, const uint8_t *ep_out,
                              const uint8_t *lbias, uint24_t n);

static const int8_t LEVELS_Q2[4] = { -3, -1, 1, 3 };

/* Exact stopword set matching host/lm/export_xformer_app.py */
static const char STOPWORDS_PAD[] =
    " a an the is are was were be been to of in on at for with about by from as into"
    " that this it its and or but if so do does did can could would should what why"
    " how when where who which me my your you i we they he she tell explain simply"
    " please give much many very just there some any up day hey hi hello whats world"
    " won good great nice fine going doing today make makes made have has had get got"
    " work works use used using like really think know need want help more most than"
    " then also over only well back down here out now all one two new old thing things"
    " something ";

/* ------------------------------------------------------------------------- */
/* Integer helpers                                                           */
/* ------------------------------------------------------------------------- */

static inline int8_t sat8(int32_t v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return (int8_t)v;
}

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint24_t rd_u24(const uint8_t *p) {
    return (uint24_t)p[0] | ((uint24_t)p[1] << 8) | ((uint24_t)p[2] << 16);
}

static uint24_t isqrt_u32(uint32_t n) {
    uint32_t r = 0;
    uint32_t bit = 1UL << 22; /* max mean_sq_q4 <= 258,064 < 2^19 */
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return (uint24_t)r;
}

/* ------------------------------------------------------------------------- */
/* Transformer primitives (exact twin of IntXFormer8)                        */
/* ------------------------------------------------------------------------- */

static void rmsnorm_160(const int8_t *x, const uint8_t *gain_q5, int8_t *out) {
    uint24_t sum_sq = 0; /* max 160 * 127^2 = 2,580,640 < 2^24 */
    for (uint8_t i = 0; i < XF_D; ++i) {
        int24_t v = x[i];
        sum_sq += (uint24_t)(v * v);
    }
    uint24_t rms_q2 = isqrt_u32(sum_sq / 10u);
    if (rms_q2 == 0) rms_q2 = 1;
    int24_t half = (int24_t)(rms_q2 >> 1);
    int24_t denom = (int24_t)rms_q2;
    for (uint8_t i = 0; i < XF_D; ++i) {
        int24_t num = (int24_t)x[i] * (int24_t)gain_q5[i] * 4;
        int24_t y = (num >= 0) ? ((num + half) / denom) : -((-num + half) / denom);
        out[i] = sat8(y);
    }
}

static void apply_rope(int8_t *vec, uint8_t n_heads, const int8_t *cos_p, const int8_t *sin_p) {
    for (uint8_t h = 0; h < n_heads; ++h) {
        int8_t *v = vec + (uint16_t)h * XF_HD;
        for (uint8_t k = 0; k < 16; ++k) {
            int24_t v0 = v[2 * k];
            int24_t v1 = v[2 * k + 1];
            int24_t c = cos_p[k];
            int24_t s = sin_p[k];
            int24_t p0 = v0 * c - v1 * s;
            int24_t p1 = v0 * s + v1 * c;
            int24_t y0 = (p0 >= 0) ? ((p0 + 64) >> 7) : -((-p0 + 64) >> 7);
            int24_t y1 = (p1 >= 0) ? ((p1 + 64) >> 7) : -((-p1 + 64) >> 7);
            v[2 * k]     = sat8(y0);
            v[2 * k + 1] = sat8(y1);
        }
    }
}

/* Single-token forward pass through ARCH_XFORMER = 8. Updates KV cache & (if requested) ctx->logits. */
static void xf_step(aice_ctx_t *ctx, uint16_t token, bool compute_logits) {
    const aice_blob_hdr_t *hdr = (const aice_blob_hdr_t *)model_blob;
    const uint8_t *tables = model_blob + hdr->off_tables;
    const uint8_t *embed  = model_blob + hdr->off_embed;
    const uint8_t *layers = model_blob + hdr->off_layers;

    const int8_t  *cos_tbl  = (const int8_t *)(tables + 0);
    const int8_t  *sin_tbl  = (const int8_t *)(tables + 2048);
    const int8_t  *silu_lut = (const int8_t *)(tables + 4096);
    const uint8_t *exp_lut  = (const uint8_t *)(tables + 4352);
    const uint8_t *norm_f   = (const uint8_t *)(tables + 4608);

    const uint8_t *epacked  = embed;                             /* 2048 * 40 = 81920 B */
    const uint8_t *ep_in    = embed + 81920u;                    /* 2048 * 2  = 4096 B  */
    const uint8_t *ep_out   = embed + 86016u;                    /* 2048 * 2  = 4096 B  */
    const uint8_t *lbias    = embed + 90112u;                    /* 2048 * 2  = 4096 B  */

    uint8_t pos = ctx->kv_pos;
    if (pos >= XF_MAX_CTX) {
        for (uint8_t l = 0; l < XF_L; ++l) {
            memmove(ctx->k_cache[l][0], ctx->k_cache[l][1], (XF_MAX_CTX - 1) * XF_HD);
            memmove(ctx->v_cache[l][0], ctx->v_cache[l][1], (XF_MAX_CTX - 1) * XF_HD);
        }
        pos = XF_MAX_CTX - 1;
    }

    /* Input embedding: unpack 40 bytes -> 160 levels, scale by (em_in, ek_in) */
    {
        const uint8_t *erow = epacked + (uint24_t)token * 40u;
        uint8_t m = ep_in[2u * token];
        uint8_t k = ep_in[2u * token + 1u];
        int32_t half = (k > 0) ? (1L << (k - 1)) : 0L;
        for (uint8_t b = 0; b < 40; ++b) {
            uint8_t byte = erow[b];
            for (uint8_t j = 0; j < 4; ++j) {
                int32_t prod = (int32_t)LEVELS_Q2[(byte >> (2 * j)) & 3u] * (int32_t)m;
                int32_t v = (prod >= 0) ? ((prod + half) >> k) : -((-prod + half) >> k);
                ctx->x[4 * b + j] = sat8(v);
            }
        }
    }

    const int8_t *cos_p = cos_tbl + (uint16_t)pos * 16u;
    const int8_t *sin_p = sin_tbl + (uint16_t)pos * 16u;
    uint8_t *lut = ctx->q2_lut;
    int24_t *acc = ctx->logits; /* reuse logits buffer as scratch during layers */

    for (uint8_t l = 0; l < XF_L; ++l) {
        const uint8_t *lp = layers + (uint24_t)l * XF_LAYER_STRIDE;
        const uint8_t *n1      = lp;            lp += 160u;
        const uint8_t *wq_c    = lp;            lp += 6400u;
        const uint8_t *wq_p    = lp;            lp += 320u;
        const uint8_t *wk_c    = lp;            lp += 1280u;
        const uint8_t *wk_p    = lp;            lp += 64u;
        const uint8_t *wv_c    = lp;            lp += 1280u;
        const uint8_t *wv_p    = lp;            lp += 64u;
        const uint8_t *wo_c    = lp;            lp += 6400u;
        const uint8_t *wo_p    = lp;            lp += 320u;
        const uint8_t *n2      = lp;            lp += 160u;
        const uint8_t *wgate_c = lp;            lp += 14080u;
        const uint8_t *wgate_p = lp;            lp += 704u;
        const uint8_t *wup_c   = lp;            lp += 14080u;
        const uint8_t *wup_p   = lp;            lp += 704u;
        const uint8_t *wdown_c = lp;            lp += 14080u;
        const uint8_t *wdown_p = lp;

        /* 1. Pre-attention RMSNorm + shared LUT for wq(160), wk(32), wv(32) */
        rmsnorm_160(ctx->x, n1, ctx->h);

        q2_build_lut(lut, ctx->h, 20);
        q2_matvec_rows20(wq_c, 40, 160, lut, acc, 0);
        q2_matvec_rows20(wk_c, 40, 32,  lut, acc + 160, 0);
        q2_matvec_rows20(wv_c, 40, 32,  lut, acc + 192, 0);

        q2_build_lut(lut, ctx->h + 80, 20);
        q2_matvec_rows20(wq_c + 20, 40, 160, lut, acc, 1);
        q2_matvec_rows20(wk_c + 20, 40, 32,  lut, acc + 160, 1);
        q2_matvec_rows20(wv_c + 20, 40, 32,  lut, acc + 192, 1);

        q2_rescale_arr(acc,       wq_p, 160, ctx->q, 0);
        q2_rescale_arr(acc + 160, wk_p, 32,  ctx->k_cache[l][pos], 0);
        q2_rescale_arr(acc + 192, wv_p, 32,  ctx->v_cache[l][pos], 0);

        apply_rope(ctx->q, XF_HQ, cos_p, sin_p);
        apply_rope(ctx->k_cache[l][pos], 1, cos_p, sin_p);

        /* 2. MQA attention (5 query heads sharing 1 KV head, MLT dot + zero-skip AXPY) */
        uint8_t T = (uint8_t)(pos + 1);
        for (uint8_t head = 0; head < XF_HQ; ++head) {
            const int8_t *qh = ctx->q + (uint16_t)head * XF_HD;
            int24_t best = -8000000;
            for (uint8_t t = 0; t < T; ++t) {
                int24_t dot = q2_dot32_i8(ctx->k_cache[l][t], qh);
                ctx->scores[t] = dot;
                if (dot > best) best = dot;
            }

            uint24_t wsum = 0;
            for (uint8_t t = 0; t < T; ++t) {
                int24_t diff = best - ctx->scores[t];
                if (diff > 90000) diff = 90000;
                uint8_t idx = (uint8_t)(((uint24_t)diff * 184u) >> 16);
                uint8_t w = exp_lut[idx];
                ctx->att_w[t] = w;
                wsum += w;
            }
            if (wsum == 0) wsum = 1;
            int24_t v_acc[XF_HD];
            memset(v_acc, 0, sizeof(v_acc));
            for (uint8_t t = 0; t < T; ++t) {
                uint8_t w = ctx->att_w[t];
                if (w) q2_axpy32_u8_i8(v_acc, w, ctx->v_cache[l][t]);
            }
            int24_t half = (int24_t)(wsum >> 1);
            int24_t denom = (int24_t)wsum;
            int8_t *aout = ctx->att + (uint16_t)head * XF_HD;
            for (uint8_t d = 0; d < XF_HD; ++d) {
                int24_t num = v_acc[d];
                int24_t v = (num >= 0) ? ((num + half) / denom) : -((-num + half) / denom);
                aout[d] = sat8(v);
            }
        }

        /* 3. Output projection wo(att) + residual */
        q2_build_lut(lut, ctx->att, 20);
        q2_matvec_rows20(wo_c, 40, 160, lut, acc, 0);
        q2_build_lut(lut, ctx->att + 80, 20);
        q2_matvec_rows20(wo_c + 20, 40, 160, lut, acc, 1);
        q2_rescale_arr(acc, wo_p, 160, ctx->x, 1);

        /* 4. Pre-FFN RMSNorm + shared LUT for wgate(352) and wup(352) */
        rmsnorm_160(ctx->x, n2, ctx->h);

        q2_build_lut(lut, ctx->h, 20);
        q2_matvec_rows20(wgate_c, 40, XF_FFN, lut, acc, 0);
        q2_matvec_rows20(wup_c,   40, XF_FFN, lut, acc + XF_FFN, 0);

        q2_build_lut(lut, ctx->h + 80, 20);
        q2_matvec_rows20(wgate_c + 20, 40, XF_FFN, lut, acc, 1);
        q2_matvec_rows20(wup_c + 20,   40, XF_FFN, lut, acc + XF_FFN, 1);

        q2_rescale_arr(acc,          wgate_p, XF_FFN, ctx->g_buf, 0);
        q2_rescale_arr(acc + XF_FFN, wup_p,   XF_FFN, ctx->u_buf, 0);

        /* SwiGLU: ff = round(silu_lut[g + 128] * u / 32) */
        for (uint16_t i = 0; i < XF_FFN; ++i) {
            int24_t sg = silu_lut[(int16_t)ctx->g_buf[i] + 128];
            int24_t pff = sg * (int24_t)ctx->u_buf[i];
            int24_t fv = (pff >= 0) ? ((pff + 16) >> 5) : -((-pff + 16) >> 5);
            ctx->ff_buf[i] = sat8(fv);
        }

        /* 5. Down projection wdown(352 -> 160) in 5 stripes (20+20+20+20+8) + residual */
        q2_build_lut(lut, ctx->ff_buf + 0,   20);
        q2_matvec_rows20(wdown_c + 0,  88, 160, lut, acc, 0);
        q2_build_lut(lut, ctx->ff_buf + 80,  20);
        q2_matvec_rows20(wdown_c + 20, 88, 160, lut, acc, 1);
        q2_build_lut(lut, ctx->ff_buf + 160, 20);
        q2_matvec_rows20(wdown_c + 40, 88, 160, lut, acc, 1);
        q2_build_lut(lut, ctx->ff_buf + 240, 20);
        q2_matvec_rows20(wdown_c + 60, 88, 160, lut, acc, 1);
        q2_build_lut(lut, ctx->ff_buf + 320, 8);
        q2_matvec_rows8(wdown_c + 80,  88, 160, lut, acc);
        q2_rescale_arr(acc, wdown_p, 160, ctx->x, 1);
    }

    /* Final RMSNorm + tied output head (skipped on non-final prefill tokens!) */
    if (compute_logits) {
        rmsnorm_160(ctx->x, norm_f, ctx->h);
        q2_build_lut(lut, ctx->h, 20);
        q2_matvec_rows20(epacked, 40, XF_V, lut, ctx->logits, 0);
        q2_build_lut(lut, ctx->h + 80, 20);
        q2_matvec_rows20(epacked + 20, 40, XF_V, lut, ctx->logits, 1);
        q2_rescale_logits(ctx->logits, ep_out, lbias, XF_V);
    }

    ctx->kv_pos = (uint8_t)(pos + 1);
}

/* ------------------------------------------------------------------------- */
/* Exact ASCII BPE Encoder & Decoder                                         */
/* ------------------------------------------------------------------------- */

static uint16_t clean_ascii(const char *src, char *dst, uint16_t cap) {
    uint16_t j = 0;
    bool prev_sp = true;
    for (uint16_t i = 0; src[i] && j + 1 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!prev_sp) { dst[j++] = ' '; prev_sp = true; }
        } else if (c >= 32 && c < 127) {
            dst[j++] = (char)c;
            prev_sp = false;
        }
    }
    if (j > 0 && dst[j - 1] == ' ') --j;
    dst[j] = '\0';
    return j;
}

static uint16_t bpe_encode(const char *text, uint16_t *out_ids, uint16_t max_ids) {
    const aice_blob_hdr_t *hdr = (const aice_blob_hdr_t *)model_blob;
    const uint8_t *bpe = model_blob + hdr->off_bpe;
    uint16_t V = rd_u16(bpe + 0);
    uint16_t num_merges = rd_u16(bpe + 2);
    const uint8_t *c2id = bpe + 4;
    const uint8_t *pool_len_ptr = bpe + 4 + 192u + (uint24_t)V * 3u;
    uint16_t pool_len = rd_u16(pool_len_ptr);
    const uint8_t *merges = pool_len_ptr + 2u + pool_len;

    uint8_t present[XF_V / 8];
    memset(present, 0, sizeof(present));
    uint16_t n = 0;
    for (const char *p = text; *p && n < max_ids; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c >= 32 && c <= 126) {
            uint16_t cid = rd_u16(c2id + 2u * (c - 32u));
            if (cid != 0xFFFFu && cid < XF_V) {
                out_ids[n++] = cid;
                present[cid >> 3] |= (uint8_t)(1u << (cid & 7u));
            }
        }
    }
    if (n <= 1) return n;

    /* Single linear pass over BPE merge table (mathematically identical to
     * restarting at m=0 since each merge introduces a strictly new token id > m). */
    for (uint16_t m = 0; m < num_merges && n > 1; ++m) {
        const uint8_t *mp = merges + (uint24_t)m * 6u;
        uint16_t pa = rd_u16(mp);
        uint16_t pb = rd_u16(mp + 2);
        if (!(present[pa >> 3] & (1u << (pa & 7u))) ||
            !(present[pb >> 3] & (1u << (pb & 7u)))) {
            continue;
        }
        uint16_t hit = 0xFFFFu;
        for (uint16_t i = 0; i + 1 < n; ++i) {
            if (out_ids[i] == pa && out_ids[i + 1] == pb) {
                hit = i;
                break;
            }
        }
        if (hit == 0xFFFFu) continue;
        uint16_t ab = rd_u16(mp + 4);
        uint16_t w = hit;
        uint16_t i = hit;
        while (i < n) {
            if (i + 1 < n && out_ids[i] == pa && out_ids[i + 1] == pb) {
                out_ids[w++] = ab;
                i += 2;
            } else {
                out_ids[w++] = out_ids[i++];
            }
        }
        n = w;
        if (ab < XF_V) present[ab >> 3] |= (uint8_t)(1u << (ab & 7u));
    }
    return n;
}

static const uint8_t *bpe_piece(uint16_t tok, uint8_t *len_out) {
    const aice_blob_hdr_t *hdr = (const aice_blob_hdr_t *)model_blob;
    const uint8_t *bpe = model_blob + hdr->off_bpe;
    uint16_t V = rd_u16(bpe + 0);
    if (tok >= V) { *len_out = 0; return NULL; }
    const uint8_t *offs = bpe + 4u + 192u;
    const uint8_t *pool = offs + (uint24_t)V * 3u + 2u;
    uint24_t off = rd_u24(offs + (uint24_t)tok * 3u);
    *len_out = pool[off];
    return pool + off + 1u;
}

/* ------------------------------------------------------------------------- */
/* Weighted Flash Knowledge Bank Retriever + Sentence Selector               */
/* ------------------------------------------------------------------------- */

static uint16_t djb2_16(const char *w, uint8_t len) {
    uint16_t h = 5381u;
    for (uint8_t i = 0; i < len; ++i) {
        h = (uint16_t)(h * 33u + (uint8_t)w[i]);
    }
    return h;
}

static bool is_alnum_l(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

static bool is_stopword(const char *w, uint8_t len) {
    if (len == 0 || len > 16) return true;
    char needle[20];
    needle[0] = ' ';
    memcpy(needle + 1, w, len);
    needle[len + 1] = ' ';
    uint8_t nlen = (uint8_t)(len + 2u);
    for (const char *p = STOPWORDS_PAD; *p; ++p) {
        if (*p == ' ' && memcmp(p, needle, nlen) == 0) return true;
    }
    return false;
}

static uint8_t extract_qhashes(const char *text, uint16_t *hashes, uint8_t max_h) {
    uint8_t n = 0;
    const char *p = text;
    while (*p && n < max_h) {
        char w[32];
        uint8_t wl = 0;
        while (*p) {
            char c = *p;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (is_alnum_l(c)) {
                if (wl < 31) w[wl++] = c;
                ++p;
            } else {
                ++p;
                break;
            }
        }
        if (wl < 2 || is_stopword(w, wl)) continue;
        uint16_t h = djb2_16(w, wl);
        bool dup = false;
        for (uint8_t k = 0; k < n; ++k) if (hashes[k] == h) { dup = true; break; }
        if (!dup) hashes[n++] = h;
    }
    return n;
}

static bool kb_retrieve(const char *query, uint8_t active_subj, char *out_fact, size_t cap) {
    uint16_t qh[24];
    uint8_t nq = extract_qhashes(query, qh, 24);
    if (nq == 0) return false;

    const aice_blob_hdr_t *hdr = (const aice_blob_hdr_t *)model_blob;
    const uint8_t *kb = model_blob + hdr->off_kb;
    uint16_t count = rd_u16(kb);
    const uint8_t *dir = kb + 2u;

    uint24_t best_sc = 0;
    const char *best_txt = NULL;
    uint8_t best_len = 0;

    for (uint16_t i = 0; i < count; ++i) {
        const uint8_t *de = dir + (uint24_t)i * 6u;
        uint24_t off   = rd_u24(de);
        uint8_t  sid   = de[3];
        uint8_t  nt    = de[4];
        uint8_t  tlen  = de[5];
        const uint8_t *rec = kb + off;

        uint24_t sc = 0;
        uint8_t hits = 0;
        for (uint8_t t = 0; t < nt; ++t) {
            uint16_t th = rd_u16(rec + 3u * t);
            for (uint8_t j = 0; j < nq; ++j) {
                if (qh[j] == th) {
                    sc += rec[3u * t + 2u];
                    ++hits;
                    break;
                }
            }
        }
        if (hits > 0 && (uint16_t)hits * 10u >= (uint16_t)nq * 5u) {
            sc = (sc * (uint24_t)(4u * nq + 6u * hits)) / (uint24_t)(10u * nq);
            if (active_subj && sid == active_subj) {
                sc = (sc * 11u) / 10u;
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_txt = (const char *)(rec + 3u * nt);
                best_len = tlen;
            }
        }
    }

    if (!best_txt || best_sc < 88u) return false;

    /* Pick best-matching sentence if >150 chars */
    if (best_len <= 150) {
        uint8_t cpy = (best_len < cap - 1) ? best_len : (uint8_t)(cap - 1);
        memcpy(out_fact, best_txt, cpy);
        out_fact[cpy] = '\0';
        return true;
    }

    /* Split sentences on ". " / "! " / "? " and pick max keyword overlap */
    const char *s_start[6];
    uint8_t s_len[6];
    uint8_t ns = 0;
    uint8_t pos = 0;
    while (pos < best_len && ns < 6) {
        while (pos < best_len && best_txt[pos] == ' ') ++pos;
        if (pos >= best_len) break;
        uint8_t st = pos;
        while (pos < best_len) {
            char c = best_txt[pos++];
            if ((c == '.' || c == '!' || c == '?') && (pos == best_len || best_txt[pos] == ' ')) {
                break;
            }
        }
        s_start[ns] = best_txt + st;
        s_len[ns] = (uint8_t)(pos - st);
        ++ns;
    }
    if (ns == 0) return false;

    uint8_t best_i = 0;
    int best_hits = -1;
    for (uint8_t i = 0; i < ns; ++i) {
        char tmp[220];
        uint8_t cl = s_len[i] < 219 ? s_len[i] : 219;
        memcpy(tmp, s_start[i], cl);
        tmp[cl] = '\0';
        uint16_t sh[32];
        uint8_t nsh = extract_qhashes(tmp, sh, 32);
        int hcnt = 0;
        for (uint8_t a = 0; a < nq; ++a) {
            for (uint8_t b = 0; b < nsh; ++b) {
                if (qh[a] == sh[b]) { ++hcnt; break; }
            }
        }
        if (hcnt > best_hits) { best_hits = hcnt; best_i = i; }
    }
    if (best_hits <= 0) best_i = 0;
    uint8_t fl = s_len[best_i];
    if (fl >= cap) fl = (uint8_t)(cap - 1);
    memcpy(out_fact, s_start[best_i], fl);
    out_fact[fl] = '\0';
    return true;
}

/* ------------------------------------------------------------------------- */
/* Public C API Implementations                                              */
/* ------------------------------------------------------------------------- */

static uint8_t parse_subject_pack(const char *pack) {
    if (!pack || !pack[0]) return 0;
    if (strcmp(pack, "AIMATH") == 0) return 2;
    if (strcmp(pack, "AISCI")  == 0) return 3;
    if (strcmp(pack, "AIEZ80") == 0) return 4;
    if (strcmp(pack, "AIBLUE") == 0) return 5;
    if (strcmp(pack, "AIRED")  == 0) return 6;
    return 0;
}

static aice_ctx_t *get_ctx(aice_host_t *host) {
    if (!host || !host->state) return NULL;
    aice_ctx_t *ctx = (aice_ctx_t *)host->state;
    if (ctx->magic != AICE_CTX_MAGIC) return NULL;
    return ctx;
}

uint8_t c_ai_Init(aice_host_t *host, const ai_options_t *options) {
    if (!host) return AI_ERR_ARGUMENT;
    const aice_blob_hdr_t *hdr = (const aice_blob_hdr_t *)model_blob;
    if (memcmp(hdr->magic, "AICE", 4) != 0 || hdr->arch != 8) {
        return AI_ERR_MODEL;
    }

    if (!options || !options->context) {
        return AI_ERR_ARGUMENT;
    }
    if (options->size < 12) return AI_ERR_ARGUMENT;
    if (options->mode != AI_MODE_CHAT) return AI_ERR_MODE;
    if (options->reasoning > AI_REASONING_NORMAL) return AI_ERR_MODE;

    /* Need room for 10,240 B LUT (256-byte aligned, no 64K crossing) + aice_ctx_t */
    const size_t lut_sz = 20u * 512u; /* 10,240 B */
    const size_t ctx_sz = sizeof(aice_ctx_t);
    if (options->context_size < lut_sz + ctx_sz + 256u) {
        return AI_ERR_CAPACITY;
    }

    uintptr_t raw = (uintptr_t)options->context;
    uintptr_t raw_end = raw + options->context_size;
    uintptr_t lut_addr = (raw + 255u) & ~(uintptr_t)255u;
    uintptr_t ctx_addr;

    if (((lut_addr & 0xFFFFu) + lut_sz) <= 0x10000u) {
        ctx_addr = lut_addr + lut_sz;
    } else {
        /* Place ctx first, then LUT after 64 KiB boundary */
        ctx_addr = raw;
        lut_addr = (ctx_addr + ctx_sz + 255u) & ~(uintptr_t)255u;
        if (((lut_addr & 0xFFFFu) + lut_sz) > 0x10000u) {
            lut_addr = (lut_addr + 0xFFFFu) & ~(uintptr_t)0xFFFFu;
        }
    }
    if (ctx_addr + ctx_sz > raw_end || lut_addr + lut_sz > raw_end) {
        return AI_ERR_CAPACITY;
    }

    aice_ctx_t *ctx = (aice_ctx_t *)ctx_addr;
    memset(ctx, 0, sizeof(*ctx));
    ctx->q2_lut = (uint8_t *)lut_addr;
    ctx->magic = AICE_CTX_MAGIC;
    ctx->active_subj = parse_subject_pack(options->pack);
    ctx->seed = (options->size >= sizeof(ai_options_t) && options->seed) ? options->seed : 1u;
    ctx->orig_ctx_size = options->context_size;

    q2_load_cursor_ram();
    host->state = ctx;
    return AI_OK;
}

uint8_t c_ai_SetDirections(aice_host_t *host, const char *directions) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_ERR_NOT_INITIALIZED;
    if (ctx->busy) return AI_ERR_BUSY;
    if (!directions || !directions[0]) {
        ctx->dir_buf[0] = '\0';
        return AI_OK;
    }
    clean_ascii(directions, ctx->dir_buf, sizeof(ctx->dir_buf));
    return AI_OK;
}

uint8_t c_ai_Forget(aice_host_t *host) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_ERR_NOT_INITIALIZED;
    if (ctx->busy) return AI_ERR_BUSY;
    ctx->kv_pos = 0;
    ctx->turn_count = 0;
    return AI_OK;
}

uint8_t c_ai_Close(aice_host_t *host) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_OK;
    ctx->magic = 0;
    host->state = NULL;
    return AI_OK;
}

uint8_t c_ai_Request(aice_host_t *host, const char *input, char *output,
                     size_t output_size, ai_callback_t callback, void *user) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_ERR_NOT_INITIALIZED;
    if (ctx->busy) return AI_ERR_BUSY;
    if (!input || !output || output_size < 2) return AI_ERR_ARGUMENT;

    ctx->busy = 1;
    output[0] = '\0';

    /* 1. Instant <2 ms deterministic symbolic math router */
    size_t mlen = aice_match_math(input, output, output_size);
    if (mlen > 0) {
        if (callback) {
            ai_progress_t pr;
            pr.size = sizeof(pr);
            pr.status = AI_STATUS_REPLY;
            pr.tokens_in = 1;
            pr.tokens_in_total = 1;
            pr.tokens_out = 1;
            pr.bytes_out = mlen;
            pr.text = output;
            pr.text_len = (mlen <= 255) ? (uint8_t)mlen : 255u;
            callback(&pr, user);
            pr.status = AI_STATUS_DONE;
            pr.text = output + mlen;
            pr.text_len = 0;
            callback(&pr, user);
        }
        ++ctx->turn_count;
        ctx->busy = 0;
        return AI_OK;
    }

    /* Reload Cursor-RAM kernel in case caller used 0xE30800 between turns */
    q2_load_cursor_ram();

    /* 2. Weighted Knowledge Bank retrieval */
    bool has_fact = kb_retrieve(input, ctx->active_subj, ctx->fact_buf, sizeof(ctx->fact_buf));
    uint16_t n_fact_toks = 0;
    memset(ctx->fact_seen, 0, sizeof(ctx->fact_seen));
    if (has_fact) {
        n_fact_toks = bpe_encode(ctx->fact_buf, ctx->fact_toks, 128);
        for (uint16_t i = 0; i < n_fact_toks; ++i) {
            uint16_t tid = ctx->fact_toks[i];
            if (tid < XF_V) ctx->fact_seen[tid >> 3] |= (uint8_t)(1u << (tid & 7u));
        }
    }

    /* 3. Format "[fact: <ctx>] <prompt>" and BPE-encode */
    char clean_q[168];
    clean_ascii(input, clean_q, sizeof(clean_q));
    {
        sbuf_t sb;
        sb_init(&sb, ctx->inp_buf, sizeof(ctx->inp_buf));
        sb_str(&sb, "[fact: ");
        sb_str(&sb, has_fact ? ctx->fact_buf : "none");
        sb_str(&sb, "] ");
        sb_str(&sb, clean_q);
    }

    ctx->tok_buf[0] = XF_TOK_USER;
    uint16_t n_enc = bpe_encode(ctx->inp_buf, ctx->tok_buf + 1, 250);
    if (n_enc > (XF_MAX_CTX - 48u)) n_enc = (XF_MAX_CTX - 48u);
    uint16_t n_in = (uint16_t)(n_enc + 2u);
    ctx->tok_buf[n_enc + 1u] = XF_TOK_BOT;

    /* Fresh KV cache per grounded RAG prompt (matches IntXFormer8 bit-for-bit) */
    ctx->kv_pos = 0;

    ai_progress_t pr;
    pr.size = sizeof(pr);
    pr.tokens_in_total = n_in;
    pr.tokens_out = 0;
    pr.bytes_out = 0;
    pr.text = output;
    pr.text_len = 0;

    /* 4. Prefill prompt tokens (skip output head until the last prefill token) */
    for (uint16_t i = 0; i < n_in; ++i) {
        xf_step(ctx, ctx->tok_buf[i], (i + 1u == n_in));
        if (callback) {
            pr.status = AI_STATUS_INPUT;
            pr.tokens_in = (size_t)(i + 1u);
            pr.text = output;
            pr.text_len = 0;
            if (callback(&pr, user) != 0) {
                ctx->busy = 0;
                return AI_ERR_CANCELLED;
            }
        }
    }

    /* 5. Autoregressive decode with context trigram/bigram boost & 3-gram block */
    uint16_t max_new = (uint16_t)(XF_MAX_CTX - n_in - 1u);
    if (max_new > 64u) max_new = 64u;
    uint16_t n_out = 0;
    size_t out_bytes = 0;
    bool leading_ws = true;

    for (uint16_t step = 0; step < max_new; ++step) {
        int24_t *L = ctx->logits;
        L[XF_TOK_PAD]  = -1000000;
        L[XF_TOK_USER] = -1000000;
        L[XF_TOK_BOT]  = -1000000;

        if (n_fact_toks > 0) {
            /* Context unigram boost (+192 Q8 = +0.75 nat) */
            for (uint16_t v = 4; v < XF_V; ++v) {
                if (ctx->fact_seen[v >> 3] & (1u << (v & 7u))) {
                    L[v] += 192;
                }
            }
            /* Context trigram (+1792) else bigram (+1280) continuation boost */
            bool tri_hit = false;
            if (n_out >= 2) {
                uint16_t p0 = ctx->out_toks[n_out - 2];
                uint16_t p1 = ctx->out_toks[n_out - 1];
                for (uint16_t j = 0; j + 2 < n_fact_toks; ++j) {
                    if (ctx->fact_toks[j] == p0 && ctx->fact_toks[j + 1] == p1) {
                        L[ctx->fact_toks[j + 2]] += 1792;
                        tri_hit = true;
                    }
                }
            }
            if (!tri_hit && n_out >= 1) {
                uint16_t prev = ctx->out_toks[n_out - 1];
                for (uint16_t j = 0; j + 1 < n_fact_toks; ++j) {
                    if (ctx->fact_toks[j] == prev) {
                        L[ctx->fact_toks[j + 1]] += 1280;
                    }
                }
            }
        }

        /* Block 3-gram repeats */
        if (n_out >= 2) {
            uint16_t p0 = ctx->out_toks[n_out - 2];
            uint16_t p1 = ctx->out_toks[n_out - 1];
            for (uint16_t j = 0; j + 2 < n_out; ++j) {
                if (ctx->out_toks[j] == p0 && ctx->out_toks[j + 1] == p1) {
                    L[ctx->out_toks[j + 2]] = -1000000;
                }
            }
        }

        /* Greedy argmax (matches IntXFormer8 bit-for-bit!) */
        uint16_t nxt = XF_TOK_END;
        int24_t best = L[XF_TOK_END];
        for (uint16_t v = 4; v < XF_V; ++v) {
            if (L[v] > best) {
                best = L[v];
                nxt = v;
            }
        }
        if (nxt == XF_TOK_END) break;

        ctx->out_toks[n_out++] = nxt;

        uint8_t plen = 0;
        const uint8_t *pbytes = bpe_piece(nxt, &plen);
        size_t chunk_start = out_bytes;
        for (uint8_t k = 0; k < plen && out_bytes + 1 < output_size; ++k) {
            char ch = (char)pbytes[k];
            if (leading_ws && ch == ' ') continue;
            leading_ws = false;
            output[out_bytes++] = ch;
        }
        output[out_bytes] = '\0';

        if (callback) {
            pr.status = AI_STATUS_REPLY;
            pr.tokens_in = n_in;
            pr.tokens_out = n_out;
            pr.bytes_out = out_bytes;
            pr.text = output + chunk_start;
            pr.text_len = (uint8_t)(out_bytes - chunk_start);
            if (callback(&pr, user) != 0) {
                ctx->busy = 0;
                return AI_ERR_CANCELLED;
            }
        }

        if (out_bytes + 1 >= output_size) break;
        if (step + 1u < max_new) {
            xf_step(ctx, nxt, true);
        }
    }

    /* Trim trailing whitespace */
    while (out_bytes > 0 && output[out_bytes - 1] == ' ') {
        output[--out_bytes] = '\0';
    }

    if (callback) {
        pr.status = AI_STATUS_DONE;
        pr.tokens_in = n_in;
        pr.tokens_out = n_out;
        pr.bytes_out = out_bytes;
        pr.text = output + out_bytes;
        pr.text_len = 0;
        callback(&pr, user);
    }

    ++ctx->turn_count;
    ctx->busy = 0;
    return AI_OK;
}

typedef struct {
    char magic[6]; /* "AICS8\0" */
    uint8_t active_subj;
    uint8_t turn_count;
    uint24_t seed;
    char dir_buf[168];
} aice_save_t;

static bool valid_var_name(const char *name) {
    if (!name || !name[0]) return false;
    if (!((name[0] >= 'A' && name[0] <= 'Z') || (name[0] >= 'a' && name[0] <= 'z'))) return false;
    size_t len = 0;
    for (; name[len]; ++len) {
        char c = name[len];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')))
            return false;
    }
    return len >= 1 && len <= 8;
}

uint8_t c_ai_SaveContext(aice_host_t *host, const char *name) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_ERR_NOT_INITIALIZED;
    if (ctx->busy) return AI_ERR_BUSY;
    if (!valid_var_name(name) || !host->ti_Open) return AI_ERR_ARGUMENT;

    /* Check if existing var is non-save */
    uint8_t r = host->ti_Open(name, "r");
    if (r) {
        char hdr[6] = {0};
        host->ti_Read(hdr, 1, 6, r);
        host->ti_Close(r);
        if (memcmp(hdr, "AICS8", 6) != 0) return AI_ERR_STORAGE;
    }

    uint8_t w = host->ti_Open(name, "w");
    if (!w) return AI_ERR_STORAGE;
    aice_save_t sv;
    memcpy(sv.magic, "AICS8", 6);
    sv.active_subj = ctx->active_subj;
    sv.turn_count = ctx->turn_count;
    sv.seed = ctx->seed;
    memcpy(sv.dir_buf, ctx->dir_buf, sizeof(sv.dir_buf));
    size_t n = host->ti_Write(&sv, sizeof(sv), 1, w);
    host->ti_Close(w);
    return (n == 1) ? AI_OK : AI_ERR_STORAGE;
}

uint8_t c_ai_LoadContext(aice_host_t *host, const char *name) {
    aice_ctx_t *ctx = get_ctx(host);
    if (!ctx) return AI_ERR_NOT_INITIALIZED;
    if (ctx->busy) return AI_ERR_BUSY;
    if (!valid_var_name(name) || !host->ti_Open) return AI_ERR_ARGUMENT;

    uint8_t r = host->ti_Open(name, "r");
    if (!r) return AI_ERR_STORAGE;
    aice_save_t sv;
    size_t n = host->ti_Read(&sv, sizeof(sv), 1, r);
    host->ti_Close(r);
    if (n != 1 || memcmp(sv.magic, "AICS8", 6) != 0) return AI_ERR_STORAGE;

    ctx->active_subj = sv.active_subj;
    ctx->turn_count = sv.turn_count;
    ctx->seed = sv.seed;
    memcpy(ctx->dir_buf, sv.dir_buf, sizeof(sv.dir_buf));
    ctx->kv_pos = 0;
    return AI_OK;
}
