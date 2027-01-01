/* libaice: LAIP v4-v8 chained AppVar runtime.
 *
 * Reads weights and phrase/knowledge banks directly from chained TI-84+ CE
 * AppVars in Flash/RAM via FILEIOC (ti_Open + ti_GetDataPtr), supporting
 * up to LAIP_MAX_CHAIN segments with bounded working memory.
 */
#include <fileioc.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../libaice.h"
#include "aice_pack.h"

#define TOPK_CAP 24u
#define PREF_CAP 8u
#define DEFAULT_SAVE_NAME "LibAISav"
#define SAVE_MAGIC_0 'A'
#define SAVE_MAGIC_1 'I'
#define SAVE_MAGIC_2 'S'
#define SAVE_MAGIC_3 'V'
#define SAVE_VER     6u

typedef struct {
    char name[9];
    const uint8_t *payload;
    uint24_t stream_start;
    uint16_t part_bytes;
} chain_seg_t;

typedef struct __attribute__((packed)) {
    char magic[4];
    uint8_t ver;
    char pack_name[9];
    uint8_t turn_counter;
    uint8_t recent_n;
    uint16_t recent_cores[6];
    union {
        int8_t pref_bias[LAIP_MAX_HDIM];
        uint32_t subject_family; /* v8 uses fact IDs instead of matrix preferences */
    };
    uint8_t liked_n;
    uint8_t disliked_n;
    uint16_t liked_cores[PREF_CAP];
    uint16_t disliked_cores[PREF_CAP];
} aice_save_t;

typedef struct {
    uint16_t idx;
    int24_t score;
} topk_item_t;

/* Active session state (lives in library RAM). */
static bool g_open = false;
static bool g_busy = false;
static char g_head_name[9];
static uint8_t g_pack_flags = 0;
static uint8_t g_n_segs = 0;
static uint24_t g_total_bytes = 0;
static chain_seg_t g_segs[LAIP_MAX_CHAIN];
static laip_pack_hdr_t g_hdr;

/* Logical stream offsets for every table inside the active chain. */
static uint32_t off_is_unk;
static uint32_t off_has_topic;
static uint32_t off_w1;
static uint32_t off_b1;
static uint32_t off_wm;
static uint32_t off_bm;
static uint32_t off_w2;
static uint32_t off_b2;
static uint32_t off_wu;
static uint32_t off_eo;
static uint32_t off_bo;
static uint32_t off_ec;
static uint32_t off_bc;
static uint32_t off_ez;
static uint32_t off_bz;
static uint32_t off_t01;
static uint32_t off_t12;
static uint32_t off_m01;
static uint32_t off_m12;
static uint32_t off_open_offs;
static uint32_t off_core_offs;
static uint32_t off_close_offs;
static uint32_t off_str_pool;

/* Conversation, feedback memory & PRNG state */
static uint8_t g_turn = 0;
static uint32_t g_prng = 0x5A17C3E1UL;
static uint16_t g_recent_cores[6];
static uint8_t g_recent_n = 0;
static char g_directions[161];

/* Conversation feedback overlay applied on top of active Flash weights */
static bool g_has_last = false;
static bool g_pref_dirty = false;
static uint16_t g_last_oid = 0;
static uint16_t g_last_cid = 0;
static int8_t g_last_u0[LAIP_MAX_HDIM];
static int8_t g_pref_bias[LAIP_MAX_HDIM];
static uint16_t g_liked_cores[PREF_CAP];
static uint8_t g_liked_n = 0;
static uint16_t g_disliked_cores[PREF_CAP];
static uint8_t g_disliked_n = 0;

/* Static scratch buffers (eliminates large stack frames under ez80-clang -Oz) */
static int16_t feat_acc[LAIP_MAX_DIN];
static char feat_words[24][24];
static int8_t comp_x[LAIP_MAX_DIN];
static int8_t comp_h[LAIP_MAX_HDIM];
static uint8_t comp_h_mod[LAIP_MAX_HDIM];
static int8_t comp_u0[LAIP_MAX_HDIM];
static int8_t comp_u1[LAIP_MAX_HDIM];
static int8_t comp_u2[LAIP_MAX_HDIM];
static uint8_t row_scratch[LAIP_MAX_DIN];
static topk_item_t g_topk[TOPK_CAP];
static char g_reply_scratch[384];
/* One volatile math turn, never persisted in subject history. */
static char last_equation[180];
static intent_hint_t last_math_hint;
static char core_str_buf[240];
static char prompt_kw[12][24];
static uint8_t pack_version;

/* ------------------------------------------------------------------------- */
/* Chained AppVar Reader                                                     */
/* ------------------------------------------------------------------------- */

static bool valid_link(const uint8_t *raw, uint16_t fsz, uint8_t expected_kind, uint16_t expected_seq) {
    if (!raw || fsz < sizeof(laip_link_hdr_t)) return false;
    const laip_link_hdr_t *lh = (const laip_link_hdr_t *)raw;
    if (lh->magic[0] != LAIP_MAGIC_0 || lh->magic[1] != LAIP_MAGIC_1 ||
        lh->magic[2] != LAIP_MAGIC_2 || lh->magic[3] != LAIP_MAGIC_3) return false;
#ifdef AICE_INDEXED_ONLY
    if (lh->version == LAIP_VER_4) return false;
#endif
    if (lh->version != LAIP_VER_4 && lh->version != LAIP_VER_5 && lh->version != LAIP_VER_6 && lh->version != LAIP_VER_7 && lh->version != LAIP_VER_8) return false;
    if (lh->kind != expected_kind || lh->seq_idx != expected_seq) return false;
    if ((uint32_t)sizeof(laip_link_hdr_t) + (uint32_t)lh->part_bytes > (uint32_t)fsz) return false;
    return true;
}

static bool lang_open(void);
static void no_language(void);
#include "levels.h"

static bool resolve_chain(const char *head_name) {
    char cur[9];
    uint8_t k = 0;
    while (head_name[k] && k < 8) { cur[k] = head_name[k]; ++k; }
    cur[k] = '\0';

    g_n_segs = 0;
    g_total_bytes = 0;
    if (!strcmp(cur,"LibAITrn")) {
        /* No subject: only math and facts taught to the general file. */
        memset(levels,0,sizeof levels);
        pack_version = LAIP_VER_8;
        no_language();
        return true;
    }

    while (cur[0] && g_n_segs < LAIP_MAX_CHAIN) {
        uint8_t h = ti_Open(cur, "r");
        if (!h) return false;
        uint16_t fsz = ti_GetSize(h);
        const uint8_t *raw = (const uint8_t *)ti_GetDataPtr(h);
        uint8_t expected_kind = (g_n_segs == 0) ? LAIP_KIND_HEAD : LAIP_KIND_PART;
        if (!valid_link(raw, fsz, expected_kind, (uint16_t)g_n_segs)) {
            ti_Close(h);
            return false;
        }
        const laip_link_hdr_t *lh = (const laip_link_hdr_t *)raw;
        if (g_n_segs == 0) {
            g_pack_flags = lh->flags;
            pack_version = lh->version;
        } else if (lh->version != pack_version) {
            ti_Close(h);
            return false;
        }

        chain_seg_t *seg = &g_segs[g_n_segs];
        memcpy(seg->name, cur, 9);
        seg->payload = raw + sizeof(laip_link_hdr_t);
        seg->stream_start = g_total_bytes;
        seg->part_bytes = lh->part_bytes;
        g_total_bytes += lh->part_bytes;
        ++g_n_segs;

        char nxt[9];
        memcpy(nxt, lh->next_name, 9);
        nxt[8] = '\0';
        ti_Close(h);

        /* Reject self-cycles */
        for (uint8_t p = 0; p < g_n_segs; ++p) {
            if (nxt[0] && strcmp(g_segs[p].name, nxt) == 0) return false;
        }
        memcpy(cur, nxt, 9);
    }
    if (cur[0] != '\0') return false; /* chain exceeded LAIP_MAX_CHAIN */
    if (pack_version == LAIP_VER_8) {
        if (g_n_segs != 1 || !level_load(head_name, 0, 0, &levels[0])) return false;
        for (uint8_t i = 1; i < 3; ++i)
            level_load(head_name, i, levels[0].family, &levels[i]);
        return level_select(0);
    }
    return g_n_segs > 0 && (pack_version != LAIP_VER_7 || lang_open());
}

static bool chain_read(uint24_t off, void *dst, uint16_t len) {
    if (off + len > g_total_bytes) return false;
    uint8_t *out = (uint8_t *)dst;
    uint16_t rem = len;
    uint24_t cur = off;

    for (uint8_t i = 0; i < g_n_segs && rem > 0; ++i) {
        const chain_seg_t *seg = &g_segs[i];
        uint24_t seg_end = seg->stream_start + seg->part_bytes;
        if (cur >= seg->stream_start && cur < seg_end) {
            uint16_t local_off = (uint16_t)(cur - seg->stream_start);
            uint16_t avail = (uint16_t)(seg->part_bytes - local_off);
            uint16_t take = (rem < avail) ? rem : avail;
            memcpy(out, seg->payload + local_off, take);
            out += take;
            cur += take;
            rem -= take;
        }
    }
    return rem == 0;
}

static const void *chain_ptr(uint24_t off, uint16_t len, void *scratch) {
    if (off + len > g_total_bytes) return NULL;
    for (uint8_t i = 0; i < g_n_segs; ++i) {
        const chain_seg_t *seg = &g_segs[i];
        uint24_t seg_end = seg->stream_start + seg->part_bytes;
        if (off >= seg->stream_start && off + len <= seg_end) {
            return seg->payload + (uint16_t)(off - seg->stream_start);
        }
    }
    if (!chain_read(off, scratch, len)) return NULL;
    return scratch;
}

static int32_t chain_i32(uint24_t off) {
    int32_t v = 0;
    chain_read(off, &v, sizeof v);
    return v;
}

static uint24_t chain_u32(uint24_t off) {
    uint32_t v = 0;
    chain_read(off, &v, sizeof v);
    return v;
}

static uint8_t chain_u8(uint24_t off) {
    uint8_t v = 0;
    chain_read(off, &v, 1);
    return v;
}

static bool compute_offsets(void) {
    if (pack_version == LAIP_VER_8 && !levels[0].stream) return true;
    if (pack_version >= LAIP_VER_5) {
        return g_total_bytes > 328 && chain_read(0, &g_hdr, 72) &&
               g_hdr.n_core && chain_read(72, g_hdr.exp_lut, 256);
    }
    if (g_total_bytes < sizeof g_hdr) return false;
    if (!chain_read(0, &g_hdr, sizeof g_hdr)) return false;
    if (g_hdr.d_in != LAIP_MAX_DIN || g_hdr.n_cue != LAIP_MAX_CUE ||
        g_hdr.h_dim == 0 || g_hdr.h_dim > LAIP_MAX_HDIM ||
        g_hdr.n_open == 0 || g_hdr.n_core == 0 || g_hdr.n_close == 0) {
        return false;
    }

    uint32_t D = g_hdr.d_in;
    uint32_t H = g_hdr.h_dim;
    uint32_t O = g_hdr.n_open;
    uint32_t C = g_hdr.n_core;
    uint32_t Z = g_hdr.n_close;

    uint32_t p = sizeof g_hdr;
    off_is_unk    = p; p += C;
    off_has_topic = p; p += C;
    off_w1        = p; p += H * D;
    off_b1        = p; p += H * 4u;
    off_wm        = p; p += H * D;
    off_bm        = p; p += H * 4u;
    off_w2        = p; p += H * H;
    off_b2        = p; p += H * 4u;
    off_wu        = p; p += H;
    off_eo        = p; p += O * H;
    off_bo        = p; p += O * 4u;
    off_ec        = p; p += C * H;
    off_bc        = p; p += C * 4u;
    off_ez        = p; p += Z * H;
    off_bz        = p; p += Z * 4u;
    off_t01       = p; p += O * H;
    off_t12       = p; p += C * H;
    off_m01       = p; p += O * C;
    off_m12       = p; p += C * Z;
    off_open_offs = p; p += (O + 1u) * 4u;
    off_core_offs = p; p += (C + 1u) * 4u;
    off_close_offs= p; p += (Z + 1u) * 4u;
    off_str_pool  = p;

    uint32_t last_len = chain_u32(off_close_offs + Z * 4u);
    if (off_str_pool + last_len > g_total_bytes) return false;
    return true;
}

/* ------------------------------------------------------------------------- */
/* Legacy featurizer and topic extraction                                    */
/* ------------------------------------------------------------------------- */

static uint32_t djb2_str(const char *s, size_t n) {
    uint32_t h = 5381UL;
    for (size_t i = 0; i < n; ++i) {
        h = ((h << 5) + h) + (uint8_t)s[i];
    }
    return h;
}

static bool str_eq(const char *a, const char *b) {
    while (*a) {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *b == '\0';
}

__attribute__((noinline))
static bool word_in_list(const char *w, const char * const *lst) {
    for (uint8_t i = 0; lst[i]; ++i) {
        if (str_eq(w, lst[i])) return true;
    }
    return false;
}

/* A flat list needs no pointer or relocation entry for each word. */
__attribute__((noinline))
static bool in_words(const char *w, const char *list) {
    while (*list) {
        const char *p = w;
        while (*p && *p == *list) { ++p; ++list; }
        if (!*p && (!*list || *list == ' ')) return true;
        while (*list && *list++ != ' ') {}
    }
    return false;
}

static const char * const W_COMP[] = {
    "smart","genius","brilliant","clever","cool","awesome","funny",
    "hilarious","good","great","best","nice","amazing","love","thank",
    "thanks","thx","ty","rock","impressive","favorite","sweet",NULL
};
static const char * const W_INS[] = {
    "dumb","stupid","idiot","moron","suck","sucks","trash","garbage",
    "useless","shut","hate","bad","worst","terrible","ugly","annoying",
    "lag","slow","lame","pathetic","broken","loser",NULL
};
static const char * const W_TRIV[] = {
    "capital","president","invented","born","died","won","painted",
    "country","city","ocean","mountain","planet","moon","moons","history",
    "war","king","queen","movie","song","population","tall","deep",
    "distance","year","century","author","wrote","discovered","matter",
    "quantum","photosynthesis","pyramids","eiffel","breakfast","dog",
    "recipe","stock","price","boiling","dolphins","gravity","explain",
    "define","meaning",NULL
};
static const char * const W_DOC[] = {
    "doctor","tardis","fez","fezzes","bowtie","bow","tie","ties",
    "geronimo","dalek","daleks","cyberman","cybermen","custard","sonic",
    "screwdriver","gallifrey","angel","angels","pond","rory","river",
    "toaster","ti84","ti","84","ez80","calculator","ram","flash",
    "battery","batteries","48","mhz",NULL
};
static const char * const W_WH[] = {
    "who","what","where","when","why","how","which","whose",NULL
};
static const char * const W_MATH[] = {
    "math","calculus","algebra","derivative","integral","equation","solve",
    "homework","essay","test","exam","worksheet",NULL
};
static const char * const W_AI[] = {
    "chatgpt","gpt","gpt4","claude","gemini","siri","alexa","openai","llm","ai",NULL
};
static const char * const W_TIME[] = {
    "time","weather","rain","raining","day","date","hot","cold","outside","clock",NULL
};
static const char * const W_YOU[] = {
    "you","your","youre","you're","u","ur",NULL
};
static const char * const W_ME[] = {
    "i","me","my","im","i'm",NULL
};
static const char * const W_FB_POS[] = {
    "good","great","nice","funny","hilarious","clever","awesome","amazing",
    "cool","love","loved","like","liked","correct","right","helpful",
    "thanks","thank","thx","ty","yes","yep","based","brilliant",NULL
};
static const char * const W_FB_NEG[] = {
    "bad","wrong","nope","terrible","awful","horrible","trash","garbage",
    "useless","annoying","lame","stupid","dumb","boring","suck","sucks",
    "hate","hated","unhelpful","nonsense","weird","stop",NULL
};
static const char * const W_FB_NEGATE[] = {
    "not","no","never","dont","don't","isnt","isn't","wasnt","wasn't",NULL
};
static const char * const W_FB_TARGET[] = {
    "answer","reply","response","joke","that","one","this","it",NULL
};
static const char W_KW_STOP[] =
    "a an the is are was were be do does did can could would should will about of in "
    "on to for with tell me explain define give what how why who where when which and "
    "or it this that";
static const char W_KW_GREET[] =
    "hi hello hey yo sup hiya greetings";
static const char * const W_TOPIC_STOP[] = {
    "a","an","the","is","are","was","were","be","do","does","did",
    "can","could","would","should","will","about","of","in","on",
    "to","for","with","tell","me","explain","define","give","and",
    "calculator","geronimo","you","your","youre","u","ur",
    "please","bro","mate","now","this","that","it",
    "re","ve","ll","im","am","have","has","had","been",
    "dont","cant","whats","whos","isnt","arent",NULL
};

__attribute__((noinline))
static void matrix_featurize(const char *text, int8_t feat[LAIP_MAX_DIN]) {
    memset(feat_acc, 0, sizeof feat_acc);
    uint16_t hash_mod = (uint16_t)(g_hdr.d_in - g_hdr.n_cue);

    bool has_q = false, has_ex = false, has_dig = false;
    for (const char *t = text; *t; ++t) {
        if (*t == '?') has_q = true;
        if (*t == '!') has_ex = true;
        if (*t >= '0' && *t <= '9') has_dig = true;
    }

    uint8_t nw = 0;
    const char *p = text;
    while (*p && nw < 24) {
        uint8_t wl = 0;
        while (*p) {
            char c = *p++;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') {
                if (wl < 23) feat_words[nw][wl++] = c;
            } else {
                break;
            }
        }
        if (wl > 0) {
            feat_words[nw][wl] = '\0';
            ++nw;
        }
    }

    bool has_comp = false, has_ins = false, has_triv = false, has_doc = false;
    bool has_wh = false, has_you = false, has_me = false;
    bool has_math = false, has_ai = false, has_time = false;

    for (uint8_t i = 0; i < nw; ++i) {
        const char *w = feat_words[i];
        size_t wl = strlen(w);
        if (word_in_list(w, W_COMP)) has_comp = true;
        if (word_in_list(w, W_INS))  has_ins = true;
        if (word_in_list(w, W_TRIV)) has_triv = true;
        if (word_in_list(w, W_DOC))  has_doc = true;
        if (word_in_list(w, W_WH))   has_wh = true;
        if (word_in_list(w, W_YOU))  has_you = true;
        if (word_in_list(w, W_ME))   has_me = true;
        if (word_in_list(w, W_MATH)) has_math = true;
        if (word_in_list(w, W_AI))   has_ai = true;
        if (word_in_list(w, W_TIME)) has_time = true;

        uint32_t h = djb2_str(w, wl);
        uint16_t idx = (uint16_t)(h % hash_mod);
        feat_acc[idx] += (((h >> 8) & 1u) == 0) ? 4 : -4;

        if (wl >= 4) {
            char tg[4];
            tg[0] = '#';
            for (size_t k = 0; k + 2 < wl; ++k) {
                tg[1] = w[k]; tg[2] = w[k + 1]; tg[3] = w[k + 2];
                uint32_t hg = djb2_str(tg, 4);
                uint16_t gidx = (uint16_t)(hg % hash_mod);
                feat_acc[gidx] += (((hg >> 8) & 1u) == 0) ? 1 : -1;
            }
        }
        if (i + 1 < nw) {
            char bg[50];
            size_t l2 = strlen(feat_words[i + 1]);
            memcpy(bg, w, wl);
            bg[wl] = '_';
            memcpy(bg + wl + 1, feat_words[i + 1], l2);
            uint32_t hb = djb2_str(bg, wl + 1 + l2);
            uint16_t bidx = (uint16_t)(hb % hash_mod);
            feat_acc[bidx] += (((hb >> 8) & 1u) == 0) ? 6 : -6;
        }
    }

    int8_t cues[LAIP_MAX_CUE] = {
        (has_q || has_wh) ? 1 : 0,
        has_ex ? 1 : 0,
        has_dig ? 1 : 0,
        (nw <= 2) ? 1 : 0,
        (nw >= 6) ? 1 : 0,
        has_comp ? 1 : 0,
        has_ins ? 1 : 0,
        has_triv ? 1 : 0,
        has_doc ? 1 : 0,
        has_you ? 1 : 0,
        has_me ? 1 : 0,
        has_math ? 1 : 0,
        has_ai ? 1 : 0,
        has_time ? 1 : 0,
        has_wh ? 1 : 0,
        (has_comp && (has_q || has_wh || has_triv)) ? 1 :
            ((has_ins && (has_q || has_wh || has_triv)) ? -1 : 0),
    };
    for (uint8_t k = 0; k < LAIP_MAX_CUE; ++k) {
        feat_acc[hash_mod + k] = (cues[k] > 0) ? 8 : ((cues[k] < 0) ? -8 : 0);
    }

    for (uint16_t i = 0; i < g_hdr.d_in; ++i) {
        int16_t v = feat_acc[i];
        if (v > 16) v = 16;
        if (v < -16) v = -16;
        int16_t s = (v >= 0) ? (int16_t)((v * 15 + 1) / 2) : (int16_t)(-(((-v) * 15 + 1) / 2));
        feat[i] = (int8_t)s;
    }
}

static bool extract_topic(const char *prompt, char *out, size_t cap) {
    out[0] = '\0';
    size_t pos = 0;
    uint8_t kept = 0;
    const char *p = prompt;
    while (*p && kept < 3) {
        char w[24];
        uint8_t wl = 0;
        while (*p) {
            char c = *p++;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                if (wl < 23) w[wl++] = c;
            } else {
                break;
            }
        }
        if (wl < 2) continue;
        w[wl] = '\0';
        if (word_in_list(w, W_COMP) || word_in_list(w, W_INS) ||
            word_in_list(w, W_WH)   || word_in_list(w, W_TOPIC_STOP)) {
            continue;
        }
        size_t need = (kept > 0 ? 1u : 0u) + wl;
        if (pos + need > 22 || pos + need >= cap) break;
        if (kept > 0) out[pos++] = ' ';
        memcpy(out + pos, w, wl);
        pos += wl;
        out[pos] = '\0';
        ++kept;
    }
    if (pos < 3 || pos > 22) {
        out[0] = '\0';
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- */
/* Streaming Top-K Probabilistic Sampler                                     */
/* ------------------------------------------------------------------------- */

static uint8_t topk_n = 0;
static int24_t topk_best = -8000000;

static void topk_reset(void) {
    topk_n = 0;
    topk_best = -8000000;
}

static void topk_push(uint16_t idx, int24_t sc) {
    if (sc <= -100000) return;
    if (sc > topk_best) topk_best = sc;
    if (topk_n < TOPK_CAP) {
        g_topk[topk_n].idx = idx;
        g_topk[topk_n].score = sc;
        ++topk_n;
        return;
    }
    uint8_t min_i = 0;
    int24_t min_s = g_topk[0].score;
    for (uint8_t k = 1; k < TOPK_CAP; ++k) {
        if (g_topk[k].score < min_s) {
            min_s = g_topk[k].score;
            min_i = k;
        }
    }
    if (sc > min_s) {
        g_topk[min_i].idx = idx;
        g_topk[min_i].score = sc;
    }
}

static uint16_t topk_sample(int24_t min_p_gap) {
    if (topk_n == 0) return 0;
    uint16_t best_idx = g_topk[0].idx;
    int24_t best_sc = g_topk[0].score;
    uint16_t w[TOPK_CAP];
    uint32_t tot = 0;

    for (uint8_t k = 0; k < topk_n; ++k) {
        if (g_topk[k].score > best_sc) {
            best_sc = g_topk[k].score;
            best_idx = g_topk[k].idx;
        }
    }
    for (uint8_t k = 0; k < topk_n; ++k) {
        int24_t diff = best_sc - g_topk[k].score;
        if (diff >= 0 && diff <= min_p_gap) {
            int24_t idx = diff * 2;
            if (idx > 255) idx = 255;
            uint16_t wi = (uint16_t)g_hdr.exp_lut[idx];
            w[k] = wi;
            tot += wi;
        } else {
            w[k] = 0;
        }
    }
    if (tot == 0) return best_idx;

    g_prng = g_prng * 1664525UL + 1013904223UL;
    uint32_t r = (g_prng >> 8) % tot;
    uint32_t acc = 0;
    for (uint8_t k = 0; k < topk_n; ++k) {
        acc += w[k];
        if (r < acc) return g_topk[k].idx;
    }
    return best_idx;
}

static void read_pool_str(uint32_t offs_base, uint16_t idx, char *dst, size_t cap) {
    if (cap == 0) return;
    uint32_t s0 = chain_u32(offs_base + (uint32_t)idx * 4u);
    uint32_t s1 = chain_u32(offs_base + (uint32_t)(idx + 1u) * 4u);
    uint32_t slen = (s1 > s0) ? (s1 - s0) : 0u;
    if (slen >= cap) slen = (uint32_t)(cap - 1u);
    if (slen > 0) chain_read(off_str_pool + s0, dst, (uint16_t)slen);
    dst[slen] = '\0';
}

static bool core_in_list(uint16_t cid, const uint16_t *arr, uint8_t n) {
    for (uint8_t i = 0; i < n; ++i) {
        if (arr[i] == cid) return true;
    }
    return false;
}

static void core_list_remove(uint16_t cid, uint16_t *arr, uint8_t *n) {
    uint8_t cnt = *n;
    for (uint8_t i = 0; i < cnt; ++i) {
        if (arr[i] == cid) {
            if (i + 1 < cnt) memmove(&arr[i], &arr[i + 1], (size_t)(cnt - i - 1) * sizeof arr[0]);
            --(*n);
            return;
        }
    }
}

static void core_list_push(uint16_t cid, uint16_t *arr, uint8_t *n) {
    core_list_remove(cid, arr, n);
    if (*n < PREF_CAP) {
        arr[(*n)++] = cid;
    } else {
        memmove(arr, arr + 1, (PREF_CAP - 1) * sizeof arr[0]);
        arr[PREF_CAP - 1] = cid;
    }
}

static void reset_pref_memory(void) {
    g_has_last = false;
    g_pref_dirty = false;
    g_last_oid = 0;
    g_last_cid = 0;
    memset(g_last_u0, 0, sizeof g_last_u0);
    memset(g_pref_bias, 0, sizeof g_pref_bias);
    g_liked_n = 0;
    g_disliked_n = 0;
    memset(g_liked_cores, 0, sizeof g_liked_cores);
    memset(g_disliked_cores, 0, sizeof g_disliked_cores);
}

static int8_t detect_feedback(const char *prompt) {
    if (!prompt || !g_has_last) return 0;
    for (const char *t = prompt; *t; ++t) {
        if (*t == '?') return 0;
    }

    char words[12][20];
    uint8_t nw = 0;
    const char *p = prompt;
    while (*p && nw < 12) {
        uint8_t wl = 0;
        while (*p) {
            char c = *p++;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') {
                if (wl < 19) words[nw][wl++] = c;
            } else {
                break;
            }
        }
        if (wl > 0) {
            words[nw][wl] = '\0';
            ++nw;
        }
    }
    if (nw == 0 || nw > 8) return 0;

    int8_t pos = 0, neg = 0;
    bool has_target = false;
    for (uint8_t i = 0; i < nw; ++i) {
        bool negated = (i > 0 && word_in_list(words[i - 1], W_FB_NEGATE));
        if (word_in_list(words[i], W_FB_POS)) {
            if (negated) ++neg;
            else ++pos;
        } else if (word_in_list(words[i], W_FB_NEG)) {
            if (negated) ++pos;
            else ++neg;
        }
        if (word_in_list(words[i], W_FB_TARGET)) has_target = true;
    }
    if (pos == neg) return 0;
    if (nw > 5 && !has_target) return 0;
    return (pos > neg) ? 1 : -1;
}

static void apply_feedback_step(const char *prompt, uint8_t h_dim) {
    int8_t fb = detect_feedback(prompt);
    if (fb == 0) return;

    for (uint8_t d = 0; d < h_dim && d < LAIP_MAX_HDIM; ++d) {
        int16_t delta = (int16_t)g_last_u0[d] * (int16_t)fb;
        delta = (delta >= 0) ? (delta >> 4) : -((-delta) >> 4);
        int16_t nv = (int16_t)g_pref_bias[d] + delta;
        if (nv < -40) nv = -40;
        if (nv > 40) nv = 40;
        g_pref_bias[d] = (int8_t)nv;
    }

    if (fb > 0) {
        core_list_remove(g_last_cid, g_disliked_cores, &g_disliked_n);
        core_list_push(g_last_cid, g_liked_cores, &g_liked_n);
    } else {
        core_list_remove(g_last_cid, g_liked_cores, &g_liked_n);
        core_list_push(g_last_cid, g_disliked_cores, &g_disliked_n);
    }
    g_pref_dirty = true;
}

static uint8_t qa_intent, qa_detail;
static bool qa_asks_when;
static uint8_t extract_prompt_kws(const char *prompt, bool *is_greet_out) {
    *is_greet_out = false;
    qa_intent = qa_detail = 0;
    qa_asks_when = false;
    bool compact = pack_version >= LAIP_VER_5;
    uint8_t n_kw = 0;
    uint8_t nw = 0;
    bool has_greet = false;
    const char *p = prompt;

    while (*p) {
        char w[24];
        uint8_t wl = 0;
        while (*p) {
            char c = *p;
            if (compact && (c == '+' || c == '-' || c == '*' || c == '/' ||
                            c == '^' || c == '=' || c == '<' || c == '>' || c == '|')) {
                if (!wl) w[wl++] = *p++;
                break;
            }
            ++p;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                if (wl < 23) w[wl++] = c;
            } else {
                break;
            }
        }
        if (wl == 0) continue;
        w[wl] = '\0';
        ++nw;
        if (in_words(w, W_KW_GREET)) has_greet = true;
        if (compact) {
            if (!qa_intent) {
                if (str_eq(w,"how")) qa_intent = 1;
                else if (str_eq(w,"why")) qa_intent = 2;
                else if (str_eq(w,"when")) {
                    qa_intent = 3;
                    /* "What happens when ..." asks for an explanation.
                       Preserve the encoded intent for exact indexed matches. */
                    qa_asks_when = n_kw == 0;
                }
                else if (str_eq(w,"where")) qa_intent = 4;
            }
            if (pack_version >= LAIP_VER_6) {
                if (str_eq(w,"example") || str_eq(w,"examples")) qa_detail = 3;
                if (str_eq(w,"summary")) qa_detail = 5;
                if (str_eq(w,"related")) qa_detail = 4;
                if (str_eq(w,"purpose")) qa_detail = 1;
                if (str_eq(w,"work") || str_eq(w,"works")) qa_detail = 2;
            }
            if (str_eq(w,"please") || str_eq(w,"i")) continue;
        }
        if ((compact || wl >= 2) && !in_words(w, W_KW_STOP) &&
            !in_words(w, W_KW_GREET) && n_kw < (compact ? 12 : 6)) {
            bool dup = false;
            for (uint8_t k = 0; k < n_kw; ++k) {
                if (!compact && str_eq(prompt_kw[k], w)) { dup = true; break; }
            }
            if (!dup) {
                memcpy(prompt_kw[n_kw], w, wl + 1u);
                ++n_kw;
            }
        }
    }
    if (has_greet && nw <= 3 && n_kw == 0) *is_greet_out = true;
    return n_kw;
}

#include "knowledge.h"
#include "level_reply.h"

static int24_t score_core_keywords(uint16_t j, uint8_t n_kw, bool is_greet, uint8_t *hits_out) {
    *hits_out = 0;
    uint32_t s0 = chain_u32(off_core_offs + (uint32_t)j * 4u);
    uint32_t s1 = chain_u32(off_core_offs + (uint32_t)(j + 1u) * 4u);
    uint32_t slen32 = (s1 > s0) ? (s1 - s0) : 0u;
    uint16_t slen = (slen32 > 239u) ? 239u : (uint16_t)slen32;
    if (slen == 0) return 0;

    const char *str = (const char *)chain_ptr(off_str_pool + s0, slen, core_str_buf);
    if (!str) return 0;

    if (is_greet) {
        return (slen >= 11 && memcmp(str, "Ready with ", 11) == 0) ? 600 : 0;
    }
    if (n_kw == 0) return 0;

    uint8_t hit_mask = 0;
    uint8_t hits = 0, lead20 = 0, lead44 = 0;
    uint16_t p = 0;
    while (p < slen) {
        char w[24];
        uint8_t wl = 0;
        uint16_t wpos = p;
        while (p < slen) {
            char c = str[p++];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                if (wl < 23) w[wl++] = c;
            } else {
                break;
            }
        }
        if (wl < 2) continue;
        w[wl] = '\0';

        for (uint8_t k = 0; k < n_kw; ++k) {
            if (hit_mask & (uint8_t)(1u << k)) continue;
            size_t kl = strlen(prompt_kw[k]);
            bool match = (wl == kl && memcmp(w, prompt_kw[k], kl) == 0);
            if (!match && wl >= 4 && kl >= 4) {
                uint8_t minl = (wl < kl) ? wl : (uint8_t)kl;
                uint8_t diff = (wl > kl) ? (uint8_t)(wl - kl) : (uint8_t)(kl - wl);
                if (diff <= 3 && memcmp(w, prompt_kw[k], minl) == 0) match = true;
            }
            if (match) {
                hit_mask |= (uint8_t)(1u << k);
                ++hits;
                if (wpos < 20u) ++lead20;
                else if (wpos < 44u) ++lead44;
            }
        }
    }
    *hits_out = hits;
    if (hits == 0) return 0;
    return (int24_t)hits * 130 + (int24_t)lead20 * 80 + (int24_t)lead44 * 35 +
           ((hits == n_kw) ? 80 : 0);
}

__attribute__((noinline))
static void matrix_compose(const char *prompt, char *out, size_t cap) {
    matrix_featurize(prompt, comp_x);
    apply_feedback_step(prompt, g_hdr.h_dim);

    /* Mix RTC seconds + turn counter + prompt hash for non-repeating draws */
    uint8_t rtc_sec = *(volatile const uint8_t *)0xF30000u;
    g_prng ^= ((uint32_t)rtc_sec << 16) ^ ((uint32_t)g_turn * 0x9E3779B1UL);
    g_prng ^= djb2_str(prompt, strlen(prompt));
    if (g_prng == 0) g_prng = 0xA1CE8401UL;

    uint16_t D = g_hdr.d_in;
    uint8_t H = g_hdr.h_dim;

    for (uint8_t i = 0; i < H; ++i) {
        const int8_t *w1 = (const int8_t *)chain_ptr(off_w1 + (uint32_t)i * D, D, row_scratch);
        int24_t s1_w = (int24_t)chain_i32(off_b1 + (uint32_t)i * 4u);
        for (uint16_t j = 0; j < D; ++j) {
            if (comp_x[j]) s1_w += (int24_t)w1[j] * (int24_t)comp_x[j];
        }
        const int8_t *wm = (const int8_t *)chain_ptr(off_wm + (uint32_t)i * D, D, row_scratch);
        int24_t sm_w = (int24_t)chain_i32(off_bm + (uint32_t)i * 4u);
        for (uint16_t j = 0; j < D; ++j) {
            if (comp_x[j]) sm_w += (int24_t)wm[j] * (int24_t)comp_x[j];
        }

        int24_t v = (int24_t)(((int32_t)s1_w * (int32_t)g_hdr.k1_mul) >> 9);
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        comp_h[i] = (int8_t)v;

        int24_t mw = (int24_t)(((int32_t)sm_w * (int32_t)g_hdr.km_mul) >> 9);
        if (mw < -48) mw = -48;
        if (mw > 48) mw = 48;

        int24_t hm = (v * (64 + mw)) >> 6;
        if (hm < 0) hm = 0;
        if (hm > 191) hm = 191;
        comp_h_mod[i] = (uint8_t)hm;
    }

    for (uint8_t i = 0; i < H; ++i) {
        const int8_t *w = (const int8_t *)chain_ptr(off_w2 + (uint32_t)i * H, H, row_scratch);
        int24_t s = (int24_t)chain_i32(off_b2 + (uint32_t)i * 4u);
        for (uint8_t j = 0; j < H; ++j) {
            if (comp_h[j]) s += (int24_t)w[j] * (int24_t)comp_h[j];
        }
        int24_t v = (int24_t)(((int32_t)s * (int32_t)g_hdr.k2_mul) >> 9) +
                    (int24_t)comp_h_mod[i] + (int24_t)g_pref_bias[i];
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        comp_u0[i] = (int8_t)v;
    }

    const int8_t *wu = (const int8_t *)chain_ptr(off_wu, H, row_scratch);
    int24_t us = (int24_t)g_hdr.bu;
    for (uint8_t j = 0; j < H; ++j) us += (int24_t)wu[j] * (int24_t)comp_u0[j];
    int24_t unk_s = (int24_t)(((int32_t)us * (int32_t)g_hdr.m_u) >> 10);

    /* 1. Probabilistic Opener selection */
    topk_reset();
    for (uint16_t i = 0; i < g_hdr.n_open; ++i) {
        const int8_t *w = (const int8_t *)chain_ptr(off_eo + (uint32_t)i * H, H, row_scratch);
        int24_t s = (int24_t)chain_i32(off_bo + (uint32_t)i * 4u);
        for (uint8_t j = 0; j < H; ++j) s += (int24_t)w[j] * (int24_t)comp_u0[j];
        topk_push(i, (int24_t)(((int32_t)s * (int32_t)g_hdr.m_o) >> 10));
    }
    bool is_qa_pack = (g_hdr.n_close <= 1u);
    uint16_t oid = topk_sample(is_qa_pack ? 16 : 48);

    /* 2. Autoregressive weight modulation conditioned on sampled Opener */
    const int8_t *t01 = (const int8_t *)chain_ptr(off_t01 + (uint32_t)oid * H, H, row_scratch);
    for (uint8_t d = 0; d < H; ++d) {
        int32_t v = ((int32_t)comp_u0[d] * (64 + (int32_t)t01[d])) >> 6;
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        comp_u1[d] = (int8_t)v;
    }

    char topic[24];
    bool has_topic = extract_topic(prompt, topic, sizeof topic);
    bool is_greet = false;
    uint8_t n_kw = extract_prompt_kws(prompt, &is_greet);

    int24_t unk_boost = (unk_s > 0) ? (unk_s * 2 + 128) : 0;
    if (unk_boost > 640) unk_boost = 640;
    if (is_qa_pack && is_greet) unk_boost = 0;

    uint32_t m01_row = off_m01 + (uint32_t)oid * g_hdr.n_core;
    uint8_t max_hits = 0;
    topk_reset();

    /* First score all non-unknown cores (with keyword matching on Q&A packs). */
    for (uint16_t j = 0; j < g_hdr.n_core; ++j) {
        if (chain_u8(off_is_unk + j)) continue;
        int8_t tr = (int8_t)chain_u8(m01_row + j);
        if (tr == (int8_t)-128) continue;
        if (chain_u8(off_has_topic + j) && !has_topic) continue;

        const int8_t *w = (const int8_t *)chain_ptr(off_ec + (uint32_t)j * H, H, row_scratch);
        int24_t s = (int24_t)chain_i32(off_bc + (uint32_t)j * 4u);
        for (uint8_t d = 0; d < H; ++d) s += (int24_t)w[d] * (int24_t)comp_u1[d];
        int24_t sc = (int24_t)(((int32_t)s * (int32_t)g_hdr.m_c) >> 10);
        sc += (int24_t)tr * 4;
        if (is_qa_pack && (is_greet || n_kw > 0)) {
            uint8_t hits = 0;
            sc += score_core_keywords(j, n_kw, is_greet, &hits);
            if (hits > max_hits) max_hits = hits;
        }
        if (core_in_list(j, g_liked_cores, g_liked_n)) sc += 48;
        if (core_in_list(j, g_disliked_cores, g_disliked_n)) sc -= 140;
        for (uint8_t r = 0; r < g_recent_n; ++r) {
            if (g_recent_cores[r] == j) { sc -= is_qa_pack ? 20 : 80; break; }
        }
        topk_push(j, sc);
    }

    if (is_qa_pack && !is_greet && n_kw > 0 && max_hits == 0 && unk_boost < 260) {
        unk_boost = 260;
    }

    /* Second score unknown-fallback cores with final unk_boost. */
    for (uint16_t j = 0; j < g_hdr.n_core; ++j) {
        if (!chain_u8(off_is_unk + j)) continue;
        int8_t tr = (int8_t)chain_u8(m01_row + j);
        if (tr == (int8_t)-128) continue;
        if (chain_u8(off_has_topic + j) && !has_topic) continue;

        const int8_t *w = (const int8_t *)chain_ptr(off_ec + (uint32_t)j * H, H, row_scratch);
        int24_t s = (int24_t)chain_i32(off_bc + (uint32_t)j * 4u);
        for (uint8_t d = 0; d < H; ++d) s += (int24_t)w[d] * (int24_t)comp_u1[d];
        int24_t sc = (int24_t)(((int32_t)s * (int32_t)g_hdr.m_c) >> 10);
        sc += (int24_t)tr * 4 + unk_boost;
        topk_push(j, sc);
    }
    uint16_t cid = topk_sample(is_qa_pack ? 10 : 36);

    g_last_oid = oid;
    g_last_cid = cid;
    memcpy(g_last_u0, comp_u0, H);
    g_has_last = true;

    if (!chain_u8(off_is_unk + cid)) {
        if (g_recent_n < 6) g_recent_cores[g_recent_n++] = cid;
        else {
            memmove(g_recent_cores, g_recent_cores + 1, 5 * sizeof g_recent_cores[0]);
            g_recent_cores[5] = cid;
        }
    }

    /* 3. Autoregressive weight modulation conditioned on sampled Core */
    const int8_t *t12 = (const int8_t *)chain_ptr(off_t12 + (uint32_t)cid * H, H, row_scratch);
    for (uint8_t d = 0; d < H; ++d) {
        int32_t v = ((int32_t)comp_u1[d] * (64 + (int32_t)t12[d])) >> 6;
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        comp_u2[d] = (int8_t)v;
    }

    uint32_t m12_row = off_m12 + (uint32_t)cid * g_hdr.n_close;
    topk_reset();
    for (uint16_t k = 0; k < g_hdr.n_close; ++k) {
        int8_t tr = (int8_t)chain_u8(m12_row + k);
        if (tr == (int8_t)-128) continue;
        const int8_t *w = (const int8_t *)chain_ptr(off_ez + (uint32_t)k * H, H, row_scratch);
        int24_t s = (int24_t)chain_i32(off_bz + (uint32_t)k * 4u);
        for (uint8_t d = 0; d < H; ++d) s += (int24_t)w[d] * (int24_t)comp_u2[d];
        int24_t sc = (int24_t)(((int32_t)s * (int32_t)g_hdr.m_z) >> 10);
        sc += (int24_t)tr * 4;
        topk_push(k, sc);
    }
    uint16_t zid = topk_sample(36);

    /* 4. Assemble Opener + Core (with optional {TOPIC}) + Closer */
    char p0[96], p1[240], p2[96];
    read_pool_str(off_open_offs, oid, p0, sizeof p0);
    read_pool_str(off_core_offs, cid, p1, sizeof p1);
    read_pool_str(off_close_offs, zid, p2, sizeof p2);

    size_t pos = 0;
    if (p0[0] && pos + 1 < cap) {
        size_t l = strlen(p0);
        if (l >= cap - pos) l = cap - pos - 1;
        memcpy(out + pos, p0, l);
        pos += l;
    }
    if (p1[0] && pos + 1 < cap) {
        if (pos > 0 && pos + 1 < cap) out[pos++] = ' ';
        const char *ph = (has_topic && chain_u8(off_has_topic + cid)) ? strstr(p1, "{TOPIC}") : NULL;
        if (ph) {
            size_t pre = (size_t)(ph - p1);
            size_t tl = strlen(topic);
            const char *post = ph + 7;
            size_t postl = strlen(post);
            if (pre >= cap - pos) pre = cap - pos - 1;
            memcpy(out + pos, p1, pre); pos += pre;
            if (tl >= cap - pos) tl = cap - pos - 1;
            memcpy(out + pos, topic, tl); pos += tl;
            if (postl >= cap - pos) postl = cap - pos - 1;
            memcpy(out + pos, post, postl); pos += postl;
        } else {
            size_t l = strlen(p1);
            if (l >= cap - pos) l = cap - pos - 1;
            memcpy(out + pos, p1, l);
            pos += l;
        }
    }
    if (p2[0] && pos + 1 < cap) {
        if (pos > 0 && pos + 1 < cap) out[pos++] = ' ';
        size_t l = strlen(p2);
        if (l >= cap - pos) l = cap - pos - 1;
        memcpy(out + pos, p2, l);
        pos += l;
    }
    out[pos] = '\0';
}

#include "train.h"

/* ------------------------------------------------------------------------- */
/* Public LibLoad API                                                        */
/* ------------------------------------------------------------------------- */

static uint8_t count_chain_parts(const char *head_name, uint16_t *n_cores_out,
                                   char title_out[24], char desc_out[40], uint8_t *flags_out) {
    char cur[9];
    uint8_t k = 0;
    while (head_name[k] && k < 8) { cur[k] = head_name[k]; ++k; }
    cur[k] = '\0';

    uint8_t parts = 0;
    while (cur[0] && parts < LAIP_MAX_CHAIN) {
        uint8_t h = ti_Open(cur, "r");
        if (!h) return 0;
        uint16_t fsz = ti_GetSize(h);
        const uint8_t *raw = (const uint8_t *)ti_GetDataPtr(h);
        if (!valid_link(raw, fsz, parts == 0 ? LAIP_KIND_HEAD : LAIP_KIND_PART, parts)) {
            ti_Close(h);
            return 0;
        }
        const laip_link_hdr_t *lh = (const laip_link_hdr_t *)raw;
        if (parts == 0) {
            if (lh->part_bytes < (lh->version >= LAIP_VER_5 ? 72 : sizeof(laip_pack_hdr_t))) { ti_Close(h); return 0; }
            const laip_pack_hdr_t *ph = (const laip_pack_hdr_t *)(raw + sizeof(laip_link_hdr_t));
            if (n_cores_out) *n_cores_out = ph->n_core;
            if (title_out) { memcpy(title_out, ph->title, 24); title_out[23] = '\0'; }
            if (desc_out)  { memcpy(desc_out, ph->desc, 40);  desc_out[39]  = '\0'; }
            if (flags_out) *flags_out = lh->flags;
        }
        char nxt[9];
        memcpy(nxt, lh->next_name, 9);
        nxt[8] = '\0';
        bool tiered = lh->version == LAIP_VER_8;
        ti_Close(h);
        ++parts;
        if (parts == 1 && tiered) {
            level_t item;
            if (!level_load(head_name, 0, 0, &item)) return 0;
            uint32_t family = item.family;
            if (desc_out) strcpy(desc_out, "Installed levels: 1");
            for (uint8_t i = 1; i < 3; ++i) {
                if (level_load(head_name, i, family, &item)) {
                    ++parts;
                    if (desc_out) strcat(desc_out, i == 1 ? ", 2" : ", 3");
                    if (n_cores_out) *n_cores_out += item.count;
                }
            }
            return parts;
        }
        memcpy(cur, nxt, 9);
    }
    return (cur[0] == '\0') ? parts : 0;
}

uint8_t ai_ScanPacks(ai_pack_info_t *out, uint8_t max_packs) {
    if (g_busy) return 0;
    if (!out || max_packs == 0) return 0;

    static const char det[] = { LAIP_MAGIC_0, LAIP_MAGIC_1, LAIP_MAGIC_2, LAIP_MAGIC_3, '\0' };
    void *vat = NULL;
    char *vname;
    uint8_t found = 0;

    while (found < max_packs && (vname = ti_Detect(&vat, det)) != NULL) {
        uint8_t h = ti_Open(vname, "r");
        if (!h) continue;
        uint16_t fsz = ti_GetSize(h);
        const uint8_t *raw = (const uint8_t *)ti_GetDataPtr(h);
        bool is_head = valid_link(raw, fsz, LAIP_KIND_HEAD, 0);
        ti_Close(h);
        if (!is_head) continue;

        ai_pack_info_t info;
        memset(&info, 0, sizeof info);
        uint8_t k = 0;
        while (vname[k] && k < 8) { info.name[k] = vname[k]; ++k; }
        info.name[k] = '\0';

        uint8_t np = count_chain_parts(info.name, &info.n_cores, info.title, info.desc, &info.flags);
        if (np == 0) continue;
        info.n_parts = np;
        out[found++] = info;
    }
    return found;
}

static bool read_save_file(const char *name, aice_save_t *sv) {
    uint8_t rh = ti_Open(name, "r");
    if (!rh) return false;
    uint16_t fsz = ti_GetSize(rh);
    size_t r = (fsz == sizeof *sv) ? ti_Read(sv, sizeof *sv, 1, rh) : 0;
    ti_Close(rh);
    if (r != 1 || sv->magic[0] != SAVE_MAGIC_0 || sv->magic[1] != SAVE_MAGIC_1 ||
        sv->magic[2] != SAVE_MAGIC_2 || sv->magic[3] != SAVE_MAGIC_3 ||
        (sv->ver != SAVE_VER && sv->ver != 8u)) {
        return false;
    }
    sv->pack_name[8] = '\0';
    return true;
}

static uint8_t write_save_file(const char *name) {
    uint8_t rh = ti_Open(name, "r");
    if (rh) {
        uint16_t fsz = ti_GetSize(rh);
        aice_save_t hdr;
        bool ok = (fsz == sizeof hdr && ti_Read(&hdr, sizeof hdr, 1, rh) == 1 &&
                   hdr.magic[0] == SAVE_MAGIC_0 && hdr.magic[1] == SAVE_MAGIC_1 &&
                   hdr.magic[2] == SAVE_MAGIC_2 && hdr.magic[3] == SAVE_MAGIC_3 &&
                   (hdr.ver == 4u || hdr.ver == SAVE_VER || hdr.ver == 8u));
        ti_Close(rh);
        if (!ok) return AI_ERR_STORAGE;
    }

    uint8_t wh = ti_Open(name, "w");
    if (!wh) return AI_ERR_STORAGE;
    aice_save_t sv;
    memset(&sv, 0, sizeof sv);
    sv.magic[0] = SAVE_MAGIC_0; sv.magic[1] = SAVE_MAGIC_1;
    sv.magic[2] = SAVE_MAGIC_2; sv.magic[3] = SAVE_MAGIC_3;
    sv.ver = pack_version == LAIP_VER_8 ? 8u : SAVE_VER;
    memcpy(sv.pack_name, g_head_name, 9);
    sv.turn_counter = g_turn;
    sv.recent_n = g_recent_n;
    memcpy(sv.recent_cores, g_recent_cores, sizeof g_recent_cores);
    if (sv.ver == 8u) sv.subject_family = history_family;
    else memcpy(sv.pref_bias, g_pref_bias, sizeof g_pref_bias);
    sv.liked_n = (g_liked_n <= PREF_CAP) ? g_liked_n : PREF_CAP;
    sv.disliked_n = (g_disliked_n <= PREF_CAP) ? g_disliked_n : PREF_CAP;
    memcpy(sv.liked_cores, g_liked_cores, sizeof g_liked_cores);
    memcpy(sv.disliked_cores, g_disliked_cores, sizeof g_disliked_cores);
    size_t w = ti_Write(&sv, sizeof sv, 1, wh);
    ti_Close(wh);
    if (w == 1) {
        g_pref_dirty = false;
        return AI_OK;
    }
    return AI_ERR_STORAGE;
}

static void apply_saved_prefs(const aice_save_t *sv) {
    if (sv->ver == 8u) return;
    memcpy(g_pref_bias, sv->pref_bias, sizeof g_pref_bias);
    g_liked_n = (sv->liked_n <= PREF_CAP) ? sv->liked_n : PREF_CAP;
    g_disliked_n = (sv->disliked_n <= PREF_CAP) ? sv->disliked_n : PREF_CAP;
    memcpy(g_liked_cores, sv->liked_cores, sizeof g_liked_cores);
    memcpy(g_disliked_cores, sv->disliked_cores, sizeof g_disliked_cores);
    g_pref_dirty = false;
}

uint8_t ai_Init(const ai_options_t *options) {
    if (g_busy) return AI_ERR_BUSY;
    g_open = false;

    const char *req_pack = NULL;
    uint8_t mode = AI_MODE_CHAT;
    uint8_t reasoning = AI_REASONING_NORMAL;
    uint24_t seed = 0;

    if (options) {
        if (options->size < 12) return AI_ERR_ARGUMENT;
        mode = options->mode;
        req_pack = options->pack;
        reasoning = options->reasoning;
        if (options->size >= sizeof(ai_options_t)) seed = options->seed;
    }
    if (mode != AI_MODE_CHAT) return AI_ERR_MODE;
    if (reasoning != AI_REASONING_MINIMAL && reasoning != AI_REASONING_NORMAL) return AI_ERR_MODE;

    char chosen[9];
    chosen[0] = '\0';
    if (req_pack && req_pack[0]) {
        uint8_t k = 0;
        while (req_pack[k] && k < 8) { chosen[k] = req_pack[k]; ++k; }
        chosen[k] = '\0';
    } else {
        ai_pack_info_t first;
        if (ai_ScanPacks(&first, 1) > 0) {
            memcpy(chosen, first.name, 9);
        } else {
            return AI_ERR_NO_LANGUAGE;
        }
    }

    if (!resolve_chain(chosen)) return AI_ERR_PACK;
    if (!compute_offsets()) return AI_ERR_MODEL;

    memcpy(g_head_name, chosen, 9);
    previous_fact = NO_FACT;
    forget_topic();
    lesson_offset = 0;
    g_turn = 0;
    last_equation[0] = 0;
    g_recent_n = 0;
    g_directions[0] = '\0';
    reset_pref_memory();
    aice_save_t saved_prefs;
    if (read_save_file(DEFAULT_SAVE_NAME, &saved_prefs) &&
        strcmp(saved_prefs.pack_name, chosen) == 0) {
        apply_saved_prefs(&saved_prefs);
    }
    g_prng = seed ? ((uint32_t)seed ^ 0xA1CE8401UL) : 0x5A17C3E1UL;
    g_open = true;
    return AI_OK;
}

uint8_t ai_SetDirections(const char *directions) {
    if (g_busy) return AI_ERR_BUSY;
    if (!g_open) return AI_ERR_NOT_INITIALIZED;
    if (!directions) {
        g_directions[0] = '\0';
        return AI_OK;
    }
    size_t l = strlen(directions);
    if (l >= sizeof g_directions) l = sizeof g_directions - 1;
    memcpy(g_directions, directions, l);
    g_directions[l] = '\0';
    return AI_OK;
}

uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user) {
    if (g_busy) return AI_ERR_BUSY;
    if (!g_open) return AI_ERR_NOT_INITIALIZED;
    if (!input || !output || output_size == 0) return AI_ERR_ARGUMENT;

    g_busy = true;
    output[0] = '\0';

    /* Re-resolve Flash/RAM pointers in case caller saved/created variables */
    if (!resolve_chain(g_head_name)) {
        g_busy = false;
        return AI_ERR_PACK;
    }

    if (callback) {
        ai_progress_t p = { sizeof p, AI_STATUS_INPUT, 1, 1, 0, 0, output, 0 };
        if (callback(&p, user) != 0) {
            g_busy = false;
            return AI_ERR_CANCELLED;
        }
    }

    g_reply_scratch[0] = '\0';
    size_t mlen = 0;
    prompt_hint = score_triggers(input);
    if (pack_version == LAIP_VER_8 || (g_pack_flags & LAIP_FLAG_MATH)) {
        mlen = aice_match_math(input, g_reply_scratch, sizeof g_reply_scratch, g_turn, pack_version == LAIP_VER_4, prompt_hint);
    }
    if (pack_version == LAIP_VER_8) {
        if (mlen && strchr(input,'=') && strlen(input)<sizeof last_equation) {
            strcpy(last_equation,input);
            last_math_hint = prompt_hint;
        } else if (!mlen && last_equation[0] &&
                   (frame_action == ACT_EXPLAIN || frame_action == ACT_WHY) &&
                   (!frame_topic[0] || str_eq(frame_topic,"it") || str_eq(frame_topic,"that"))) {
            last_math_hint.explain = true;
            mlen = aice_match_math(last_equation,g_reply_scratch,sizeof g_reply_scratch,
                                   g_turn,false,last_math_hint);
        } else last_equation[0] = 0;
    }
    if (mlen) previous_fact = NO_FACT;
    if (mlen == 0) {
        if (pack_version >= LAIP_VER_5) {
            if (!(pack_version == LAIP_VER_8 ? session_reply(input) : knowledge_reply(input))) {
                g_busy = false;
                return AI_ERR_MODEL;
            }
        }
#ifndef AICE_INDEXED_ONLY
        else matrix_compose(input, g_reply_scratch, sizeof g_reply_scratch);
#endif
    }
    ++g_turn;

    size_t rlen = strlen(g_reply_scratch);
    if (rlen >= output_size) rlen = output_size - 1;
    memcpy(output, g_reply_scratch, rlen);
    output[rlen] = '\0';

    if (callback) {
        ai_progress_t p = {
            sizeof p, AI_STATUS_REPLY, 1, 1, 1, rlen, output, (uint8_t)(rlen > 255 ? 255 : rlen)
        };
        if (callback(&p, user) != 0) {
            g_busy = false;
            return AI_ERR_CANCELLED;
        }
        p.status = AI_STATUS_DONE;
        p.text_len = 0;
        callback(&p, user);
    }

    g_busy = false;
    return AI_OK;
}

uint8_t ai_Forget(void) {
    if (g_busy) return AI_ERR_BUSY;
    if (!g_open) return AI_ERR_NOT_INITIALIZED;
    last_equation[0] = 0;
    g_recent_n = 0;
    forget_topic();
    lesson_offset = 0;
    previous_fact = NO_FACT;
    g_turn = 0;
    reset_pref_memory();
    return AI_OK;
}

uint8_t ai_Close(void) {
    if (g_busy) return AI_ERR_BUSY;
    if (g_open && g_pref_dirty && g_head_name[0]) {
        write_save_file(DEFAULT_SAVE_NAME);
    }
    g_open = false;
    g_n_segs = 0;
    g_head_name[0] = '\0';
    reset_pref_memory();
    return AI_OK;
}

static bool valid_var_name(const char *s) {
    if (!s || !s[0]) return false;
    if (!((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z'))) return false;
    size_t n = 0;
    while (s[n]) {
        char c = s[n];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))) return false;
        if (++n > 8) return false;
    }
    return true;
}

uint8_t ai_SaveContext(const char *name) {
    if (g_busy) return AI_ERR_BUSY;
    if (!g_open) return AI_ERR_NOT_INITIALIZED;
    if (!valid_var_name(name)) return AI_ERR_ARGUMENT;
    return write_save_file(name);
}

uint8_t ai_LoadContext(const char *name) {
    if (g_busy) return AI_ERR_BUSY;
    if (!g_open) return AI_ERR_NOT_INITIALIZED;
    if (!valid_var_name(name)) return AI_ERR_ARGUMENT;

    aice_save_t sv;
    if (!read_save_file(name, &sv)) return AI_ERR_STORAGE;

    if (pack_version == LAIP_VER_8 || strcmp(sv.pack_name, g_head_name) != 0) {
        if (!valid_var_name(sv.pack_name)) return AI_ERR_STORAGE;
        if (!str_eq(sv.pack_name,TRAIN_GENERAL) &&
            count_chain_parts(sv.pack_name, NULL, NULL, NULL, NULL) == 0) {
            return AI_ERR_PACK;
        }
        if (!resolve_chain(sv.pack_name) || !compute_offsets()) {
            g_open = false;
            g_n_segs = 0;
            g_head_name[0] = '\0';
            return AI_ERR_MODEL;
        }
        memcpy(g_head_name, sv.pack_name, 9);
    }
    previous_fact = NO_FACT;
    forget_topic();
    lesson_offset = 0;
    last_equation[0] = 0;
    g_turn = sv.turn_counter;
    g_recent_n = (sv.recent_n <= 6) ? sv.recent_n : 6;
    memcpy(g_recent_cores, sv.recent_cores, sizeof g_recent_cores);
    if (pack_version == LAIP_VER_8) {
        history_family = sv.ver == 8u ? sv.subject_family : 0;
        restore_topic();
    } else if (sv.ver == 8u) g_recent_n = 0;
    apply_saved_prefs(&sv);
    g_has_last = false;
    return AI_OK;
}

uint8_t ai_Train(const char *statement, const char *context, const char *pack) {
    if (g_busy) return AI_ERR_BUSY;
    if (!statement) return AI_ERR_ARGUMENT;
    while (*statement == ' ') ++statement;
    size_t n = strlen(statement);
    char name[9];
    if (!n || !train_name(pack,name)) return AI_ERR_ARGUMENT;
    if (n > TRAIN_TEXT) return AI_ERR_CAPACITY;

    /* Word rarity and synonyms come from the subject being taught. */
    char head[9];
    strcpy(head,name);
    if (str_eq(name,TRAIN_GENERAL)) {
        if (g_open) strcpy(head,g_head_name);
    } else {
        head[strlen(head)-1] = '1';
    }
    uint8_t rc = AI_ERR_PACK;
    if (valid_var_name(name) && (resolve_chain(head) || (pack && resolve_chain(pack)))) {
        uint8_t *entry = (uint8_t *)evidence;  /* free between requests */
        memset(entry,0,TRAIN_ROW);
        entry[0] = n;
        memcpy(entry+TRAIN_ROW,statement,n+1);
        uint8_t cues = read_query(statement,true);
        /* "It is in room 4": the chat's topic is the missing subject. */
        if (g_open && (cues&CUE_REFERENCE))
            for (uint8_t k=0; k<topic_count && query_count<MAX_QUERY; ++k)
                strcpy(query_word[query_count++],topic_word[k]);
        if (!query_count) rc = AI_ERR_ARGUMENT;
        else {
            study(entry+1,255);
            study_chat(entry+1,context);
            rc = store_lesson(name,entry);
        }
    }
    /* Writing can move variables that are in RAM. */
    lesson_offset = 0;
    if (g_open && !resolve_chain(g_head_name)) g_open = false;
    return rc;
}
