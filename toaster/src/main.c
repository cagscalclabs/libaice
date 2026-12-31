/* TOASTER.8xp — Standalone zx0-compressed, archived offline sarcastic AI
 * for the TI-84 Plus CE (Matt Smith 11th Doctor vibes).
 *
 * Zero external AppVars, zero LibLoad, zero clibs dependencies.
 * Embeds:
 *   1. <5 ms Sarcastic Symbolic Math Router (toaster/src/snark_math.c)
 *   2. Colab-trained Int8 Compositional Weights Matrix (toaster/src/toaster_matrix.h):
 *        - 512-dim signed n-gram + structural cue featurizer
 *        - Residual Int8 MLP encoder (512 -> 64 -> 64)
 *        - Honest-unknown trivia gate (prevents prompt drift on unanswerables!)
 *        - Phrase projection matrices (E_open, E_core, E_close) + pairwise
 *          assembly compatibility weight matrices (M_01, M_12)
 *
 * Preserves 0xE30800..0xE30BFF (Cesium shell safe) and cleanly restores 16bpp LCD.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/lcd.h>
#include <sys/timers.h>
#include <tice.h>
#include "font5x7.h"
#include "toaster_matrix.h"

extern size_t toaster_match_math(const char *prompt, char *out, size_t cap, uint8_t turn);

/* PL111 8bpp BGR1555 palette (TI-OS keeps BGR=1: bits 14..10=B, 9..5=G, 4..0=R) */
#define BGR1555(r, g, b) ((uint16_t)((((b) & 31u) << 10) | (((g) & 31u) << 5) | ((r) & 31u)))

enum {
    COL_BG     = 0,  /* crisp off-white */
    COL_HDR_BG = 1,  /* TARDIS blue */
    COL_HDR_FG = 2,  /* white */
    COL_FTR_BG = 3,  /* dark charcoal */
    COL_FTR_FG = 4,  /* white */
    COL_USER   = 5,  /* burnt-toast amber */
    COL_AI     = 6,  /* deep ink */
    COL_SYS    = 7,  /* slate gray */
    COL_INPUT  = 8,  /* light gray */
    COL_BORDER = 9,  /* medium border gray */
    COL_BADGE  = 10, /* bow-tie crimson */
};

static const uint16_t PALETTE_11[11] = {
    BGR1555(31, 31, 30), /* 0  COL_BG     */
    BGR1555( 2,  6, 17), /* 1  COL_HDR_BG */
    BGR1555(31, 31, 31), /* 2  COL_HDR_FG */
    BGR1555( 5,  6,  9), /* 3  COL_FTR_BG */
    BGR1555(31, 31, 31), /* 4  COL_FTR_FG */
    BGR1555(21,  9,  2), /* 5  COL_USER   */
    BGR1555( 3,  3,  5), /* 6  COL_AI     */
    BGR1555(13, 14, 16), /* 7  COL_SYS    */
    BGR1555(28, 28, 29), /* 8  COL_INPUT  */
    BGR1555(19, 20, 22), /* 9  COL_BORDER */
    BGR1555(22,  4,  5), /* 10 COL_BADGE  */
};

#define HDR_H      18
#define CHAT_TOP   21
#define CHAT_ROWS  15
#define LINE_H     11
#define CHAR_W      6
#define MAX_CHARS  50
#define MAX_LINES  80
#define INPUT_Y   192
#define INPUT_H    26
#define FTR_Y     220
#define INPUT_MAX 120

enum { ROLE_SYS = 0, ROLE_USER = 1, ROLE_AI = 2 };
enum { MODE_LOWER = 0, MODE_UPPER = 1, MODE_NUM = 2 };

static uint8_t *const FB = (uint8_t *)0xD40000u;

static char chat_lines[MAX_LINES][MAX_CHARS + 1];
static uint8_t chat_roles[MAX_LINES];
static uint8_t line_count = 0;
static uint8_t scroll_top = 0;

static char input_buf[INPUT_MAX + 1];
static uint8_t input_len = 0;
static uint8_t key_mode = MODE_LOWER;
static bool second_shift = false;
static uint8_t turn_counter = 0;
static uint32_t prng_state = 0x5A17C3E1UL;
static uint8_t recent_cores[6];
static uint8_t recent_n = 0;
static char reply_buf[360];

/* ------------------------------------------------------------------------- */
/* Fast 8bpp VRAM drawing                                                    */
/* ------------------------------------------------------------------------- */

static void fill_rect(uint16_t x, uint8_t y, uint16_t w, uint8_t h, uint8_t col) {
    if (!w || !h) return;
    uint8_t *p = FB + (uint24_t)y * LCD_WIDTH + x;
    if (w == LCD_WIDTH) { memset(p, col, (size_t)LCD_WIDTH * h); return; }
    for (uint8_t r = 0; r < h; ++r) { memset(p, col, w); p += LCD_WIDTH; }
}

static void draw_char(char ch, uint16_t x, uint8_t y, uint8_t fg, uint8_t bg) {
    if (x + CHAR_W > LCD_WIDTH || y + 8 > LCD_HEIGHT) return;
    uint8_t idx = (ch >= 32 && ch <= 126) ? (uint8_t)(ch - 32) : 0u;
    const uint8_t *g = FONT5X7[idx];
    uint8_t *b = FB + (uint24_t)y * LCD_WIDTH + x;
    for (uint8_t r = 0; r < 7; ++r) {
        uint8_t m = (uint8_t)(1u << r);
        b[0] = (g[0] & m) ? fg : bg;
        b[1] = (g[1] & m) ? fg : bg;
        b[2] = (g[2] & m) ? fg : bg;
        b[3] = (g[3] & m) ? fg : bg;
        b[4] = (g[4] & m) ? fg : bg;
        b[5] = bg;
        b += LCD_WIDTH;
    }
    memset(b, bg, 6);
}

static void draw_text(const char *s, uint16_t x, uint8_t y, uint8_t fg, uint8_t bg) {
    while (*s && x + CHAR_W <= LCD_WIDTH) {
        draw_char(*s++, x, y, fg, bg);
        x = (uint16_t)(x + CHAR_W);
    }
}

static uint8_t role_col(uint8_t r) {
    return (r == ROLE_USER) ? COL_USER : (r == ROLE_AI) ? COL_AI : COL_SYS;
}

static void snap_bottom(void) {
    scroll_top = (line_count > CHAT_ROWS) ? (uint8_t)(line_count - CHAT_ROWS) : 0;
}

static void push_line(uint8_t role, const char *s, uint8_t len) {
    if (line_count >= MAX_LINES) {
        memmove(chat_lines[0], chat_lines[1], (MAX_LINES - 1) * (MAX_CHARS + 1));
        memmove(&chat_roles[0], &chat_roles[1], MAX_LINES - 1);
        line_count = MAX_LINES - 1;
    }
    if (len > MAX_CHARS) len = MAX_CHARS;
    memcpy(chat_lines[line_count], s, len);
    chat_lines[line_count][len] = '\0';
    chat_roles[line_count] = role;
    ++line_count;
    snap_bottom();
}

static void append_wrapped(uint8_t role, const char *prefix, const char *text) {
    char line[MAX_CHARS + 1];
    uint8_t pos = 0;
    line[0] = '\0';
    if (prefix && *prefix) {
        pos = (uint8_t)strlen(prefix);
        if (pos > MAX_CHARS) pos = MAX_CHARS;
        memcpy(line, prefix, pos);
        line[pos] = '\0';
    }
    const char *p = text;
    while (*p) {
        while (*p == ' ' && pos == 0) ++p;
        if (!*p) break;
        const char *w = p;
        while (*p && *p != ' ') ++p;
        uint8_t wl = (uint8_t)(p - w);
        uint8_t sp = (pos > 0 && line[pos - 1] != ' ') ? 1 : 0;
        if (pos + sp + wl <= MAX_CHARS) {
            if (sp) line[pos++] = ' ';
            memcpy(line + pos, w, wl);
            pos = (uint8_t)(pos + wl);
            line[pos] = '\0';
            if (*p == ' ') ++p;
            continue;
        }
        if (pos > 0) { push_line(role, line, pos); pos = 0; line[0] = '\0'; }
        while (wl > 0) {
            uint8_t ch = (wl > MAX_CHARS) ? MAX_CHARS : wl;
            if (ch == wl) { memcpy(line, w, ch); pos = ch; line[pos] = '\0'; break; }
            push_line(role, w, ch);
            w += ch; wl = (uint8_t)(wl - ch);
        }
        if (*p == ' ') ++p;
    }
    if (pos > 0) push_line(role, line, pos);
}

static void draw_header(void) {
    fill_rect(0, 0, LCD_WIDTH, HDR_H, COL_HDR_BG);
    draw_text("GERONIMO // 11th-Doc AI", 6, 5, COL_HDR_FG, COL_HDR_BG);
    const char *tag = "[BowTie]";
    uint16_t tw = (uint16_t)(strlen(tag) * CHAR_W);
    fill_rect((uint16_t)(LCD_WIDTH - tw - 10), 2, (uint16_t)(tw + 6), 14, COL_BADGE);
    draw_text(tag, (uint16_t)(LCD_WIDTH - tw - 7), 5, COL_HDR_FG, COL_BADGE);
}

static void draw_chat(void) {
    fill_rect(0, HDR_H, LCD_WIDTH, CHAT_TOP - HDR_H, COL_BG);
    for (uint8_t r = 0; r < CHAT_ROWS; ++r) {
        uint8_t y = (uint8_t)(CHAT_TOP + r * LINE_H);
        fill_rect(0, y, LCD_WIDTH, LINE_H, COL_BG);
        uint8_t idx = (uint8_t)(scroll_top + r);
        if (idx < line_count) {
            draw_text(chat_lines[idx], 6, (uint8_t)(y + 1), role_col(chat_roles[idx]), COL_BG);
        }
    }
    uint8_t by = (uint8_t)(CHAT_TOP + CHAT_ROWS * LINE_H);
    if (by < INPUT_Y) fill_rect(0, by, LCD_WIDTH, (uint8_t)(INPUT_Y - by), COL_BG);
}

static void draw_input(void) {
    fill_rect(0, INPUT_Y, LCD_WIDTH, INPUT_H, COL_INPUT);
    fill_rect(0, INPUT_Y, LCD_WIDTH, 1, COL_BORDER);
    const char *mt = second_shift ? "2ND" :
                     (key_mode == MODE_LOWER ? "abc" :
                      key_mode == MODE_UPPER ? "ABC" : "123");
    uint8_t mbg = second_shift ? COL_BADGE : COL_HDR_BG;
    fill_rect(4, INPUT_Y + 5, 24, 15, mbg);
    draw_text(mt, 7, INPUT_Y + 9, COL_HDR_FG, mbg);
    uint8_t mv = 44;
    const char *vis = (input_len > mv) ? (input_buf + (input_len - mv)) : input_buf;
    char disp[50];
    snprintf(disp, sizeof disp, "%s_", vis);
    draw_text(disp, 34, INPUT_Y + 9, COL_AI, COL_INPUT);
}

static void draw_footer(void) {
    fill_rect(0, FTR_Y, LCD_WIDTH, LCD_HEIGHT - FTR_Y, COL_FTR_BG);
    draw_text("ENTER:Send  TR:Key  GR:New  UP/DN:Scroll  CLR:Exit", 6, FTR_Y + 6, COL_FTR_FG, COL_FTR_BG);
}

static void draw_all(void) {
    draw_header();
    draw_chat();
    draw_input();
    draw_footer();
}

/* ------------------------------------------------------------------------- */
/* Bit-Exact Int8 Compositional Weights-Matrix Engine (matches Colab Python) */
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

static bool word_in_list(const char *w, const char * const *lst) {
    for (uint8_t i = 0; lst[i]; ++i) {
        if (str_eq(w, lst[i])) return true;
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

static void matrix_featurize(const char *text, int8_t feat[TM_D_IN]) {
    int16_t acc[TM_D_IN];
    memset(acc, 0, sizeof acc);

    bool has_q = false, has_ex = false, has_dig = false;
    for (const char *t = text; *t; ++t) {
        if (*t == '?') has_q = true;
        if (*t == '!') has_ex = true;
        if (*t >= '0' && *t <= '9') has_dig = true;
    }

    char words[24][24];
    uint8_t nw = 0;
    const char *p = text;
    while (*p && nw < 24) {
        uint8_t wl = 0;
        while (*p) {
            char c = *p++;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') {
                if (wl < 23) words[nw][wl++] = c;
            } else {
                break;
            }
        }
        if (wl > 0) {
            words[nw][wl] = '\0';
            ++nw;
        }
    }

    bool has_comp = false, has_ins = false, has_triv = false, has_doc = false;
    bool has_wh = false, has_you = false, has_me = false;
    bool has_math = false, has_ai = false, has_time = false;

    for (uint8_t i = 0; i < nw; ++i) {
        const char *w = words[i];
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
        uint16_t idx = (uint16_t)(h % TM_HASH_MOD);
        acc[idx] += (((h >> 8) & 1u) == 0) ? 4 : -4;

        if (wl >= 4) {
            char tg[4];
            tg[0] = '#';
            for (size_t k = 0; k + 2 < wl; ++k) {
                tg[1] = w[k]; tg[2] = w[k + 1]; tg[3] = w[k + 2];
                uint32_t hg = djb2_str(tg, 4);
                uint16_t gidx = (uint16_t)(hg % TM_HASH_MOD);
                acc[gidx] += (((hg >> 8) & 1u) == 0) ? 1 : -1;
            }
        }
        if (i + 1 < nw) {
            char bg[50];
            size_t l2 = strlen(words[i + 1]);
            memcpy(bg, w, wl);
            bg[wl] = '_';
            memcpy(bg + wl + 1, words[i + 1], l2);
            uint32_t hb = djb2_str(bg, wl + 1 + l2);
            uint16_t bidx = (uint16_t)(hb % TM_HASH_MOD);
            acc[bidx] += (((hb >> 8) & 1u) == 0) ? 6 : -6;
        }
    }

    int8_t cues[TM_N_CUE] = {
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
    for (uint8_t k = 0; k < TM_N_CUE; ++k) {
        acc[TM_HASH_MOD + k] = (cues[k] > 0) ? 8 : ((cues[k] < 0) ? -8 : 0);
    }

    for (uint16_t i = 0; i < TM_D_IN; ++i) {
        int16_t v = acc[i];
        if (v > 16) v = 16;
        if (v < -16) v = -16;
        int16_t s = (v >= 0) ? (int16_t)((v * 15 + 1) / 2) : (int16_t)(-(((-v) * 15 + 1) / 2));
        feat[i] = (int8_t)s;
    }
}

static const char * const W_TOPIC_STOP[] = {
    "a","an","the","is","are","was","were","be","do","does","did",
    "can","could","would","should","will","about","of","in","on",
    "to","for","with","tell","me","explain","define","give","and",
    "calculator","geronimo","you","your","youre","u","ur",
    "please","bro","mate","now","this","that","it",
    "re","ve","ll","im","am","have","has","had","been",
    "dont","cant","whats","whos","isnt","arent",NULL
};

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

static uint16_t sample_probs(const int24_t *scores, uint16_t n, int24_t min_p_gap) {
    int24_t best = -8000000;
    uint16_t best_idx = 0;
    for (uint16_t i = 0; i < n; ++i) {
        if (scores[i] > best) {
            best = scores[i];
            best_idx = i;
        }
    }
    if (best <= -100000) return best_idx;

    uint16_t w[TM_N_CORE]; /* TM_N_CORE >= TM_N_OPEN, TM_N_CLOSE */
    uint32_t tot = 0;
    for (uint16_t i = 0; i < n; ++i) {
        int24_t diff = best - scores[i];
        if (diff >= 0 && diff <= min_p_gap) {
            int24_t idx = diff * 2;
            if (idx > 255) idx = 255;
            uint16_t wi = (uint16_t)TM_EXP_LUT[idx];
            w[i] = wi;
            tot += wi;
        } else {
            w[i] = 0;
        }
    }
    if (tot == 0) return best_idx;

    prng_state = prng_state * 1664525UL + 1013904223UL;
    uint32_t r = (prng_state >> 8) % tot;
    uint32_t acc = 0;
    for (uint16_t i = 0; i < n; ++i) {
        acc += w[i];
        if (r < acc) return i;
    }
    return best_idx;
}

static void score_head(const int8_t *wmat, const int24_t *bias, const int8_t *u,
                       uint16_t n, uint16_t mul, int24_t *out) {
    for (uint16_t i = 0; i < n; ++i) {
        const int8_t *w = wmat + (uint24_t)i * TM_H_DIM;
        int24_t s = bias[i];
        for (uint8_t j = 0; j < TM_H_DIM; ++j) s += (int24_t)w[j] * (int24_t)u[j];
        out[i] = (int24_t)(((int32_t)s * (int32_t)mul) >> 10);
    }
}

static void matrix_compose(const char *prompt, char *out, size_t cap, uint8_t seed) {
    int8_t x[TM_D_IN];
    matrix_featurize(prompt, x);

    prng_state ^= (uint32_t)timer_GetSafe(1, TIMER_UP) ^ ((uint32_t)seed * 0x9E3779B1UL);
    prng_state ^= (uint32_t)djb2_str(prompt, strlen(prompt));
    if (prng_state == 0) prng_state = 0xA1CE8401UL;

    int8_t h[TM_H_DIM];
    int8_t h_mod[TM_H_DIM];
    for (uint8_t i = 0; i < TM_H_DIM; ++i) {
        const int8_t *w1 = TM_W1 + (uint24_t)i * TM_D_IN;
        const int8_t *wm = TM_WM + (uint24_t)i * TM_D_IN;
        int24_t s1_w = TM_B1[i];
        int24_t sm_w = TM_BM[i];
        for (uint16_t j = 0; j < TM_D_IN; ++j) {
            int24_t xj = (int24_t)x[j];
            if (xj) {
                s1_w += (int24_t)w1[j] * xj;
                sm_w += (int24_t)wm[j] * xj;
            }
        }
        int24_t v = (int24_t)(((int32_t)s1_w * (int32_t)TM_K1_MUL) >> 9);
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        h[i] = (int8_t)v;

        int24_t mw = (int24_t)(((int32_t)sm_w * (int32_t)TM_KM_MUL) >> 9);
        if (mw < -48) mw = -48;
        if (mw > 48) mw = 48;

        int24_t hm = (v * (64 + mw)) >> 6;
        if (hm < 0) hm = 0;
        if (hm > 191) hm = 191;
        h_mod[i] = (int8_t)hm;
    }

    int8_t u0[TM_H_DIM];
    for (uint8_t i = 0; i < TM_H_DIM; ++i) {
        const int8_t *w = TM_W2 + (uint16_t)i * TM_H_DIM;
        int24_t s = TM_B2[i];
        for (uint8_t j = 0; j < TM_H_DIM; ++j) {
            if (h[j]) s += (int24_t)w[j] * (int24_t)h[j];
        }
        int24_t v = (int24_t)(((int32_t)s * (int32_t)TM_K2_MUL) >> 9) + (int24_t)h_mod[i];
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        u0[i] = (int8_t)v;
    }

    int24_t us = TM_BU;
    for (uint8_t j = 0; j < TM_H_DIM; ++j) us += (int24_t)TM_WU[j] * (int24_t)u0[j];
    int24_t unk_s = (int24_t)(((int32_t)us * (int32_t)TM_M_U) >> 10);

    /* 1. Probabilistic Opener selection */
    int24_t s0[TM_N_OPEN];
    score_head(TM_EO, TM_BO, u0, TM_N_OPEN, TM_M_O, s0);
    uint16_t oid = sample_probs(s0, TM_N_OPEN, 72);

    /* 2. Autoregressive weight modulation conditioned on sampled Opener */
    int8_t u1[TM_H_DIM];
    const int8_t *t01 = TM_T01 + (uint24_t)oid * TM_H_DIM;
    for (uint8_t d = 0; d < TM_H_DIM; ++d) {
        int32_t v = ((int32_t)u0[d] * (64 + (int32_t)t01[d])) >> 6;
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        u1[d] = (int8_t)v;
    }

    char topic[24];
    bool has_topic = extract_topic(prompt, topic, sizeof topic);

    int24_t unk_boost = (unk_s > 0) ? (unk_s * 2 + 128) : 0;
    if (unk_boost > 640) unk_boost = 640;

    int24_t s1[TM_N_CORE];
    score_head(TM_EC, TM_BC, u1, TM_N_CORE, TM_M_C, s1);
    const int8_t *row01 = TM_M01 + (uint24_t)oid * TM_N_CORE;
    for (uint16_t j = 0; j < TM_N_CORE; ++j) {
        int8_t tr = row01[j];
        if (tr == (int8_t)-128 || (TM_HAS_TOPIC_CORE[j] && !has_topic)) {
            s1[j] = -8000000;
            continue;
        }
        s1[j] += (int24_t)tr * 4;
        if (TM_IS_UNK_CORE[j]) s1[j] += unk_boost;
        for (uint8_t r = 0; r < recent_n; ++r) {
            if (recent_cores[r] == (uint8_t)j) s1[j] -= 80;
        }
    }
    uint16_t cid = sample_probs(s1, TM_N_CORE, 68);

    if (recent_n < 6) recent_cores[recent_n++] = (uint8_t)cid;
    else {
        memmove(recent_cores, recent_cores + 1, 5);
        recent_cores[5] = (uint8_t)cid;
    }

    /* 3. Autoregressive weight modulation conditioned on sampled Core */
    int8_t u2[TM_H_DIM];
    const int8_t *t12 = TM_T12 + (uint24_t)cid * TM_H_DIM;
    for (uint8_t d = 0; d < TM_H_DIM; ++d) {
        int32_t v = ((int32_t)u1[d] * (64 + (int32_t)t12[d])) >> 6;
        if (v < 0) v = 0;
        if (v > 127) v = 127;
        u2[d] = (int8_t)v;
    }

    int24_t s2[TM_N_CLOSE];
    score_head(TM_EZ, TM_BZ, u2, TM_N_CLOSE, TM_M_Z, s2);
    const int8_t *row12 = TM_M12 + (uint24_t)cid * TM_N_CLOSE;
    for (uint16_t k = 0; k < TM_N_CLOSE; ++k) {
        int8_t tr = row12[k];
        if (tr == (int8_t)-128) s2[k] = -8000000;
        else s2[k] += (int24_t)tr * 4;
    }
    uint16_t zid = sample_probs(s2, TM_N_CLOSE, 64);

    /* 4. Assemble final probabilistic Matt Smith clap-back! */
    const char *p0 = TM_OPENERS[oid];
    const char *p1 = TM_CORES[cid];
    const char *p2 = TM_CLOSERS[zid];
    char core_buf[220];
    if (TM_HAS_TOPIC_CORE[cid] && has_topic) {
        const char *ph = strstr(p1, "{TOPIC}");
        if (ph) {
            size_t pre = (size_t)(ph - p1);
            if (pre > sizeof(core_buf) - 1) pre = sizeof(core_buf) - 1;
            snprintf(core_buf, sizeof core_buf, "%.*s%s%s", (int)pre, p1, topic, ph + 7);
            p1 = core_buf;
        }
    }
    snprintf(out, cap, "%s%s%s%s%s",
             p0, (p0[0] && p1[0]) ? " " : "", p1,
             ((p0[0] || p1[0]) && p2[0]) ? " " : "", p2);
}

/* ------------------------------------------------------------------------- */
/* Keyboard + Main Loop                                                      */
/* ------------------------------------------------------------------------- */

static char decode_key(uint8_t k) {
    if (second_shift) {
        second_shift = false;
        switch (k) {
            case sk_0: return '0'; case sk_1: return '1'; case sk_2: return '2';
            case sk_3: return '3'; case sk_4: return '4'; case sk_5: return '5';
            case sk_6: return '6'; case sk_7: return '7'; case sk_8: return '8';
            case sk_9: return '9'; case sk_Add: return '+'; case sk_Sub: return '-';
            case sk_Mul: return '*'; case sk_Div: return '/'; case sk_Power: return '^';
            case sk_LParen: return '('; case sk_RParen: return ')'; case sk_Comma: return ',';
            case sk_DecPnt: return ':'; case sk_Chs: return '!'; case sk_Store: return '=';
            case sk_Math: return '\''; case sk_Apps: return '?';
            default: return 0;
        }
    }
    if (key_mode == MODE_NUM) {
        switch (k) {
            case sk_0: return '0'; case sk_1: return '1'; case sk_2: return '2';
            case sk_3: return '3'; case sk_4: return '4'; case sk_5: return '5';
            case sk_6: return '6'; case sk_7: return '7'; case sk_8: return '8';
            case sk_9: return '9'; case sk_Add: return '+'; case sk_Sub: return '-';
            case sk_Mul: return '*'; case sk_Div: return '/'; case sk_Power: return '^';
            case sk_DecPnt: return '.'; case sk_Comma: return ','; case sk_LParen: return '(';
            case sk_RParen: return ')'; case sk_Chs: return '-'; case sk_Store: return '=';
            case sk_GraphVar: return 'x'; case sk_Math: return '='; case sk_Recip: return '?';
            case sk_Square: return '!'; case sk_Sin: return ' ';
            default: return 0;
        }
    }
    char c = 0;
    switch (k) {
        case sk_Math: c = 'a'; break;   case sk_Apps: c = 'b'; break;
        case sk_Prgm: c = 'c'; break;   case sk_Recip: c = 'd'; break;
        case sk_Sin: c = 'e'; break;    case sk_Cos: c = 'f'; break;
        case sk_Tan: c = 'g'; break;    case sk_Power: c = 'h'; break;
        case sk_Square: c = 'i'; break; case sk_Comma: c = 'j'; break;
        case sk_LParen: c = 'k'; break; case sk_RParen: c = 'l'; break;
        case sk_Div: c = 'm'; break;    case sk_Log: c = 'n'; break;
        case sk_7: c = 'o'; break;      case sk_8: c = 'p'; break;
        case sk_9: c = 'q'; break;      case sk_Mul: c = 'r'; break;
        case sk_Ln: c = 's'; break;     case sk_4: c = 't'; break;
        case sk_5: c = 'u'; break;      case sk_6: c = 'v'; break;
        case sk_Sub: c = 'w'; break;    case sk_Store: c = 'x'; break;
        case sk_1: c = 'y'; break;      case sk_2: c = 'z'; break;
        case sk_0: return ' ';          case sk_DecPnt: return '.';
        case sk_Chs: return '?';        case sk_Add: return ',';
        case sk_3: return '\'';         case sk_GraphVar: c = 'x'; break;
        case sk_Stat: return '!';       default: return 0;
    }
    if (key_mode == MODE_UPPER && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    return c;
}

static void handle_prompt(void) {
    if (input_len == 0) return;
    char q[INPUT_MAX + 1];
    memcpy(q, input_buf, input_len + 1);
    input_len = 0;
    input_buf[0] = '\0';

    append_wrapped(ROLE_USER, "You: ", q);
    draw_chat();
    draw_input();

    reply_buf[0] = '\0';
    if (toaster_match_math(q, reply_buf, sizeof reply_buf, turn_counter) == 0) {
        matrix_compose(q, reply_buf, sizeof reply_buf, turn_counter);
    }
    ++turn_counter;

    append_wrapped(ROLE_AI, "", reply_buf);
    draw_chat();
    draw_input();
}

int main(void) {
    os_DisableCursor();
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_CPU, TIMER_NOINT, TIMER_UP);
    uint24_t saved_ctrl = lcd_Control;
    memset(FB, COL_BG, (size_t)LCD_WIDTH * LCD_HEIGHT);
    memcpy(lcd_Palette, PALETTE_11, sizeof PALETTE_11);
    lcd_Control = (saved_ctrl & ~(uint24_t)0x0Eu) | 0x06u;

    append_wrapped(ROLE_SYS, "", "Geronimo! 48 MHz of 11th-Doctor snark, zero drift.");
    append_wrapped(ROLE_SYS, "", "Type banter or algebra. Type 'help' anytime.");
    draw_all();

    for (;;) {
        uint8_t k = os_GetCSC();
        if (!k) continue;

        if (k == sk_Clear) {
            if (input_len > 0) {
                input_len = 0; input_buf[0] = '\0'; second_shift = false;
                draw_input();
            } else {
                break;
            }
        } else if (k == sk_Del) {
            if (input_len > 0) { input_buf[--input_len] = '\0'; draw_input(); }
        } else if (k == sk_Enter) {
            handle_prompt();
        } else if (k == sk_2nd) {
            second_shift = !second_shift;
            draw_input();
        } else if (k == sk_Alpha || k == sk_Trace) {
            second_shift = false;
            key_mode = (uint8_t)((key_mode + 1) % 3);
            draw_input();
        } else if (k == sk_Graph) {
            line_count = 0; scroll_top = 0; recent_n = 0;
            append_wrapped(ROLE_SYS, "", "Fresh timeline! Same questionable human.");
            draw_chat();
        } else if (k == sk_Up) {
            if (scroll_top > 0) { --scroll_top; draw_chat(); }
        } else if (k == sk_Down) {
            if (line_count > CHAT_ROWS && scroll_top < line_count - CHAT_ROWS) {
                ++scroll_top; draw_chat();
            }
        } else {
            char c = decode_key(k);
            if (c && input_len < INPUT_MAX) {
                input_buf[input_len++] = c;
                input_buf[input_len] = '\0';
                draw_input();
            }
        }
    }

    timer_Disable(1);
    memset(lcd_Ram, 0xFF, LCD_SIZE);
    lcd_Control = saved_ctrl;
    os_ClrHome();
    os_EnableCursor();
    return 0;
}
