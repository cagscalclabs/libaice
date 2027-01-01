/* AICHAT: Interactive offline AI chat client for the TI-84 Plus CE.
 *
 * Engine revision v8 uses LANG and one level 1 AppVar per subject.
 * LibLoad, FILEIOC and LIBAICE are required. REASON and levels 2 and 3
 * are optional.
 *
 * Controls:
 *   Typing      : Defaults to lowercase alpha (abc). Press ALPHA or TRACE to
 *                 cycle abc / ABC / 123. Press 2ND for one-shot digits & symbols.
 *   ENTER       : Send prompt
 *   DEL         : Backspace
 *   UP / DOWN   : Scroll chat history
 *   Y= or MODE  : Select a subject and reload chat
 *   WINDOW      : Load saved chat (LibAISav)
 *   ZOOM        : Save current chat (LibAISav)
 *   GRAPH       : New chat (ai_Forget)
 *   CLEAR       : Cancel / clear input / exit when input empty
 *   /train FACT : Teach a fact to the subject, or to every chat from General
 */
#include <fileioc.h>
#include "../libaice.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/lcd.h>
#include <sys/power.h>
#include <tice.h>
#include "font5x7.h"

/* 8bpp palette indices */
enum {
    COL_BG     = 0,  /* crisp white */
    COL_HDR_BG = 1,  /* deep navy */
    COL_HDR_FG = 2,  /* white */
    COL_FTR_BG = 3,  /* dark slate */
    COL_FTR_FG = 4,  /* white */
    COL_USER   = 5,  /* royal blue */
    COL_AI     = 6,  /* near black */
    COL_SYS    = 7,  /* muted slate gray */
    COL_ERR    = 8,  /* crimson */
    COL_INPUT  = 9,  /* soft light gray */
    COL_BORDER = 10, /* medium border gray */
    COL_SEL_BG = 11, /* highlight blue */
    COL_SEL_FG = 12, /* white */
    COL_OK     = 13, /* forest green */
};

/* PL111 8bpp BGR1555 palette entry (TI-OS keeps BGR=1: bits 14..10=B, 9..5=G, 4..0=R). */
#define BGR1555(r, g, b) ((uint16_t)((((b) & 31u) << 10) | (((g) & 31u) << 5) | ((r) & 31u)))

static const uint16_t PALETTE_14[14] = {
    BGR1555(31, 31, 31), /* 0  COL_BG     */
    BGR1555( 4,  8, 18), /* 1  COL_HDR_BG */
    BGR1555(31, 31, 31), /* 2  COL_HDR_FG */
    BGR1555( 6,  7, 10), /* 3  COL_FTR_BG */
    BGR1555(31, 31, 31), /* 4  COL_FTR_FG */
    BGR1555( 2,  9, 23), /* 5  COL_USER   */
    BGR1555( 3,  3,  4), /* 6  COL_AI     */
    BGR1555(12, 13, 15), /* 7  COL_SYS    */
    BGR1555(25,  4,  4), /* 8  COL_ERR    */
    BGR1555(28, 28, 29), /* 9  COL_INPUT  */
    BGR1555(19, 20, 22), /* 10 COL_BORDER */
    BGR1555( 5, 14, 26), /* 11 COL_SEL_BG */
    BGR1555(31, 31, 31), /* 12 COL_SEL_FG */
    BGR1555( 3, 18,  7), /* 13 COL_OK     */
};

/* Layout constants (320 x 240 8bpp LCD, 6x8 fixed-width font = 51 chars/line). */
#define HDR_H        18
#define CHAT_TOP     21
#define CHAT_ROWS    15
#define LINE_H       11
#define CHAR_W        6
#define MAX_CHARS    50
#define MAX_LINES    90
#define INPUT_Y     192
#define INPUT_H      26
#define FTR_Y       220
#define SAVE_NAME   "LibAISav"

#define MAX_PACKS    24

static ai_pack_info_t packs[MAX_PACKS + 1]; /* the last entry is General */
static uint8_t num_packs = 0;

enum { ROLE_SYS = 0, ROLE_USER = 1, ROLE_AI = 2, ROLE_ERR = 3 };
enum { MODE_LOWER = 0, MODE_UPPER = 1, MODE_NUM = 2 };

static char reply_buf[AI_OUTPUT_CAPACITY];
static char input_buf[AI_INPUT_MAX + 1];
static uint8_t input_len = 0;
static uint8_t key_mode = MODE_LOWER;
static bool second_shift = false;

static char chat_lines[MAX_LINES][MAX_CHARS + 1];
static uint8_t chat_roles[MAX_LINES];
static uint8_t line_count = 0;
static uint8_t scroll_top = 0;

static uint8_t active_subj = 0;
static bool session_ready = false;
static char status_msg[52] = "";
static uint8_t last_status_kind = 255;

/* ------------------------------------------------------------------------- */
/* 8bpp direct VRAM renderer (0xD40000..0xD52BFF — never touches 0xD52C00+!) */
/* ------------------------------------------------------------------------- */

static uint8_t *const FB = (uint8_t *)0xD40000u;

static void fill_rect(uint16_t x, uint8_t y, uint16_t w, uint8_t h, uint8_t col) {
    if (w == 0 || h == 0) return;
    uint8_t *p = FB + (uint24_t)y * LCD_WIDTH + x;
    if (w == LCD_WIDTH) {
        memset(p, col, (size_t)LCD_WIDTH * h);
        return;
    }
    for (uint8_t row = 0; row < h; ++row) {
        memset(p, col, w);
        p += LCD_WIDTH;
    }
}

static void draw_rect_border(uint16_t x, uint8_t y, uint16_t w, uint8_t h, uint8_t col) {
    fill_rect(x, y, w, 1, col);
    fill_rect(x, (uint8_t)(y + h - 1), w, 1, col);
    fill_rect(x, y, 1, h, col);
    fill_rect((uint16_t)(x + w - 1), y, 1, h, col);
}

static void draw_char(char ch, uint16_t x, uint8_t y, uint8_t fg, uint8_t bg) {
    if (x + CHAR_W > LCD_WIDTH || y + 8 > LCD_HEIGHT) return;
    uint8_t idx = (ch >= 32 && ch <= 126) ? (uint8_t)(ch - 32) : 0u;
    const uint8_t *glyph = FONT5X7[idx];
    uint8_t *base = FB + (uint24_t)y * LCD_WIDTH + x;
    for (uint8_t row = 0; row < 7; ++row) {
        uint8_t mask = (uint8_t)(1u << row);
        base[0] = (glyph[0] & mask) ? fg : bg;
        base[1] = (glyph[1] & mask) ? fg : bg;
        base[2] = (glyph[2] & mask) ? fg : bg;
        base[3] = (glyph[3] & mask) ? fg : bg;
        base[4] = (glyph[4] & mask) ? fg : bg;
        base[5] = bg;
        base += LCD_WIDTH;
    }
    memset(base, bg, 6);
}

static void draw_text(const char *s, uint16_t x, uint8_t y, uint8_t fg, uint8_t bg) {
    while (*s && x + CHAR_W <= LCD_WIDTH) {
        draw_char(*s++, x, y, fg, bg);
        x = (uint16_t)(x + CHAR_W);
    }
}

static uint8_t role_color(uint8_t role) {
    switch (role) {
        case ROLE_USER: return COL_USER;
        case ROLE_AI:   return COL_AI;
        case ROLE_ERR:  return COL_ERR;
        default:        return COL_SYS;
    }
}

/* ------------------------------------------------------------------------- */
/* Chat line buffer + incremental zero-flicker streaming                     */
/* ------------------------------------------------------------------------- */

static void snap_bottom(void) {
    if (line_count > CHAT_ROWS) scroll_top = (uint8_t)(line_count - CHAT_ROWS);
    else scroll_top = 0;
}

static void push_raw_line(uint8_t role, const char *src, uint8_t len) {
    if (line_count >= MAX_LINES) {
        memmove(chat_lines[0], chat_lines[1], (MAX_LINES - 1) * (MAX_CHARS + 1));
        memmove(&chat_roles[0], &chat_roles[1], MAX_LINES - 1);
        line_count = MAX_LINES - 1;
    }
    if (len > MAX_CHARS) len = MAX_CHARS;
    memcpy(chat_lines[line_count], src, len);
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
        uint8_t plen = (uint8_t)strlen(prefix);
        if (plen > MAX_CHARS) plen = MAX_CHARS;
        memcpy(line, prefix, plen);
        pos = plen;
        line[pos] = '\0';
    }

    const char *p = text;
    while (*p) {
        while (*p == ' ' && pos == 0) ++p;
        if (!*p) break;
        const char *w = p;
        while (*p && *p != ' ') ++p;
        uint8_t wlen = (uint8_t)(p - w);
        uint8_t need_sp = (pos > 0 && line[pos - 1] != ' ') ? 1 : 0;

        if (pos + need_sp + wlen <= MAX_CHARS) {
            if (need_sp) line[pos++] = ' ';
            memcpy(line + pos, w, wlen);
            pos = (uint8_t)(pos + wlen);
            line[pos] = '\0';
            if (*p == ' ') ++p;
            continue;
        }
        if (pos > 0) {
            push_raw_line(role, line, pos);
            pos = 0;
            line[0] = '\0';
        }
        while (wlen > 0) {
            uint8_t chunk = (wlen > MAX_CHARS) ? MAX_CHARS : wlen;
            if (chunk == wlen) {
                memcpy(line, w, chunk);
                pos = chunk;
                line[pos] = '\0';
                break;
            }
            push_raw_line(role, w, chunk);
            w += chunk;
            wlen = (uint8_t)(wlen - chunk);
        }
        if (*p == ' ') ++p;
    }
    if (pos > 0) push_raw_line(role, line, pos);
}

static void draw_scrollbar(void) {
    fill_rect(LCD_WIDTH - 4, CHAT_TOP, 4, CHAT_ROWS * LINE_H, COL_BG);
    if (line_count > CHAT_ROWS) {
        uint16_t track_h = CHAT_ROWS * LINE_H;
        uint16_t thumb_h = (uint16_t)((CHAT_ROWS * track_h) / line_count);
        if (thumb_h < 10) thumb_h = 10;
        uint8_t max_s = (uint8_t)(line_count - CHAT_ROWS);
        uint8_t thumb_y = (uint8_t)(CHAT_TOP + ((uint16_t)scroll_top * (track_h - thumb_h)) / max_s);
        fill_rect(LCD_WIDTH - 4, thumb_y, 3, (uint8_t)thumb_h, COL_BORDER);
    }
}

/* ------------------------------------------------------------------------- */
/* UI Chrome                                                                 */
/* ------------------------------------------------------------------------- */

#define STRINGIFY_INNER(x) #x
#define STRINGIFY(x) STRINGIFY_INNER(x)

static void draw_header(void) {
    fill_rect(0, 0, LCD_WIDTH, HDR_H, COL_HDR_BG);
    draw_text("libaice v" AI_RELEASE_VERSION "  Engine rev " STRINGIFY(AI_ENGINE_REVISION), 6, 5, COL_HDR_FG, COL_HDR_BG);

    char badge[28];
    if (num_packs > 0 && active_subj < num_packs) {
        snprintf(badge, sizeof badge, "[%s]", packs[active_subj].name);
    } else {
        strcpy(badge, "[No Pack]");
    }
    uint16_t bw = (uint16_t)(strlen(badge) * CHAR_W);
    draw_text(badge, (uint16_t)(LCD_WIDTH - bw - 6), 5, COL_HDR_FG, COL_HDR_BG);
}

static void draw_chat_area(void) {
    fill_rect(0, HDR_H, LCD_WIDTH, CHAT_TOP - HDR_H, COL_BG);
    for (uint8_t r = 0; r < CHAT_ROWS; ++r) {
        uint8_t y = (uint8_t)(CHAT_TOP + r * LINE_H);
        fill_rect(0, y, LCD_WIDTH, LINE_H, COL_BG);
        uint8_t idx = (uint8_t)(scroll_top + r);
        if (idx < line_count) {
            draw_text(chat_lines[idx], 6, (uint8_t)(y + 1), role_color(chat_roles[idx]), COL_BG);
        }
    }
    uint8_t bottom_y = (uint8_t)(CHAT_TOP + CHAT_ROWS * LINE_H);
    if (bottom_y < INPUT_Y) {
        fill_rect(0, bottom_y, LCD_WIDTH, (uint8_t)(INPUT_Y - bottom_y), COL_BG);
    }
    draw_scrollbar();
}

static void draw_status_only(const char *msg) {
    fill_rect(6, INPUT_Y + 6, LCD_WIDTH - 12, 14, COL_INPUT);
    draw_text(msg, 6, INPUT_Y + 9, COL_USER, COL_INPUT);
}

static void draw_input_bar(void) {
    fill_rect(0, INPUT_Y, LCD_WIDTH, INPUT_H, COL_INPUT);
    fill_rect(0, INPUT_Y, LCD_WIDTH, 1, COL_BORDER);

    if (status_msg[0]) {
        draw_text(status_msg, 6, INPUT_Y + 9, COL_USER, COL_INPUT);
        return;
    }

    const char *mtag = second_shift ? "2ND" :
                       (key_mode == MODE_LOWER ? "abc" :
                        key_mode == MODE_UPPER ? "ABC" : "123");
    uint8_t mbg = second_shift ? COL_ERR : COL_HDR_BG;
    fill_rect(4, INPUT_Y + 5, 24, 15, mbg);
    draw_text(mtag, 7, INPUT_Y + 9, COL_HDR_FG, mbg);

    /* Show trailing 45 chars of input_buf + '_' */
    uint8_t max_vis = 44;
    const char *vis = (input_len > max_vis) ? (input_buf + (input_len - max_vis)) : input_buf;
    char disp[50];
    snprintf(disp, sizeof disp, "%s_", vis);
    draw_text(disp, 34, INPUT_Y + 9, COL_AI, COL_INPUT);
}

static void draw_footer(const char *text) {
    fill_rect(0, FTR_Y, LCD_WIDTH, LCD_HEIGHT - FTR_Y, COL_FTR_BG);
    draw_text(text, 6, FTR_Y + 6, COL_FTR_FG, COL_FTR_BG);
}

static void draw_main(void) {
    draw_header();
    draw_chat_area();
    draw_input_bar();
    draw_footer("Y=:Subject WIN:Load  ZM:Save  TR:Key  GR:New");
}

/* ------------------------------------------------------------------------- */
/* libAICE integration                                                       */
/* ------------------------------------------------------------------------- */

static const char *err_name(uint8_t code) {
    switch (code) {
        case AI_ERR_ARGUMENT:    return "Bad argument";
        case AI_ERR_CAPACITY:    return "Buffer too small";
        case AI_ERR_MODEL:       return "Bad pack weights";
        case AI_ERR_PACK:        return "Missing pack shard";
        case AI_ERR_STORAGE:     return "Save missing/bad";
        case AI_ERR_NO_LANGUAGE: return "No subject pack found";
        case AI_ERR_MODE:        return "Mode unsupported";
        case AI_ERR_CANCELLED:   return "Cancelled";
        default:                 return "Error";
    }
}

/* Subjects first, then a session that only knows taught facts. */
static void scan_packs(void) {
    num_packs = ai_ScanPacks(packs, MAX_PACKS);
    ai_pack_info_t *g = &packs[num_packs++];
    memset(g, 0, sizeof *g);
    strcpy(g->name, AI_GENERAL_TRAINING);
    strcpy(g->title, "General");
    strcpy(g->desc, "Math and facts you teach with /train");
    g->n_parts = 1;
    uint8_t h = ti_Open(AI_GENERAL_TRAINING, "r");
    if (h) {
        if (ti_Seek(5, SEEK_SET, h) != EOF) ti_Read(&g->n_cores, 2, 1, h);
        ti_Close(h);
    }
}

/* Recent prompts and replies in the form ai_Train expects. Borrows the
 * reply buffer, which is free between requests. */
static const char *recent_chat(void) {
    char *out = reply_buf;
    *out = '\0';
    for (uint8_t i = (line_count > 18) ? (uint8_t)(line_count - 18) : 0; i < line_count; ++i) {
        const char *s = chat_lines[i];
        uint8_t role = chat_roles[i];
        if (role != ROLE_USER && role != ROLE_AI) continue;
        bool prompt = role == ROLE_USER && !strncmp(s, "You: ", 5);
        bool first = prompt || (i && chat_roles[i - 1] != role);
        if (prompt) s += 5;
        if (out != reply_buf) *out++ = first ? '\n' : ' ';
        if (prompt) { *out++ = '>'; *out++ = ' '; }
        strcpy(out, s);
        out += strlen(s);
    }
    return reply_buf;
}

static void train(const char *fact) {
    const char *pack = packs[active_subj].name;
    bool general = !strcmp(pack, AI_GENERAL_TRAINING);
    uint8_t rc = ai_Train(fact, recent_chat(), general ? NULL : pack);
    reply_buf[0] = '\0';
    if (rc == AI_OK) {
        append_wrapped(ROLE_SYS, "", general ? "Learned for every chat." : "Learned for this subject.");
    } else {
        char msg[48];
        snprintf(msg, sizeof msg, "Training failed: %s", err_name(rc));
        append_wrapped(ROLE_ERR, "", rc == AI_ERR_ARGUMENT ? "Use /train followed by a fact." : msg);
    }
}

/* A RAM clear would erase new facts. Call only with the OS display restored,
 * because archiving can prompt for a garbage collection. */
static void archive_training(void) {
    void *vat = NULL;
    char *name;
    while ((name = ti_Detect(&vat, "AITR")) != NULL) {
        uint8_t h = ti_Open(name, "r");
        if (!h) continue;
        bool moved = !ti_IsArchived(h) && ti_SetArchiveStatus(true, h);
        ti_Close(h);
        if (moved) vat = NULL; /* the variable table changed */
    }
}

static bool init_session(uint8_t subj_idx) {
    ai_options_t opt;
    opt.size = sizeof opt;
    opt.mode = AI_MODE_CHAT;
    opt.context = NULL;
    opt.context_size = 0;
    opt.pack = (subj_idx < num_packs) ? packs[subj_idx].name : NULL;
    opt.reasoning = AI_REASONING_NORMAL;
    opt.seed = 0;

    uint8_t rc = ai_Init(&opt);
    if (rc == AI_OK) {
        active_subj = subj_idx;
        session_ready = true;
        return true;
    }

    session_ready = false;
    char msg[56];
    snprintf(msg, sizeof msg, "Init failed: %s (code %u)", err_name(rc), (unsigned)rc);
    append_wrapped(ROLE_ERR, "", msg);
    return false;
}

static uint8_t on_progress(const ai_progress_t *p, void *user) {
    (void)user;
    if (p->status == AI_STATUS_INPUT) {
        if (last_status_kind != AI_STATUS_INPUT) {
            last_status_kind = AI_STATUS_INPUT;
            strcpy(status_msg, "Thinking... (CLEAR=Stop)");
            draw_status_only(status_msg);
        }
    } else if (p->status == AI_STATUS_DONE) {
        last_status_kind = AI_STATUS_DONE;
        status_msg[0] = '\0';
        draw_input_bar();
    }

    if (os_GetCSC() == sk_Clear) return 1;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Installed subject picker                                     */
/* ------------------------------------------------------------------------- */

static void draw_subj_menu(uint8_t cursor) {
    fill_rect(0, 0, LCD_WIDTH, LCD_HEIGHT, COL_BG);
    fill_rect(0, 0, LCD_WIDTH, HDR_H, COL_HDR_BG);
    draw_text("Select Subject", 6, 5, COL_HDR_FG, COL_HDR_BG);

    char sub[52];
    snprintf(sub, sizeof sub, "Found %u subject(s). ENTER reloads chat:", (unsigned)(num_packs - 1));
    draw_text(sub, 8, 22, COL_SYS, COL_BG);

    uint8_t vis = 5;
    uint8_t top = (cursor >= vis) ? (uint8_t)(cursor - vis + 1) : 0;
    for (uint8_t r = 0; r < vis && (uint8_t)(top + r) < num_packs; ++r) {
        uint8_t i = (uint8_t)(top + r);
        uint8_t y = (uint8_t)(36 + r * 35);
        bool sel = (i == cursor);
        bool on = (session_ready && active_subj == i);
        uint8_t bg = sel ? COL_SEL_BG : COL_INPUT;
        uint8_t fg = sel ? COL_SEL_FG : COL_AI;

        fill_rect(8, y, LCD_WIDTH - 16, 31, bg);
        draw_rect_border(8, y, LCD_WIDTH - 16, 31, COL_BORDER);

        char hd[40];
        snprintf(hd, sizeof hd, "%s (%s)", packs[i].title, packs[i].name);
        draw_text(hd, 14, (uint8_t)(y + 4), fg, bg);

        char meta[18];
        snprintf(meta, sizeof meta, "%u facts/%u%s",
                 (unsigned)packs[i].n_cores, (unsigned)packs[i].n_parts, on ? "*" : "");
        uint8_t stcol = sel ? COL_SEL_FG : (on ? COL_OK : COL_SYS);
        draw_text(meta, (uint16_t)(LCD_WIDTH - (uint16_t)strlen(meta) * CHAR_W - 14),
                  (uint8_t)(y + 4), stcol, bg);
        draw_text(packs[i].desc, 14, (uint8_t)(y + 18), sel ? COL_SEL_FG : COL_SYS, bg);
    }
    draw_footer("UP/DN:Move   ENTER:Select   CLEAR:Back");
}

static void run_subj_menu(void) {
    scan_packs();
    uint8_t cursor = (active_subj < num_packs) ? active_subj : 0;
    draw_subj_menu(cursor);

    for (;;) {
        uint8_t k = os_GetCSC();
        if (!k) continue;
        if (k == sk_Clear || k == sk_Yequ || k == sk_Mode) {
            return;
        }
        if (k == sk_Up) {
            cursor = (cursor == 0) ? (uint8_t)(num_packs - 1) : (uint8_t)(cursor - 1);
            draw_subj_menu(cursor);
        } else if (k == sk_Down) {
            cursor = (uint8_t)((cursor + 1) % num_packs);
            draw_subj_menu(cursor);
        } else if (k == sk_Enter) {
            ai_Close();
            line_count = 0;
            scroll_top = 0;
            input_len = 0;
            input_buf[0] = '\0';
            if (init_session(cursor)) {
                char msg[64];
                snprintf(msg, sizeof msg, "Reloaded %s (%s, %uC).",
                         packs[cursor].title, packs[cursor].name,
                         (unsigned)packs[cursor].n_cores);
                append_wrapped(ROLE_SYS, "", msg);
            }
            return;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Keyboard decoder                                                          */
/* ------------------------------------------------------------------------- */

static char decode_key(uint8_t k) {
    if (second_shift) {
        second_shift = false;
        switch (k) {
            case sk_0:      return '0';
            case sk_1:      return '1';
            case sk_2:      return '2';
            case sk_3:      return '3';
            case sk_4:      return '4';
            case sk_5:      return '5';
            case sk_6:      return '6';
            case sk_7:      return '7';
            case sk_8:      return '8';
            case sk_9:      return '9';
            case sk_Add:    return '+';
            case sk_Sub:    return '-';
            case sk_Mul:    return '*';
            case sk_Div:    return '/';
            case sk_Power:  return '^';
            case sk_LParen: return '(';
            case sk_RParen: return ')';
            case sk_Comma:  return ',';
            case sk_DecPnt: return ':';
            case sk_Chs:    return '!';
            case sk_Store:  return '=';
            case sk_Math:   return '\'';
            case sk_Apps:   return '?';
            default:        return 0;
        }
    }

    if (key_mode == MODE_NUM) {
        switch (k) {
            case sk_0:        return '0';
            case sk_1:        return '1';
            case sk_2:        return '2';
            case sk_3:        return '3';
            case sk_4:        return '4';
            case sk_5:        return '5';
            case sk_6:        return '6';
            case sk_7:        return '7';
            case sk_8:        return '8';
            case sk_9:        return '9';
            case sk_Add:      return '+';
            case sk_Sub:      return '-';
            case sk_Mul:      return '*';
            case sk_Div:      return '/';
            case sk_Power:    return '^';
            case sk_DecPnt:   return '.';
            case sk_Comma:    return ',';
            case sk_LParen:   return '(';
            case sk_RParen:   return ')';
            case sk_Chs:      return '-';
            case sk_Store:    return '=';
            case sk_GraphVar: return 'x';
            case sk_Math:     return '=';
            case sk_Recip:    return '?';
            case sk_Square:   return '!';
            case sk_Log:      return ':';
            case sk_Ln:       return ';';
            case sk_Sin:      return ' ';
            default:          return 0;
        }
    }

    char c = 0;
    switch (k) {
        case sk_Math:     c = 'a'; break;
        case sk_Apps:     c = 'b'; break;
        case sk_Prgm:     c = 'c'; break;
        case sk_Recip:    c = 'd'; break;
        case sk_Sin:      c = 'e'; break;
        case sk_Cos:      c = 'f'; break;
        case sk_Tan:      c = 'g'; break;
        case sk_Power:    c = 'h'; break;
        case sk_Square:   c = 'i'; break;
        case sk_Comma:    c = 'j'; break;
        case sk_LParen:   c = 'k'; break;
        case sk_RParen:   c = 'l'; break;
        case sk_Div:      c = 'm'; break;
        case sk_Log:      c = 'n'; break;
        case sk_7:        c = 'o'; break;
        case sk_8:        c = 'p'; break;
        case sk_9:        c = 'q'; break;
        case sk_Mul:      c = 'r'; break;
        case sk_Ln:       c = 's'; break;
        case sk_4:        c = 't'; break;
        case sk_5:        c = 'u'; break;
        case sk_6:        c = 'v'; break;
        case sk_Sub:      c = 'w'; break;
        case sk_Store:    c = 'x'; break;
        case sk_1:        c = 'y'; break;
        case sk_2:        c = 'z'; break;
        case sk_0:        return ' ';
        case sk_DecPnt:   return '.';
        case sk_Chs:      return '?';
        case sk_Add:      return ',';
        case sk_3:        return '\'';
        case sk_GraphVar: c = 'x'; break;
        case sk_Stat:     return '!';
        default:          return 0;
    }
    if (key_mode == MODE_UPPER && c >= 'a' && c <= 'z') {
        c = (char)(c - 'a' + 'A');
    }
    return c;
}

static void send_prompt(void) {
    if (input_len == 0 || !session_ready) return;

    char prompt_copy[AI_INPUT_MAX + 1];
    memcpy(prompt_copy, input_buf, input_len + 1);
    input_len = 0;
    input_buf[0] = '\0';

    if (!strncmp(prompt_copy, "/train", 6) && (!prompt_copy[6] || prompt_copy[6] == ' ')) {
        append_wrapped(ROLE_USER, "You: ", prompt_copy);
        train(prompt_copy + 6);
        draw_chat_area();
        draw_input_bar();
        return;
    }

    append_wrapped(ROLE_USER, "You: ", prompt_copy);
    last_status_kind = 255;
    reply_buf[0] = '\0';
    strcpy(status_msg, "Thinking...");
    draw_chat_area();
    draw_input_bar();

    os_DisableAPD();
    uint8_t rc = ai_Request(prompt_copy, reply_buf, sizeof reply_buf, on_progress, NULL);
    os_EnableAPD();
    status_msg[0] = '\0';

    if (rc == AI_OK) {
        if (reply_buf[0]) {
            append_wrapped(ROLE_AI, "", reply_buf);
            draw_chat_area();
        }
    } else if (rc == AI_ERR_CANCELLED) {
        if (reply_buf[0]) {
            append_wrapped(ROLE_AI, "", reply_buf);
        }
        append_wrapped(ROLE_SYS, "", "(Stopped)");
        draw_chat_area();
    } else {
        char msg[48];
        snprintf(msg, sizeof msg, "Request failed: %s", err_name(rc));
        append_wrapped(ROLE_ERR, "", msg);
        draw_chat_area();
    }
    draw_input_bar();
}

int main(void) {
    /* Save PL111 LCD state & palette before entering 8bpp palettized mode. */
    uint16_t saved_pal[16];
    memcpy(saved_pal, lcd_Palette, sizeof saved_pal);
    uint24_t saved_upbase = lcd_UpBase;
    uint24_t saved_ctrl = lcd_Control;

    memset(FB, COL_BG, (size_t)LCD_WIDTH * LCD_HEIGHT);
    memcpy(lcd_Palette, PALETTE_14, sizeof PALETTE_14);
    lcd_UpBase = (uint24_t)FB;
    lcd_Control = (saved_ctrl & ~(uint24_t)0x0Eu) | 0x06u;

    strcpy(status_msg, "Scanning packs...");
    draw_main();
    status_msg[0] = '\0';

    scan_packs();
    uint8_t initial = 0;
    if (init_session(initial)) {
        char msg[52];
        snprintf(msg, sizeof msg, "Ready! %s (%u facts, %u subject(s) found).",
                 packs[initial].title, (unsigned)packs[initial].n_cores, (unsigned)(num_packs - 1));
        append_wrapped(ROLE_SYS, "", msg);
        append_wrapped(ROLE_SYS, "", "Ask a question or press Y= to choose a subject.");
        append_wrapped(ROLE_SYS, "", "Teach a fact with /train (type / with 2ND then the divide key).");
    }
    draw_main();

    for (;;) {
        uint8_t k = os_GetCSC();
        if (!k) continue;

        if (k == sk_Clear) {
            if (input_len > 0) {
                input_len = 0;
                input_buf[0] = '\0';
                second_shift = false;
                draw_input_bar();
            } else {
                break;
            }
        } else if (k == sk_Del) {
            if (input_len > 0) {
                input_buf[--input_len] = '\0';
                draw_input_bar();
            }
        } else if (k == sk_Enter) {
            send_prompt();
        } else if (k == sk_2nd) {
            second_shift = !second_shift;
            draw_input_bar();
        } else if (k == sk_Alpha || k == sk_Trace) {
            second_shift = false;
            key_mode = (uint8_t)((key_mode + 1) % 3);
            draw_input_bar();
        } else if (k == sk_Yequ || k == sk_Mode) {
            second_shift = false;
            run_subj_menu();
            draw_main();
        } else if (k == sk_Graph) {
            ai_Forget();
            line_count = 0;
            scroll_top = 0;
            append_wrapped(ROLE_SYS, "", "Started a new chat.");
            draw_main();
        } else if (k == sk_Zoom) {
            uint8_t rc = ai_SaveContext(SAVE_NAME);
            if (rc == AI_OK) {
                append_wrapped(ROLE_SYS, "", "Saved chat to " SAVE_NAME ".");
            } else {
                char msg[48];
                snprintf(msg, sizeof msg, "Save failed: %s", err_name(rc));
                append_wrapped(ROLE_ERR, "", msg);
            }
            draw_chat_area();
        } else if (k == sk_Window) {
            uint8_t rc = ai_LoadContext(SAVE_NAME);
            if (rc == AI_OK) {
                char pname[9];
                pname[0] = '\0';
                uint8_t rh = ti_Open(SAVE_NAME, "r");
                if (rh) {
                    ti_Seek(5, SEEK_SET, rh);
                    if (ti_Read(pname, sizeof pname, 1, rh) != 1) pname[0] = '\0';
                    pname[8] = '\0';
                    ti_Close(rh);
                }
                scan_packs();
                if (pname[0]) {
                    for (uint8_t i = 0; i < num_packs; ++i) {
                        if (strcmp(packs[i].name, pname) == 0) { active_subj = i; break; }
                    }
                }
                draw_header();
                char msg[48];
                snprintf(msg, sizeof msg, "Loaded saved chat (%s).", pname[0] ? pname : SAVE_NAME);
                append_wrapped(ROLE_SYS, "", msg);
            } else {
                char msg[48];
                snprintf(msg, sizeof msg, "Load failed: %s", err_name(rc));
                append_wrapped(ROLE_ERR, "", msg);
            }
            draw_chat_area();
        } else if (k == sk_Up) {
            if (scroll_top > 0) { --scroll_top; draw_chat_area(); }
        } else if (k == sk_Down) {
            if (line_count > CHAT_ROWS && scroll_top < line_count - CHAT_ROWS) {
                ++scroll_top; draw_chat_area();
            }
        } else {
            char c = decode_key(k);
            if (c && input_len < AI_INPUT_MAX) {
                input_buf[input_len++] = c;
                input_buf[input_len] = '\0';
                draw_input_bar();
            }
        }
    }

    ai_Close();
    /* Clear full 16bpp VRAM and restore PL111 LCD/palette state cleanly
     * before returning to crt0 (which calls ti.ClrLCDFull + HomeUp + ret).
     * Never touch lcd_CrsrImage (0xE30800..0xE30BFF): LibLoad and Cesium
     * keep resident state / return data there. */
    memset(lcd_Ram, 0xFF, LCD_SIZE);
    memcpy(lcd_Palette, saved_pal, sizeof saved_pal);
    lcd_UpBase = saved_upbase;
    lcd_Control = saved_ctrl;
    archive_training();
    return 0;
}
