/* AICHAT: Interactive offline AI chat client for the TI-84 Plus CE using libaice.
 *
 * Dependencies: LibLoad, FILEIOC, LIBAICE only (no GRAPHX/KEYPADC needed).
 *
 * Controls:
 *   Typing      : Defaults to lowercase alpha (abc). Press ALPHA or TRACE to
 *                 cycle abc / ABC / 123. Press 2ND for one-shot digits & symbols.
 *   ENTER       : Send prompt
 *   DEL         : Backspace
 *   UP / DOWN   : Scroll chat history
 *   Y= or MODE  : Open Subject Pack switcher (enable / disable packs)
 *   WINDOW      : Load saved chat (AICHATSV)
 *   ZOOM        : Save current chat (AICHATSV)
 *   GRAPH       : New chat (ai_Forget)
 *   CLEAR       : Cancel streaming reply / clear input / exit when input empty
 */
#include <fileioc.h>
#include <libaice.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/lcd.h>
#include <tice.h>

/* 16-bit BGR565 colors (TI-OS native LCD format). */
#define BGR565(r, g, b) ((uint16_t)((((b) & 0x1Fu) << 11) | (((g) & 0x3Fu) << 5) | ((r) & 0x1Fu)))
#define COL_BG      BGR565(31, 63, 31) /* white */
#define COL_HDR_BG  BGR565( 4, 16, 18) /* deep navy */
#define COL_HDR_FG  BGR565(31, 63, 31) /* white */
#define COL_FTR_BG  BGR565( 7, 15, 11) /* dark slate */
#define COL_FTR_FG  BGR565(31, 63, 31) /* white */
#define COL_USER    BGR565( 2, 18, 22) /* blue */
#define COL_AI      BGR565( 3,  6,  3) /* near black */
#define COL_SYS     BGR565(13, 27, 14) /* muted gray */
#define COL_ERR     BGR565(24,  6,  4) /* crimson */
#define COL_INPUT   BGR565(28, 57, 29) /* soft gray */
#define COL_BORDER  BGR565(20, 42, 22) /* light border */
#define COL_SEL_BG  BGR565( 5, 28, 26) /* highlight blue */
#define COL_SEL_FG  BGR565(31, 63, 31) /* white */
#define COL_OK      BGR565( 3, 36,  8) /* green */

/* Layout constants (320 x 240 LCD, TI-OS small font ~12px high). */
#define HDR_H        20
#define CHAT_TOP     23
#define CHAT_ROWS    12
#define LINE_H       14
#define MAX_PX_W    304
#define MAX_CHARS    60
#define MAX_LINES    84
#define INPUT_Y     194
#define INPUT_H      24
#define FTR_Y       220
#define SAVE_NAME   "AICHATSV"

typedef struct {
    const char *appvar;   /* NULL = General (AILANG only) */
    const char *label;
    const char *desc;
} pack_entry_t;

static const pack_entry_t PACKS[] = {
    { NULL,     "General", "AILANG only (no subject pack)" },
    { "AIMATH", "Math",    "Algebra, Calc I-III, LinAlg"   },
    { "AISCI",  "Science", "Physics, Chemistry, Biology"   },
    { "AIEZ80", "eZ80",    "TI-84+ CE & eZ80 Assembly"     },
    { "AIBLUE", "SecBlue", "CE Defensive Security"         },
    { "AIRED",  "SecRed",  "CE Red Team & Fuzzing"         },
};
#define NUM_PACKS ((uint8_t)(sizeof(PACKS) / sizeof(PACKS[0])))

enum { ROLE_SYS = 0, ROLE_USER = 1, ROLE_AI = 2, ROLE_ERR = 3 };
enum { MODE_LOWER = 0, MODE_UPPER = 1, MODE_NUM = 2 };

static uint8_t ai_ram[AI_GEN_CONTEXT];
static char reply_buf[AI_OUTPUT_CAPACITY];
static char input_buf[AI_INPUT_MAX + 1];
static uint8_t input_len = 0;
static uint8_t key_mode = MODE_LOWER;
static bool second_shift = false;

static char chat_lines[MAX_LINES][MAX_CHARS + 1];
static uint8_t chat_roles[MAX_LINES];
static uint8_t line_count = 0;
static uint8_t scroll_top = 0;

static uint8_t active_pack = 0;      /* index into PACKS[] */
static bool using_minimal = false;   /* fallback if AILANG is missing */
static bool pack_installed[NUM_PACKS];
static char status_msg[48] = "";

static void fill_rect(uint16_t x, uint8_t y, uint16_t w, uint8_t h, uint16_t color) {
    if (w == 0 || h == 0) return;
    uint16_t *fb = (uint16_t *)lcd_Ram + (uint24_t)y * LCD_WIDTH + x;
    uint8_t lo = (uint8_t)(color & 0xFFu);
    uint8_t hi = (uint8_t)(color >> 8);
    if (lo == hi) {
        if (w == LCD_WIDTH) {
            memset(fb, lo, (size_t)LCD_WIDTH * h * 2u);
            return;
        }
        size_t row_bytes = (size_t)w * 2u;
        for (uint8_t row = 0; row < h; ++row) {
            memset(fb, lo, row_bytes);
            fb += LCD_WIDTH;
        }
        return;
    }
    uint16_t *first = fb;
    for (uint16_t col = 0; col < w; ++col) {
        first[col] = color;
    }
    size_t row_bytes = (size_t)w * 2u;
    fb += LCD_WIDTH;
    for (uint8_t row = 1; row < h; ++row) {
        memcpy(fb, first, row_bytes);
        fb += LCD_WIDTH;
    }
}

static void draw_rect_border(uint16_t x, uint8_t y, uint16_t w, uint8_t h, uint16_t color) {
    fill_rect(x, y, w, 1, color);
    fill_rect(x, (uint8_t)(y + h - 1), w, 1, color);
    fill_rect(x, y, 1, h, color);
    fill_rect((uint16_t)(x + w - 1), y, 1, h, color);
}

static void draw_text(const char *s, uint16_t x, uint8_t y, uint16_t fg, uint16_t bg) {
    os_SetDrawFGColor(fg);
    os_SetDrawBGColor(bg);
    os_FontDrawText(s, x, y);
}

/* Check if an AppVar exists in RAM or Archive. */
static bool appvar_exists(const char *name) {
    uint8_t h = ti_Open(name, "r");
    if (!h) return false;
    ti_Close(h);
    return true;
}

static void refresh_installed(void) {
    pack_installed[0] = true;
    for (uint8_t i = 1; i < NUM_PACKS; ++i) {
        pack_installed[i] = appvar_exists(PACKS[i].appvar);
    }
}

static void snap_bottom(void) {
    if (line_count > CHAT_ROWS) {
        scroll_top = line_count - CHAT_ROWS;
    } else {
        scroll_top = 0;
    }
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

/* Pixel-accurate word-wrap using TI-OS small font width. */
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

        char trial[MAX_CHARS + 1];
        if (pos + need_sp + wlen <= MAX_CHARS) {
            memcpy(trial, line, pos);
            uint8_t tpos = pos;
            if (need_sp) trial[tpos++] = ' ';
            memcpy(trial + tpos, w, wlen);
            tpos += wlen;
            trial[tpos] = '\0';
            if (os_FontGetWidth(trial) <= MAX_PX_W) {
                memcpy(line, trial, tpos + 1);
                pos = tpos;
                if (*p == ' ') ++p;
                continue;
            }
        }

        if (pos > 0) {
            push_raw_line(role, line, pos);
            pos = 0;
            line[0] = '\0';
        }
        while (wlen > 0) {
            uint8_t chunk = (wlen > MAX_CHARS) ? MAX_CHARS : wlen;
            while (chunk > 1) {
                memcpy(trial, w, chunk);
                trial[chunk] = '\0';
                if (os_FontGetWidth(trial) <= MAX_PX_W) break;
                --chunk;
            }
            if (chunk == wlen) {
                memcpy(line, w, chunk);
                pos = chunk;
                line[pos] = '\0';
                break;
            }
            push_raw_line(role, w, chunk);
            w += chunk;
            wlen -= chunk;
        }
        if (*p == ' ') ++p;
    }
    if (pos > 0) {
        push_raw_line(role, line, pos);
    }
}

static bool stream_started = false;
static uint16_t stream_x = 6;
static uint8_t last_status_kind = 255;

static uint16_t role_color(uint8_t role) {
    switch (role) {
        case ROLE_USER: return COL_USER;
        case ROLE_AI:   return COL_AI;
        case ROLE_ERR:  return COL_ERR;
        default:        return COL_SYS;
    }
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

/* Draw a single newly pushed line incrementally, scrolling VRAM up 1 row if needed. */
static void draw_new_bottom_line(uint8_t old_scroll, bool wrapped_ring) {
    uint8_t delta = wrapped_ring ? 1 : ((scroll_top > old_scroll) ? (uint8_t)(scroll_top - old_scroll) : 0);
    if (delta > 0 && delta < CHAT_ROWS) {
        uint16_t *dst = (uint16_t *)lcd_Ram + (uint24_t)CHAT_TOP * LCD_WIDTH;
        uint16_t *src = dst + (uint24_t)(delta * LINE_H) * LCD_WIDTH;
        size_t keep_bytes = (size_t)(CHAT_ROWS - delta) * LINE_H * LCD_WIDTH * 2u;
        memmove(dst, src, keep_bytes);
    }
    uint8_t idx = (uint8_t)(line_count - 1);
    uint8_t row = (uint8_t)(idx - scroll_top);
    uint8_t y = (uint8_t)(CHAT_TOP + row * LINE_H);
    fill_rect(0, y, LCD_WIDTH - 4, LINE_H, COL_BG);
    draw_text(chat_lines[idx], 6, y, role_color(chat_roles[idx]), COL_BG);
    if (line_count > CHAT_ROWS) {
        draw_scrollbar();
    }
}

/* Append newly streamed characters without clearing or redrawing previous lines. */
static void stream_append_text(const char *chunk, uint8_t len) {
    if (len == 0) return;

    if (!stream_started) {
        uint8_t old_s = scroll_top;
        bool ring = (line_count >= MAX_LINES);
        push_raw_line(ROLE_AI, "AI: ", 4);
        draw_new_bottom_line(old_s, ring);
        stream_x = (uint16_t)(6 + os_FontGetWidth("AI: "));
        stream_started = true;
    }

    char buf[64];
    uint8_t off = 0;
    while (off < len) {
        uint8_t n = (uint8_t)(len - off);
        if (n > 60) n = 60;
        memcpy(buf, chunk + off, n);
        buf[n] = '\0';
        off = (uint8_t)(off + n);

        uint8_t idx = (uint8_t)(line_count - 1);
        uint8_t cur_len = (uint8_t)strlen(chat_lines[idx]);
        uint8_t row = (uint8_t)(idx - scroll_top);
        uint8_t y = (uint8_t)(CHAT_TOP + row * LINE_H);

        /* Try appending directly onto the current line with zero clear/flicker. */
        if (cur_len + n <= MAX_CHARS) {
            char trial[MAX_CHARS + 1];
            memcpy(trial, chat_lines[idx], cur_len);
            memcpy(trial + cur_len, buf, n + 1);
            uint24_t new_w = os_FontGetWidth(trial);
            if (new_w <= MAX_PX_W) {
                memcpy(chat_lines[idx] + cur_len, buf, n + 1);
                draw_text(buf, stream_x, y, COL_AI, COL_BG);
                stream_x = (uint16_t)(6 + new_w);
                continue;
            }
        }

        /* Does not fit on current line: wrap to a new line (strip leading space). */
        const char *w = buf;
        uint8_t wlen = n;
        if (wlen > 0 && *w == ' ') {
            ++w;
            --wlen;
        }
        if (wlen == 0) continue;

        uint8_t old_s = scroll_top;
        bool ring = (line_count >= MAX_LINES);
        push_raw_line(ROLE_AI, w, wlen);
        draw_new_bottom_line(old_s, ring);
        stream_x = (uint16_t)(6 + os_FontGetWidth(chat_lines[line_count - 1]));
    }
}

static void draw_header(void) {
    fill_rect(0, 0, LCD_WIDTH, HDR_H, COL_HDR_BG);
    draw_text("libaice Chat", 6, 4, COL_HDR_FG, COL_HDR_BG);

    char badge[24];
    if (using_minimal) {
        strcpy(badge, "(MINIMAL)");
    } else if (PACKS[active_pack].appvar) {
        snprintf(badge, sizeof badge, "(%s)", PACKS[active_pack].appvar);
    } else {
        strcpy(badge, "(General)");
    }
    uint24_t bw = os_FontGetWidth(badge);
    draw_text(badge, (uint16_t)(LCD_WIDTH - bw - 6), 4, COL_HDR_FG, COL_HDR_BG);
}

static void draw_chat_area(void) {
    /* Clear top 3px margin once, then draw row-by-row to avoid full-screen flicker. */
    fill_rect(0, HDR_H, LCD_WIDTH, CHAT_TOP - HDR_H, COL_BG);
    for (uint8_t r = 0; r < CHAT_ROWS; ++r) {
        uint8_t y = (uint8_t)(CHAT_TOP + r * LINE_H);
        fill_rect(0, y, LCD_WIDTH, LINE_H, COL_BG);
        uint8_t idx = scroll_top + r;
        if (idx < line_count) {
            draw_text(chat_lines[idx], 6, y, role_color(chat_roles[idx]), COL_BG);
        }
    }
    uint8_t bottom_y = (uint8_t)(CHAT_TOP + CHAT_ROWS * LINE_H);
    if (bottom_y < INPUT_Y) {
        fill_rect(0, bottom_y, LCD_WIDTH, (uint8_t)(INPUT_Y - bottom_y), COL_BG);
    }

    draw_scrollbar();
}

/* Lightweight status text update inside the input bar (avoids full bar redraw). */
static void draw_status_only(const char *msg) {
    fill_rect(6, INPUT_Y + 4, LCD_WIDTH - 12, 16, COL_INPUT);
    draw_text(msg, 6, INPUT_Y + 6, COL_USER, COL_INPUT);
}

static void draw_input_bar(void) {
    fill_rect(0, INPUT_Y, LCD_WIDTH, INPUT_H, COL_INPUT);
    fill_rect(0, INPUT_Y, LCD_WIDTH, 1, COL_BORDER);

    if (status_msg[0]) {
        draw_text(status_msg, 6, INPUT_Y + 6, COL_USER, COL_INPUT);
    } else {
        const char *mtag = second_shift ? "2ND" :
                           (key_mode == MODE_LOWER ? "abc" :
                            key_mode == MODE_UPPER ? "ABC" : "123");
        uint16_t mbg = second_shift ? COL_ERR : COL_HDR_BG;
        fill_rect(4, INPUT_Y + 4, 30, 16, mbg);
        draw_text(mtag, 7, INPUT_Y + 6, COL_HDR_FG, mbg);

        /* Show visible tail of input_buf + cursor '_' fitting within 274px. */
        const char *vis = input_buf;
        char disp[AI_INPUT_MAX + 2];
        while (*vis) {
            snprintf(disp, sizeof disp, "%s_", vis);
            if (os_FontGetWidth(disp) <= 274) break;
            ++vis;
        }
        if (!*vis) {
            strcpy(disp, "_");
        }
        draw_text(disp, 38, INPUT_Y + 6, COL_AI, COL_INPUT);
    }
}

static void draw_footer(const char *text) {
    fill_rect(0, FTR_Y, LCD_WIDTH, LCD_HEIGHT - FTR_Y, COL_FTR_BG);
    draw_text(text, 6, FTR_Y + 4, COL_FTR_FG, COL_FTR_BG);
}

static void draw_main(void) {
    draw_header();
    draw_chat_area();
    draw_input_bar();
    draw_footer("Y=:Packs  WIN:Load  ZM:Save  TR:Key  GR:New");
}

static uint8_t on_progress(const ai_progress_t *p, void *user) {
    (void)user;
    if (p->status == AI_STATUS_DIRECTIONS) {
        if (last_status_kind != AI_STATUS_DIRECTIONS) {
            last_status_kind = AI_STATUS_DIRECTIONS;
            strcpy(status_msg, "Loading directions... (CLEAR=Stop)");
            draw_status_only(status_msg);
        }
    } else if (p->status == AI_STATUS_INPUT) {
        if (last_status_kind != AI_STATUS_INPUT || (p->tokens_in & 1u) == 0 ||
            p->tokens_in == p->tokens_in_total) {
            last_status_kind = AI_STATUS_INPUT;
            snprintf(status_msg, sizeof status_msg, "Reading %u/%u... (CLEAR=Stop)",
                     (unsigned)p->tokens_in, (unsigned)p->tokens_in_total);
            draw_status_only(status_msg);
        }
    } else if (p->status == AI_STATUS_REPLY) {
        if (last_status_kind != AI_STATUS_REPLY) {
            last_status_kind = AI_STATUS_REPLY;
            strcpy(status_msg, "Replying... (CLEAR=Stop)");
            draw_status_only(status_msg);
        }
        stream_append_text(p->text, p->text_len);
    } else if (p->status == AI_STATUS_DONE) {
        last_status_kind = AI_STATUS_DONE;
        status_msg[0] = '\0';
        if (!stream_started && reply_buf[0]) {
            append_wrapped(ROLE_AI, "AI: ", reply_buf);
            draw_chat_area();
        }
        draw_input_bar();
    }

    if (os_GetCSC() == sk_Clear) {
        return 1;
    }
    return 0;
}

static const char *err_name(uint8_t code) {
    switch (code) {
        case AI_ERR_ARGUMENT:    return "Bad argument";
        case AI_ERR_CAPACITY:    return "Buffer too small";
        case AI_ERR_PACK:        return "Pack missing/mismatch";
        case AI_ERR_STORAGE:     return "Save missing/mismatch";
        case AI_ERR_NO_LANGUAGE: return "AILANG/part missing";
        case AI_ERR_MODE:        return "Mode unsupported";
        case AI_ERR_CANCELLED:   return "Cancelled";
        default:                 return "Error";
    }
}

static bool init_session(uint8_t pack_idx) {
    ai_options_t opt;
    opt.size = sizeof opt;
    opt.mode = AI_MODE_CHAT;
    opt.context = ai_ram;
    opt.context_size = sizeof ai_ram;
    opt.pack = PACKS[pack_idx].appvar;
    opt.reasoning = AI_REASONING_NORMAL;
    opt.seed = 0;

    uint8_t rc = ai_Init(&opt);
    if (rc == AI_OK) {
        active_pack = pack_idx;
        using_minimal = false;
        return true;
    }

    if (pack_idx != 0) {
        opt.pack = NULL;
        if (ai_Init(&opt) == AI_OK) {
            active_pack = 0;
            using_minimal = false;
            char msg[56];
            snprintf(msg, sizeof msg, "%s failed (%s). Using General.",
                     PACKS[pack_idx].appvar, err_name(rc));
            append_wrapped(ROLE_ERR, "", msg);
            return false;
        }
    }

    if (ai_Init(NULL) == AI_OK) {
        active_pack = 0;
        using_minimal = true;
        append_wrapped(ROLE_ERR, "", "AILANG1-3 not found. Using MINIMAL mode.");
        return false;
    }

    append_wrapped(ROLE_ERR, "", "Failed to initialize libaice.");
    return false;
}

static void draw_pack_menu(uint8_t cursor) {
    fill_rect(0, 0, LCD_WIDTH, LCD_HEIGHT, COL_BG);
    fill_rect(0, 0, LCD_WIDTH, HDR_H, COL_HDR_BG);
    draw_text("Subject Packs (Enable / Disable)", 6, 4, COL_HDR_FG, COL_HDR_BG);
    draw_text("ENTER: Enable pack (or disable active pack)", 8, 24, COL_SYS, COL_BG);

    for (uint8_t i = 0; i < NUM_PACKS; ++i) {
        uint8_t y = (uint8_t)(38 + i * 30);
        bool sel = (i == cursor);
        bool on = (!using_minimal && active_pack == i);
        uint16_t bg = sel ? COL_SEL_BG : COL_INPUT;
        uint16_t fg = sel ? COL_SEL_FG : COL_AI;

        fill_rect(8, y, LCD_WIDTH - 16, 27, bg);
        draw_rect_border(8, y, LCD_WIDTH - 16, 27, COL_BORDER);

        char title[28];
        if (PACKS[i].appvar) {
            snprintf(title, sizeof title, "%s (%s)", PACKS[i].label, PACKS[i].appvar);
        } else {
            strcpy(title, "None (General)");
        }
        draw_text(title, 14, (uint8_t)(y + 2), fg, bg);

        const char *st = on ? "ON" : (pack_installed[i] ? "OFF" : "MISSING");
        uint16_t stcol = sel ? COL_SEL_FG : (on ? COL_OK : (pack_installed[i] ? COL_SYS : COL_ERR));
        uint24_t sw = os_FontGetWidth(st);
        draw_text(st, (uint16_t)(LCD_WIDTH - sw - 14), (uint8_t)(y + 2), stcol, bg);

        draw_text(PACKS[i].desc, 14, (uint8_t)(y + 14), sel ? COL_SEL_FG : COL_SYS, bg);
    }

    draw_footer("UP/DN:Move   ENTER:Toggle   CLEAR:Back");
}

static void run_pack_menu(void) {
    refresh_installed();
    uint8_t cursor = active_pack;
    draw_pack_menu(cursor);

    for (;;) {
        uint8_t k = os_GetCSC();
        if (!k) continue;

        if (k == sk_Up) {
            cursor = (cursor == 0) ? (NUM_PACKS - 1) : (cursor - 1);
            draw_pack_menu(cursor);
        } else if (k == sk_Down) {
            cursor = (cursor + 1) % NUM_PACKS;
            draw_pack_menu(cursor);
        } else if (k == sk_0 || k == sk_1 || k == sk_2 || k == sk_3 || k == sk_4 || k == sk_5) {
            uint8_t idx = (k == sk_0) ? 0 : (k == sk_1) ? 1 : (k == sk_2) ? 2 :
                          (k == sk_3) ? 3 : (k == sk_4) ? 4 : 5;
            if (idx < NUM_PACKS) {
                cursor = idx;
                draw_pack_menu(cursor);
            }
        } else if (k == sk_Clear || k == sk_Yequ || k == sk_Mode) {
            return;
        } else if (k == sk_Enter) {
            uint8_t target = (!using_minimal && cursor == active_pack && cursor != 0) ? 0 : cursor;
            if (!pack_installed[target]) {
                continue;
            }
            snprintf(status_msg, sizeof status_msg, "Loading %s...", PACKS[target].label);
            draw_main();
            status_msg[0] = '\0';
            if (init_session(target)) {
                line_count = 0;
                scroll_top = 0;
                char msg[56];
                if (PACKS[target].appvar) {
                    snprintf(msg, sizeof msg, "Enabled %s (%s). New chat started.",
                             PACKS[target].label, PACKS[target].appvar);
                } else {
                    strcpy(msg, "Subject packs disabled (General).");
                }
                append_wrapped(ROLE_SYS, "", msg);
            }
            return;
        }
    }
}

/* Translate TI-84 Plus CE os_GetCSC() scan code to printable ASCII, or 0. */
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
    if (input_len == 0) return;

    char prompt_copy[AI_INPUT_MAX + 1];
    memcpy(prompt_copy, input_buf, input_len + 1);
    input_len = 0;
    input_buf[0] = '\0';

    append_wrapped(ROLE_USER, "You: ", prompt_copy);
    if (line_count >= MAX_LINES - 2) {
        memmove(chat_lines[0], chat_lines[4], (MAX_LINES - 4) * (MAX_CHARS + 1));
        memmove(&chat_roles[0], &chat_roles[4], MAX_LINES - 4);
        line_count -= 4;
    }
    stream_started = false;
    stream_x = 6;
    last_status_kind = 255;
    reply_buf[0] = '\0';
    strcpy(status_msg, "Thinking...");
    draw_chat_area();
    draw_input_bar();

    uint8_t rc = ai_Request(prompt_copy, reply_buf, sizeof reply_buf, on_progress, NULL);
    status_msg[0] = '\0';

    if (rc == AI_OK) {
        if (!stream_started && reply_buf[0]) {
            append_wrapped(ROLE_AI, "AI: ", reply_buf);
            draw_chat_area();
        }
    } else if (rc == AI_ERR_CANCELLED) {
        if (!stream_started && reply_buf[0]) {
            append_wrapped(ROLE_AI, "AI: ", reply_buf);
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
    os_DisableCursor();
    os_ClrLCDFull();
    os_FontSelect(os_SmallFont);

    refresh_installed();
    strcpy(status_msg, "Loading libaice...");
    draw_main();
    status_msg[0] = '\0';

    if (init_session(0)) {
        append_wrapped(ROLE_SYS, "", "Ready! Type a message and press ENTER.");
        append_wrapped(ROLE_SYS, "", "Press Y= or MODE to enable a subject pack.");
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
            key_mode = (key_mode + 1) % 3;
            draw_input_bar();
        } else if (k == sk_Yequ || k == sk_Mode) {
            second_shift = false;
            run_pack_menu();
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
                append_wrapped(ROLE_SYS, "", "Loaded saved chat (" SAVE_NAME ").");
            } else {
                char msg[48];
                snprintf(msg, sizeof msg, "Load failed: %s", err_name(rc));
                append_wrapped(ROLE_ERR, "", msg);
            }
            draw_chat_area();
        } else if (k == sk_Up) {
            if (scroll_top > 0) {
                --scroll_top;
                draw_chat_area();
            }
        } else if (k == sk_Down) {
            if (line_count > CHAT_ROWS && scroll_top < line_count - CHAT_ROWS) {
                ++scroll_top;
                draw_chat_area();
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
    os_ClrHome();
    os_EnableCursor();
    return 0;
}
