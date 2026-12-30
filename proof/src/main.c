#if !defined CHECK_PROOF && !defined CHECK_DAMAGE
#include <tice.h>
#include <string.h>
#include <sys/timers.h>

#include "../../src/libaice.h"

// Lowercase follows the calculator's printed ALPHA legends.
static const char letters[] = {
    [sk_Math]='a', [sk_Apps]='b', [sk_Prgm]='c', [sk_Recip]='d',
    [sk_Sin]='e', [sk_Cos]='f', [sk_Tan]='g', [sk_Power]='h',
    [sk_Square]='i', [sk_Comma]='j', [sk_LParen]='k', [sk_RParen]='l',
    [sk_Div]='m', [sk_Log]='n', [sk_7]='o', [sk_8]='p', [sk_9]='q',
    [sk_Mul]='r', [sk_Ln]='s', [sk_4]='t', [sk_5]='u', [sk_6]='v',
    [sk_Sub]='w', [sk_Store]='x', [sk_1]='y', [sk_2]='z',
    [sk_0]=' ', [sk_Chs]='?', [sk_DecPnt]='.', [sk_Add]='\'',
    [sk_GraphVar]='x', [sk_Yequ]='='
};
static const char numbers[] = {
    [sk_0]='0', [sk_1]='1', [sk_2]='2', [sk_3]='3', [sk_4]='4',
    [sk_5]='5', [sk_6]='6', [sk_7]='7', [sk_8]='8', [sk_9]='9',
    [sk_GraphVar]='x', [sk_Yequ]='=', [sk_Store]='=', [sk_Add]='+',
    [sk_Sub]='-', [sk_Chs]='-', [sk_Mul]='*', [sk_Div]='/',
    [sk_LParen]='(', [sk_RParen]=')', [sk_DecPnt]='.', [sk_Comma]=','
};

#define WIDTH 25
#define ROWS 7
static char history[ROWS][WIDTH+1];
static char input[161];
static char reply[AI_OUTPUT_CAPACITY];

static void draw(uint8_t row, const char *s) {
    char buf[WIDTH+1];
    size_t n = strlen(s);
    memcpy(buf, s, n);
    memset(buf+n, ' ', WIDTH-n);
    buf[WIDTH] = 0;
    os_SetCursorPos(row, 0);
    os_PutStrLine(buf);
}

static void scroll(void) {
    memmove(history, history+1, sizeof history - sizeof history[0]);
    history[ROWS-1][0] = 0;
    for (uint8_t i=0; i<ROWS; ++i) draw(i+1, history[i]);
}

// The engine chooses the entire catalog reply before the first word appears.
static void message(const char *text, bool ai) {
    char *row = history[ROWS-1];
    scroll();
    strcpy(row, ai ? "AI:" : "You:");
    while (*text) {
        while (*text == ' ') ++text;
        if (!*text) break;
        size_t n = strcspn(text, " ");
        if (strlen(row)+1+n > WIDTH) scroll();
        if (*row) strcat(row, " ");
        if (n > WIDTH) n = WIDTH;
        strncat(row, text, n);
        text += n;
        draw(ROWS, row);
        if (ai && *text) delay(75);
    }
}

// 2ND cycles through these. Each pack is an optional archived AppVar.
static const char *const packs[] = {NULL, "AIMATH", "AISCI", "AIEZ80", "AIBLUE", "AIRED"};
static const char *const titles[] = {"Core", "Math", "Science", "eZ80", "Blue team", "Red team"};
static uint8_t pack;

static void editor(size_t n, bool numeric) {
    char buf[WIDTH+1];
    size_t start = n > 45 ? n-45 : 0;
    size_t shown = n-start;
    size_t first = shown > 22 ? 22 : shown;
    strcpy(buf, start ? "< " : "> ");
    strncat(buf, input+start, first);
    if (shown <= first) strcat(buf, "_");
    draw(8, buf);
    strcpy(buf, input+start+first);
    if (shown > first) strcat(buf, "_");
    draw(9, buf);
    if (n == 160) {
        draw(0, "Full   DEL to edit");
        return;
    }
    strcpy(buf, titles[pack]);
    strcat(buf, numeric ? "  123" : "  abc");
    strcat(buf, "  2ND:pack");
    draw(0, buf);
}

// Each pack is its own session (ai_Init binds it).
static uint8_t open_pack(void) {
    ai_options_t o = { sizeof o, AI_MODE_CHAT, NULL, 0, pack ? packs[pack] : NULL, AI_REASONING_MINIMAL, 0 };
    return ai_Init(&o);
}

int main(void) {
    if (ai_Init(NULL) != AI_OK) return 1;
    os_ClrHome();
    draw(2, "Type a message.");
    draw(3, "ENTER sends   DEL edits");
    draw(4, "0 space   Y= equals");
    draw(5, "2ND next pack");
    draw(6, "MODE forget   CLEAR exit");
    size_t n = 0;
    bool numeric = false;
    for (;;) {
        editor(n, numeric);
        uint8_t key;
        while (!(key = os_GetCSC())) {}
        if (key == sk_Clear) break;
        if (key == sk_Mode) {
            memset(history, 0, sizeof history);
            ai_Forget();
            n = 0;
            input[0] = 0;
            numeric = false;
            scroll();
        } else if (key == sk_2nd) {
            pack = (pack+1) % (sizeof packs / sizeof packs[0]);
            open_pack();
        } else if (key == sk_Alpha) {
            numeric = !numeric;
        } else if (key == sk_Del && n) {
            input[--n] = 0;
        } else if (key == sk_Enter) {
            uint8_t status = ai_Request(input, reply, sizeof reply, NULL, NULL);
            if (status == AI_ERR_PACK || status == AI_ERR_MODEL) {
                message(status == AI_ERR_PACK ? "Pack is not installed." : "Pack is damaged.", true);
                continue;
            }
            if (status != AI_OK) continue;
            draw(8, "");
            draw(9, "");
            message(input, false);
            message(reply, true);
            n = 0;
            input[0] = 0;
            numeric = false;
        } else if (n < 160 && key < sizeof letters && key < sizeof numbers) {
            char ch = numeric ? numbers[key] : letters[key];
            if (ch) {
                input[n++] = ch;
                input[n] = 0;
            }
        }
    }
    ai_Close();
    return 0;
}
#endif
