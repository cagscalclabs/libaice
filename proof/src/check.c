#ifdef CHECK_PROOF
#include <tice.h>
#include <string.h>

#include "../../src/libaice.h"
struct vector {
    uint8_t reset;
    const char *input;
    uint8_t action, domain;
};
#include "../obj/vectors.h"
#include <sys/timers.h>

#define COUNT (sizeof cases / sizeof cases[0])
static uint32_t ticks[COUNT + 1];

static char reply[AI_OUTPUT_CAPACITY];
static size_t current;

static const char *const names[] = {NULL, "AIMATH", "AISCI", "AIEZ80", "AIBLUE", "AIRED"};
static uint8_t status;

static bool measure(const char *input, size_t i) {
    uint32_t start = timer_GetSafe(1, TIMER_UP);
    uint8_t domain = i < COUNT ? cases[i].domain : 0;
    (void)domain;
    status = ai_Request(input, reply, sizeof reply, NULL, NULL);
    ticks[i] = timer_GetSafe(1, TIMER_UP) - start;
    return status == AI_OK;
}

static uint8_t ctx[34];

// A new session on 32 caller bytes, bound to one pack (NULL: none).
static uint8_t open_with(const char *pack) {
    ai_options_t o = { sizeof o, AI_MODE_CHAT, ctx+1, 32, pack, AI_REASONING_MINIMAL, 0 };
    return ai_Init(&o);
}

static bool check(void) {
    memset(ctx, 0xA5, sizeof ctx);
    for (current = 0; current < COUNT; current++) {
        const struct vector *v = cases + current;
        if (v->reset && open_with(names[v->domain]) != AI_OK) return false;
        if (!measure(v->input, current) || strcmp(reply, answers[v->action])) return false;
    }
    if (ctx[0] != 0xA5 || ctx[33] != 0xA5) return false;
    static char buf[162];
    memset(buf, 'a', 161);
    if (ai_Request(buf, reply, sizeof reply, NULL, NULL) != AI_ERR_ARGUMENT ||
        ai_Request(" ", reply, sizeof reply, NULL, NULL) != AI_ERR_ARGUMENT ||
        ai_Request("hi\t", reply, sizeof reply, NULL, NULL) != AI_ERR_ARGUMENT) return false;
    buf[160] = 0;
    static const char *const bad[] = {"AIWORDS", "AIMAT", "AIREDX"};
    for (uint8_t i = 0; i < 3; ++i)
        if (open_with(bad[i]) != AI_OK || ai_Request("hi", reply, sizeof reply, NULL, NULL) != AI_ERR_PACK)
            return false;
    if (open_with("AIMATHPACK") != AI_ERR_PACK || open_with(NULL) != AI_OK) return false;
    return measure(buf, COUNT) && !strcmp(reply, answers[0]) && ai_Close() == AI_OK;
}

int main(void) {
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_CPU, TIMER_NOINT, TIMER_UP);
    bool ok = check();
    timer_Disable(1);
    os_ClrHome();
    os_PutStrFull(ok ? "AIPROOF PASS" : "AIPROOF FAIL");
    if (ok) memcpy((char *)lcd_Ram + 320*240*2 - 13 - sizeof ticks, ticks, sizeof ticks);
    if (ok) memcpy((char *)lcd_Ram + 320*240*2 - 13, "AIPROOF PASS", 13);
    else {
        char *mark = (char *)lcd_Ram + 320*240*2 - 13;
        memcpy(mark, &current, sizeof current);
        mark[3] = status;
        memcpy(mark+4, reply, 9);
    }
    while (!os_GetCSC()) {}
    return 0;
}
#endif
