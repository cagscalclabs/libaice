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
    status = domain ? ai_PromptEx(input, reply, sizeof reply, names[domain])
                    : ai_Prompt(input, reply, sizeof reply);
    ticks[i] = timer_GetSafe(1, TIMER_UP) - start;
    return status == AI_OK;
}

static bool check(void) {
    static uint8_t ctx[34];
    memset(ctx, 0xA5, sizeof ctx);
    if (ai_InitEx(ctx+1, 32) != AI_OK) return false;
    for (current = 0; current < COUNT; current++) {
        const struct vector *v = cases + current;
        if (v->reset && ai_Forget() != AI_OK) return false;
        if (!measure(v->input, current) || strcmp(reply, answers[v->action])) return false;
    }
    if (ctx[0] != 0xA5 || ctx[33] != 0xA5) return false;
    static char buf[162];
    memset(buf, 'a', 161);
    if (ai_Prompt(buf, reply, sizeof reply) != AI_ERR_ARGUMENT ||
        ai_Prompt(" ", reply, sizeof reply) != AI_ERR_ARGUMENT ||
        ai_Prompt("hi\t", reply, sizeof reply) != AI_ERR_ARGUMENT) return false;
    buf[160] = 0;
    if (ai_PromptEx("hi", reply, sizeof reply, "AIWORDS") != AI_ERR_PACK ||
        ai_PromptEx("hi", reply, sizeof reply, "AIMAT") != AI_ERR_PACK ||
        ai_PromptEx("hi", reply, sizeof reply, "AIREDX") != AI_ERR_PACK) return false;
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
