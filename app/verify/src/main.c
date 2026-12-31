/* End-to-end CEmu verification harness for libAICE v8 Flash App + LibLoad stub. */
#include <libaice.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/lcd.h>
#include <sys/power.h>
#include <sys/timers.h>
#include <ti/vars.h>
#include <tice.h>

typedef struct {
    const char *q;
    const char *expected;
} test_case_t;

static const test_case_t CASES[] = {
    {
        "HOW MANY VARIABLES IN THE EQUATION 9x+7y",
        "2 variables (x, y) in 9x+7y. Note: without '=', it is an expression."
    },
    {
        "solve 3x+4=19",
        "3x+4=19 -> 3x=15 -> x=5."
    },
    {
        "hey there. whats up",
        "Hey! Not much, just running offline on your TI-84 Plus CE. What's up with you?"
    },
    {
        "what is the sun",
        "The Sun is a G-type main-sequence star at the center of our solar system."
    },
    {
        "how hot is the sun?",
        "The Sun makes energy by fusing hydrogen into helium, with a hot 5500 C surface 150 million km from Earth."
    },
    {
        "what is a black hole",
        "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon."
    },
    {
        "who won the 1998 world cup?",
        "I don't have information on that in my knowledge bank."
    },
};
#define N_CASES (sizeof(CASES) / sizeof(CASES[0]))

static char out_buf[AI_OUTPUT_CAPACITY];
static char log_buf[2500];
static char *const MARK_MEM = (char *)0xD52B00u;
static size_t log_pos = 0;
static uint16_t last_in_toks = 0;
static uint16_t last_out_toks = 0;
static uint32_t t_req0 = 0, t_in1 = 0, t_in_end = 0, t_out1 = 0;

static void log_add(const char *s) {
    size_t n = strlen(s);
    if (log_pos + n >= sizeof(log_buf) - 1) n = sizeof(log_buf) - 1 - log_pos;
    memcpy(log_buf + log_pos, s, n);
    log_pos += n;
    log_buf[log_pos] = '\0';
    memcpy((void *)0xD52000u, log_buf, log_pos + 1);
}

static void log_u24(uint24_t v) {
    char b[12];
    uint8_t i = 0;
    if (v == 0) b[i++] = '0';
    else {
        while (v) { b[i++] = (char)('0' + (v % 10u)); v /= 10u; }
    }
    char r[12];
    for (uint8_t j = 0; j < i; ++j) r[j] = b[i - 1 - j];
    r[i] = '\0';
    log_add(r);
}

static uint8_t on_prog(const ai_progress_t *p, void *u) {
    (void)u;
    uint32_t now = timer_Get(1);
    if (p->status == AI_STATUS_INPUT) {
        if (p->tokens_in == 1) t_in1 = now;
        t_in_end = now;
        last_in_toks = (uint16_t)p->tokens_in_total;
    }
    if (p->status == AI_STATUS_REPLY) {
        if (p->tokens_out == 1) t_out1 = now;
        last_out_toks = (uint16_t)p->tokens_out;
    }
    if (p->status == AI_STATUS_DONE) {
        last_out_toks = (uint16_t)p->tokens_out;
    }
    MARK_MEM[0] = 'S';
    MARK_MEM[1] = (char)('0' + (p->status & 7u));
    MARK_MEM[2] = 'I';
    MARK_MEM[3] = (char)('0' + ((p->tokens_in / 10u) % 10u));
    MARK_MEM[4] = (char)('0' + (p->tokens_in % 10u));
    MARK_MEM[5] = 'O';
    MARK_MEM[6] = (char)('0' + ((p->tokens_out / 10u) % 10u));
    MARK_MEM[7] = (char)('0' + (p->tokens_out % 10u));
    return 0;
}

static int run_tests(void);

static int relaunch_self(void *data, int retval) {
    (void)data;
    (void)retval;
    return run_tests();
}

int main(void) {
    return run_tests();
}

static int run_tests(void) {
    os_DisableAPD();
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_32K, TIMER_NOINT, TIMER_UP);

    uint24_t saved_ctrl = lcd_Control;
    memset((void *)0xD40000u, 0, 73728u);
    lcd_Control = (saved_ctrl & ~(uint24_t)0x0Eu) | 0x06u;

    log_pos = 0;
    log_buf[0] = '\0';
    memcpy(MARK_MEM, "AICERUN!", 8);

    ai_options_t opt;
    opt.size = sizeof opt;
    opt.mode = AI_MODE_CHAT;
    opt.context = AI_VRAM_CONTEXT; /* 0xD52C00, 76,800 B */
    opt.context_size = AI_GEN_CONTEXT;
    opt.pack = NULL;
    opt.reasoning = AI_REASONING_NORMAL;
    opt.seed = 0;

    uint8_t spd_before = *(volatile uint8_t *)0xF00001u;
    uint8_t fws_before = *(volatile uint8_t *)0xE00005u;
    boot_Set48MHzMode();
    uint8_t spd_after = *(volatile uint8_t *)0xF00001u;

    uint8_t rc = ai_Init(&opt);
    log_add("init="); log_u24(rc);
    log_add(" spd="); log_u24(spd_before); log_add("->"); log_u24(spd_after);
    log_add(" fws="); log_u24(fws_before); log_add("\n");
    if (rc == AI_ERR_NO_LANGUAGE) {
        if (os_ChkFindSym(OS_TYPE_PROT_PRGM, "AICEINST", NULL, NULL)) {
            memset((void *)0xD40000u, 0xFF, 73728u);
            lcd_Control = saved_ctrl;
            os_RunPrgm("AICEINST", NULL, 0, relaunch_self);
            return 0;
        }
        for (;;) {}
    }
    if (rc != AI_OK) {
        memcpy(MARK_MEM, "FAILINIT", 8);
        for (;;) {}
    }

    uint8_t pass = 0;
    for (size_t i = 0; i < N_CASES; ++i) {
        last_in_toks = 0;
        last_out_toks = 0;
        t_req0 = timer_Get(1);
        t_in1 = t_in_end = t_out1 = t_req0;
        rc = ai_Request(CASES[i].q, out_buf, sizeof out_buf, on_prog, NULL);
        uint32_t t_end = timer_Get(1);
        uint24_t dt_ms   = (uint24_t)((((t_end - t_req0) >> 5) * 1000UL) >> 10);
        uint24_t prep_ms = (uint24_t)((((t_in1 - t_req0) >> 5) * 1000UL) >> 10);
        uint24_t pre_ms  = (uint24_t)((((t_in_end - t_in1) >> 5) * 1000UL) >> 10);
        uint24_t dec_ms  = (uint24_t)((((t_end - t_in_end) >> 5) * 1000UL) >> 10);
        uint24_t tot = (uint24_t)last_in_toks + (uint24_t)last_out_toks;
        uint24_t mpt = tot ? (dt_ms / tot) : 0;
        bool ok = (rc == AI_OK && strcmp(out_buf, CASES[i].expected) == 0);
        if (ok) ++pass;
        log_add("["); log_u24((uint24_t)(i + 1)); log_add("] ");
        log_add(ok ? "OK " : "DIFF ");
        log_u24(dt_ms); log_add("ms [p1=");
        log_u24(prep_ms); log_add(" pre=");
        log_u24(pre_ms); log_add(" dec=");
        log_u24(dec_ms); log_add("] (");
        log_u24(last_in_toks); log_add("+"); log_u24(last_out_toks);
        log_add("t, "); log_u24(mpt); log_add("ms/t) A=");
        log_add(out_buf); log_add("\n");
    }

    uint8_t sc = ai_SaveContext("AICEVSV");
    uint8_t lc = (sc == AI_OK) ? ai_LoadContext("AICEVSV") : 99;
    log_add("Save="); log_u24(sc);
    log_add(" Load="); log_u24(lc);
    log_add(" PASS="); log_u24(pass);
    log_add("/"); log_u24(N_CASES); log_add("\n");
    ai_Close();

    bool all_ok = (pass == N_CASES && sc == AI_OK && lc == AI_OK);
    memcpy(MARK_MEM, all_ok ? "AICEPASS" : "AICEFAIL", 8);
    for (;;) {}
    return 0;
}
