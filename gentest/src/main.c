// CE check of the generative engine against host/lm/intref.py (gen_expect.py).
#include <tice.h>
#include <string.h>
#include <sys/timers.h>
#include "../../src/libaice.h"
#include "expect.h"

static uint8_t ram[31744];
static char out[GEN_CAP];
static struct {
    uint32_t status;        // bit 0 done, 1 start failed, 2+2i reply i failed, 3+2i state i differs,
                            // 30 a bad subject pack was accepted, 31 save/load
                            // round trip failed (code in pad)
    uint32_t cycles;        // all replies
    uint32_t steps, logits; // work done, from the host
    uint8_t start_code, fail_case, fail_code, pad;
    char reply[GEN_CAP];    // first failing reply, else the last one
    int8_t state[192];
    uint32_t prof[8];       // GEN_PROFILE builds: cycles per kernel
} r;
const int8_t *ai_GenState(void);   // test builds only
void ai_TestKey(const void *pk);   // test builds only
#ifdef GEN_PROFILE
uint32_t *ai_GenProfile(void);
#endif

// Streaming check: every REPLY piece is final text already in output, the
// pieces concatenate to the reply, and INPUT counts up to its total.
static char streamed[GEN_CAP];
static struct { size_t len, inputs; uint8_t bad, done; } st;
static uint8_t stream(const ai_progress_t *p, void *user) {
    if (user != &st) st.bad |= 1;
    if (p->status == AI_STATUS_INPUT) {
        if (p->tokens_in != ++st.inputs || p->tokens_in > p->tokens_in_total) st.bad |= 2;
    } else if (p->status == AI_STATUS_REPLY) {
        if (p->text != out + st.len || p->bytes_out != st.len + p->text_len ||
            p->text[p->text_len] != 0 || st.len + p->text_len >= GEN_CAP) st.bad |= 4;
        else memcpy(streamed + st.len, p->text, p->text_len);
        st.len += p->text_len;
    } else if (p->status == AI_STATUS_DONE) {
        if (st.inputs != p->tokens_in_total || p->bytes_out != st.len) st.bad |= 8;
        ++st.done;
    }
    return 0;
}

// The block is rewritten after every case, so a hang still shows progress.
static void report(void) {
    char *mark = (char *)lcd_Ram + 320 * 240 * 2 - 11;
    memcpy(mark - sizeof r, &r, sizeof r);
    memcpy(mark, "AIGEN DONE", 11);
}

int main(void) {
    os_ClrHome();
    r.steps = GEN_STEPS;
    r.logits = GEN_LOGITS;
    r.fail_case = 255;
    report();
#ifdef GEN_PACK
    // Refused: no such pack, the language pack as a subject pack, and a
    // subject pack bound to another AILANG (AIOTHER, made by gen_expect.py).
    // Dev builds: the signed pack is refused until the test key is
    // installed, and AIBADSIG (body edited after signing) and AIBADKEY
    // (signed by the test key, claiming a built-in one) are refused after.
#ifdef GEN_DEV
    static const char *const bad[] = { "NOPACK", "AILANG", "AIOTHER", "AISUBJ", "AIBADSIG", "AIBADKEY" };
#else
    static const char *const bad[] = { "NOPACK", "AILANG", "AIOTHER" };
#endif
    for (uint8_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
#ifdef GEN_DEV
        if (i == 4) ai_TestKey(gen_testkey);
#endif
        ai_options_t b = { sizeof b, AI_MODE_CHAT, ram, sizeof ram, bad[i], AI_REASONING_NORMAL, GEN_SEED };
        if (ai_Init(&b) != AI_ERR_PACK) r.status |= 1ul << 30;
    }
    ai_options_t o = { sizeof o, AI_MODE_CHAT, ram, sizeof ram, GEN_PACK, AI_REASONING_NORMAL, GEN_SEED };
#else
    ai_options_t o = { sizeof o, AI_MODE_CHAT, ram, sizeof ram, NULL, AI_REASONING_NORMAL, GEN_SEED };
#endif
    r.start_code = ai_Init(&o);
#ifdef GEN_DIRS
    if (!r.start_code) r.start_code = ai_SetDirections(GEN_DIRS);
#endif
    if (r.start_code) r.status |= 2;
    report();
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_CPU, TIMER_NOINT, TIMER_UP);
    for (uint8_t i = 0; !r.start_code && i < GEN_CASES; ++i) {
        uint32_t t = timer_GetSafe(1, TIMER_UP);
        memset(&st, 0, sizeof st);
        memset(streamed, 0, sizeof streamed);
        uint8_t code = ai_Request(gen_prompts[i], out, GEN_CAP, stream, &st);
        if (!code && (st.bad || st.done != 1 || strcmp(streamed, out))) code = 100 + st.bad;
        r.cycles += timer_GetSafe(1, TIMER_UP) - t;
        const int8_t *h = ai_GenState();
        bool bad_text = code || strcmp(out, gen_replies[i]);
        bool bad_state = memcmp(h, gen_states[i], 192);
        if (bad_text) r.status |= 4u << (2 * i);
        if (bad_state) r.status |= 8u << (2 * i);
        if (r.fail_case == 255 || !(bad_text || bad_state)) {
            memcpy(r.reply, out, GEN_CAP);
            memcpy(r.state, h, 192);
        }
        if ((bad_text || bad_state) && r.fail_case == 255) { r.fail_case = i; r.fail_code = code; }
        if (i == 0 && GEN_CASES > 1 && (r.pad = ai_SaveContext("AIGENSV"))) r.status |= 1ul << 31;
        report();
        os_PutStrFull(gen_prompts[i]);
        os_NewLine();
        os_PutStrFull(code ? "(error)" : out);
        os_NewLine();
    }
    timer_Disable(1);
    // Back to the state after case 0: case 1 must come out the same again.
    if (!r.start_code && GEN_CASES > 1 && !(r.status & (1ul << 31))) {
        uint8_t code = ai_LoadContext("AIGENSV");
        if (!code) code = ai_Request(gen_prompts[1], out, GEN_CAP, NULL, NULL);
        if (!code && (strcmp(out, gen_replies[1]) || memcmp(ai_GenState(), gen_states[1], 192))) code = 200;
        if (code) { r.status |= 1ul << 31; r.pad = code; }
    }
#ifdef GEN_PROFILE
    memcpy(r.prof, ai_GenProfile(), sizeof r.prof);
#endif
    r.status |= 1;
    report();
    while (!os_GetCSC()) {}
    return 0;
}
