#include <fileioc.h>
#include <tice.h>
#include <string.h>
#include "../../src/libaice.h"

static unsigned char guarded[130];
static unsigned step;
static const char pass[] = "AISMOKE PASS";
extern void snapshot(void);
volatile unsigned int saved_sp, saved_ix;

#define OUT ((char *)&guarded[1])
#define P(input, cap) ai_Request((input), OUT, (cap), NULL, NULL)

// Callback probe: counts calls, checks the progress block, optionally stops
// the reply or tries a nested call (which must be refused).
static struct { uint8_t replies, done, stop, nested, bad; } cb;
static uint8_t probe(const ai_progress_t *p, void *user) {
    if (user != &cb || p->size != sizeof(ai_progress_t)) cb.bad = 1;
    if (cb.nested && (ai_Forget() != AI_ERR_BUSY || ai_Init(NULL) != AI_ERR_BUSY)) cb.bad = 1;
    if (p->status == AI_STATUS_REPLY) {
        ++cb.replies;
        if (p->text != OUT || p->text_len != strlen(OUT) || p->bytes_out != p->text_len) cb.bad = 1;
    } else if (p->status == AI_STATUS_DONE) {
        ++cb.done;
    } else {
        cb.bad = 1;
    }
    return cb.stop;
}

static uint8_t init_with(uint8_t size, uint8_t mode, void *ctx, size_t bytes, uint8_t level) {
    ai_options_t o = { size, mode, ctx, bytes, NULL, level, 0 };
    return ai_Init(&o);
}

int main(void) {
    unsigned int sp, ix;
    unsigned char failures = 0;
    char fresh[128];
    memset(guarded, 0xA5, sizeof guarded);
    snapshot();
    sp = saved_sp;
    ix = saved_ix;
    for (int round = 0; round < 2; ++round) {
        if (ai_Close() != AI_OK) failures |= 1;
        if (P("Hello", 128) != AI_ERR_NOT_INITIALIZED ||
            ai_SetDirections("x") != AI_ERR_NOT_INITIALIZED) failures |= 4;
        // Options: unknown sizes, modes and levels are refused.
        if (init_with(3, AI_MODE_CHAT, NULL, 0, AI_REASONING_MINIMAL) != AI_ERR_ARGUMENT ||
            init_with(sizeof(ai_options_t), AI_MODE_JSON, NULL, 0, AI_REASONING_MINIMAL) != AI_ERR_MODE ||
            init_with(sizeof(ai_options_t), AI_MODE_CHAT, NULL, 0, AI_REASONING_HIGH) != AI_ERR_MODE ||
            init_with(sizeof(ai_options_t), AI_MODE_CHAT, NULL, 0, AI_REASONING_NORMAL) != AI_ERR_CAPACITY)
            failures |= 2;
        if (P("Hello", 128) != AI_ERR_NOT_INITIALIZED) failures |= 2;
        if (ai_Init(NULL) != AI_OK) failures |= 2;
        if (ai_Init(NULL) != AI_OK) failures |= 2;
        if (P("Hello", 1) != AI_ERR_CAPACITY) failures |= 4;
        for (size_t i = 0; i < sizeof guarded; ++i)
            if (guarded[i] != 0xA5) failures |= 8;
        if (P(NULL, 128) != AI_ERR_ARGUMENT ||
            ai_Request("hi", NULL, 128, NULL, NULL) != AI_ERR_ARGUMENT ||
            P("", 128) != AI_ERR_ARGUMENT ||
            ai_Request("hi", (char *)0xFFFFFE, 128, NULL, NULL) != AI_ERR_ARGUMENT) failures |= 4;
        const char expected[] = "What would you like to practice?";
        if (P("Hello", sizeof expected) != AI_OK ||
            memcmp(OUT, expected, sizeof expected) ||
            guarded[0] != 0xA5 || guarded[sizeof expected+1] != 0xA5) failures |= 8;
        memset(guarded, 0xA5, sizeof guarded);
        if (ai_Forget() != AI_OK) failures |= 16;
        // A failed first hint must leave the next successful call at the start.
        if (P("solve", 1) != AI_ERR_CAPACITY ||
            P("solve", 128) != AI_OK ||
            strcmp(OUT, "What are you trying to isolate?") ||
            P("i tried that", 128) != AI_OK ||
            strcmp(OUT, "Which part of your approach felt uncertain?"))
            failures |= 16;
        // Save after the first hint, continue, then load and get the same reply.
        if (P("solve", 128) != AI_OK || ai_SaveContext("AISAVE") != AI_OK ||
            P("i tried that", 128) != AI_OK) { failures |= 128; if (!step) step = __LINE__; }
        strcpy(fresh, OUT);
        if (P("thanks", 128) != AI_OK || ai_LoadContext("AISAVE") != AI_OK ||
            P("i tried that", 128) != AI_OK || strcmp(OUT, fresh)) { failures |= 128; if (!step) step = __LINE__; }
        // Names are checked; only saves are replaced; damage and missing are refused.
        uint8_t other = ti_Open("NOTSAVE", "w");
        if (other) { ti_Write("data", 4, 1, other); ti_Close(other); }
        if (ai_SaveContext("9BAD") != AI_ERR_ARGUMENT || ai_SaveContext("TOOLONGNM") != AI_ERR_ARGUMENT ||
            ai_SaveContext(NULL) != AI_ERR_ARGUMENT || ai_SaveContext("NOTSAVE") != AI_ERR_STORAGE ||
            ai_LoadContext("NOTSAVE") != AI_ERR_STORAGE || ai_LoadContext("MISSING") != AI_ERR_STORAGE ||
            ai_SaveContext("AISAVE") != AI_OK) { failures |= 128; if (!step) step = __LINE__; }
        uint8_t f = ti_Open("AISAVE", "r+");
        if (!f || ti_Seek(12, SEEK_SET, f) == EOF || ti_PutC('x', f) == EOF) { failures |= 128; if (!step) step = __LINE__; }
        if (f) ti_Close(f);
        if (ai_LoadContext("AISAVE") != AI_ERR_STORAGE) { failures |= 128; if (!step) step = __LINE__; }
        ti_Delete("AISAVE");
        ti_Delete("NOTSAVE");
        // An existing AppVar is replaced only if it is a save: a library such
        // as GRAPHX (when present) is refused and left exactly as it was ...
        uint8_t g = ti_Open("GRAPHX", "r");
        if (g) {
            uint16_t size = ti_GetSize(g);
            unsigned char head[8];
            memcpy(head, ti_GetDataPtr(g), sizeof head);
            ti_Close(g);
            if (ai_SaveContext("GRAPHX") != AI_ERR_STORAGE) { failures |= 128; if (!step) step = __LINE__; }
            g = ti_Open("GRAPHX", "r");
            if (!g || ti_GetSize(g) != size || memcmp(head, ti_GetDataPtr(g), sizeof head))
                { failures |= 128; if (!step) step = __LINE__; }
            if (g) ti_Close(g);
        }
        // ... while an earlier save is overwritten, and still loads.
        ti_Delete("CtxSav1");
        if (ai_SaveContext("CtxSav1") != AI_OK || P("thanks", 128) != AI_OK ||
            ai_SaveContext("CtxSav1") != AI_OK || ai_LoadContext("CtxSav1") != AI_OK)
            { failures |= 128; if (!step) step = __LINE__; }
        // The temporary name follows the same rule: a foreign LAICTMP stays.
        other = ti_Open("LAICTMP", "w");
        if (other) { ti_Write("data", 4, 1, other); ti_Close(other); }
        if (ai_SaveContext("CtxSav1") != AI_ERR_STORAGE) { failures |= 128; if (!step) step = __LINE__; }
        other = ti_Open("LAICTMP", "r");
        if (!other || ti_GetSize(other) != 4 || memcmp(ti_GetDataPtr(other), "data", 4))
            { failures |= 128; if (!step) step = __LINE__; }
        if (other) ti_Close(other);
        ti_Delete("LAICTMP");
        if (ai_LoadContext("CtxSav1") != AI_OK) { failures |= 128; if (!step) step = __LINE__; }
        ti_Delete("CtxSav1");
        // ai_Init again starts a new conversation: same reply as a fresh session.
        if (ai_Init(NULL) != AI_OK || P("i tried that", 128) != AI_OK) failures |= 16;
        strcpy(fresh, OUT);
        if (ai_Close() != AI_OK || ai_Init(NULL) != AI_OK || P("i tried that", 128) != AI_OK ||
            strcmp(OUT, fresh)) failures |= 16;
        // Directions: stored, bounded, printable.
        char longer[162];
        memset(longer, 'a', 161);
        longer[161] = 0;
        if (ai_SetDirections("Explain each step.") != AI_OK || ai_SetDirections(NULL) != AI_OK ||
            ai_SetDirections(longer) != AI_ERR_ARGUMENT || ai_SetDirections("tab\there") != AI_ERR_ARGUMENT)
            failures |= 64;
        // Callback: one REPLY with the whole text, then DONE; nested calls refused; stop.
        memset(&cb, 0, sizeof cb);
        cb.nested = 1;
        if (ai_Request("Hello", OUT, 128, probe, &cb) != AI_OK ||
            cb.replies != 1 || cb.done != 1 || cb.bad) failures |= 64;
        memset(&cb, 0, sizeof cb);
        cb.stop = 1;
        if (ai_Request("Hello", OUT, 128, probe, &cb) != AI_ERR_CANCELLED ||
            cb.replies != 1 || cb.done != 0 || cb.bad) failures |= 64;
        memset(guarded, 0xA5, sizeof guarded);
        if (ai_Close() != AI_OK) failures |= 1;
        snapshot();
        if (sp != saved_sp || ix != saved_ix) failures |= 32;
    }
    os_ClrHome();
    os_PutStrFull(failures ? "AISMOKE FAIL" : pass);
    // Stable marker for CEmu at the bottom of the display.
    if (failures) ((volatile unsigned char *)lcd_Ram)[320*240*2 - sizeof pass] = failures, ((volatile unsigned char *)lcd_Ram)[320*240*2 - sizeof pass + 1] = step;
    if (!failures) memcpy((char *)lcd_Ram + 320*240*2 - sizeof pass, pass, sizeof pass);
    while (!os_GetCSC()) {}
    return 0;
}
