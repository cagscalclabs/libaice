#include <tice.h>
#include <string.h>
#include "../../src/libaice.h"

static unsigned char guarded[130];
static const char pass[] = "AISMOKE PASS";
extern void snapshot(void);
volatile unsigned int saved_sp, saved_ix;

int main(void) {
    unsigned int sp, ix;
    unsigned char failures = 0;
    memset(guarded, 0xA5, sizeof guarded);
    snapshot();
    sp = saved_sp;
    ix = saved_ix;
    for (int round = 0; round < 2; ++round) {
        if (ai_Close() != AI_OK) failures |= 1;
        if (ai_Prompt("Hello", (char *)&guarded[1], 128) != AI_ERR_NOT_INITIALIZED)
            failures |= 4;
        if (ai_Init() != AI_OK) failures |= 2;
        if (ai_Init() != AI_OK) failures |= 2;
        if (ai_Prompt("Hello", (char *)&guarded[1], 1) != AI_ERR_CAPACITY)
            failures |= 4;
        for (size_t i = 0; i < sizeof guarded; ++i)
            if (guarded[i] != 0xA5) failures |= 8;
        if (ai_Prompt(NULL, (char *)&guarded[1], 128) != AI_ERR_ARGUMENT ||
            ai_Prompt("hi", NULL, 128) != AI_ERR_ARGUMENT ||
            ai_Prompt("", (char *)&guarded[1], 128) != AI_ERR_ARGUMENT ||
            ai_Prompt("hi", (char *)0xFFFFFE, 128) != AI_ERR_ARGUMENT) failures |= 4;
        const char expected[] = "What would you like to practice?";
        if (ai_Prompt("Hello", (char *)&guarded[1], sizeof expected) != AI_OK ||
            memcmp(&guarded[1], expected, sizeof expected) ||
            guarded[0] != 0xA5 || guarded[sizeof expected+1] != 0xA5) failures |= 8;
        memset(guarded, 0xA5, sizeof guarded);
        if (ai_Forget() != AI_OK) failures |= 16;
        // A failed first hint must leave the next successful call at the start.
        if (ai_Prompt("solve", (char *)&guarded[1], 1) != AI_ERR_CAPACITY ||
            ai_Prompt("solve", (char *)&guarded[1], 128) != AI_OK ||
            strcmp((char *)&guarded[1], "What are you trying to isolate?") ||
            ai_Init() != AI_OK ||
            ai_Prompt("i tried that", (char *)&guarded[1], 128) != AI_OK ||
            strcmp((char *)&guarded[1], "Which part of your approach felt uncertain?"))
            failures |= 16;
        memset(guarded, 0xA5, sizeof guarded);
        if (ai_Close() != AI_OK) failures |= 1;
        snapshot();
        if (sp != saved_sp || ix != saved_ix) failures |= 32;
    }
    os_ClrHome();
    os_PutStrFull(failures ? "AISMOKE FAIL" : pass);
    // Stable marker for CEmu at the bottom of the display.
    if (failures) ((volatile unsigned char *)lcd_Ram)[320*240*2 - sizeof pass] = failures;
    if (!failures) memcpy((char *)lcd_Ram + 320*240*2 - sizeof pass, pass, sizeof pass);
    while (!os_GetCSC()) {}
    return 0;
}
