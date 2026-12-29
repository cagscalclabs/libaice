#ifdef CHECK_DAMAGE
// Runs against deliberately damaged AppVars built by host/damage.py.
#include <tice.h>
#include <string.h>
#include "../../src/libaice.h"

static char reply[AI_OUTPUT_CAPACITY];

static bool untouched(void) {
    for (size_t i = 0; i < sizeof reply; ++i)
        if (reply[i] != 0x5A) return false;
    return true;
}

int main(void) {
    uint8_t bad = 0;
    memset(reply, 0x5A, sizeof reply);
    if (ai_Init() != AI_OK) bad |= 1;
    // One flipped lexicon bit, a short file, another pack's bytes, no file.
    if (ai_Prompt("hello", reply, sizeof reply) != AI_ERR_MODEL || !untouched()) bad |= 2;
    if (ai_PromptEx("hello", reply, sizeof reply, "AIMATH") != AI_ERR_MODEL || !untouched()) bad |= 4;
    if (ai_PromptEx("hello", reply, sizeof reply, "AISCI") != AI_ERR_MODEL || !untouched()) bad |= 8;
    if (ai_PromptEx("hello", reply, sizeof reply, "AIRED") != AI_ERR_PACK || !untouched()) bad |= 16;
    // An intact pack still works, more times than there are file handles.
    for (uint8_t i = 0; i < 12; ++i)
        if (ai_PromptEx("hello", reply, sizeof reply, "AIEZ80") != AI_OK) bad |= 32;
    if (untouched() || ai_Close() != AI_OK) bad |= 64;
    os_ClrHome();
    os_PutStrFull(bad ? "AIDAMAGE FAIL" : "AIDAMAGE PASS");
    char *mark = (char *)lcd_Ram + 320*240*2 - 13;
    memcpy(mark, "AIPROOF PASS", 13);
    if (bad) mark[0] = bad;
    while (!os_GetCSC()) {}
    return 0;
}
#endif
