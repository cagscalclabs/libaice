/* Input features shared by the host trainer and CE inference. Text is lowercase.
 * Hash letter trigrams within words (including boundaries), then add eight
 * structural signals. No command vocabulary is required. */
#define INTENT_INPUTS 264
#define INTENT_HIDDEN 6

static void intent_features(const char *p, uint8_t *x) {
    memset(x,0,INTENT_INPUTS);
    unsigned words = 0;
    while (*p) {
        if (is_al(*p)) {
            const char *start = p;
            while (is_al(*p)) ++p;
            if (p-start == 1) { x[256] = 3; continue; }
            ++words;
            uint8_t a = 0, b = *start++;
            do {
                uint8_t c = start == p ? 0 : *start;
                x[(uint8_t)(a*37u + b*17u + c)] = 1;
                a = b;
                b = c;
            } while (start++ != p);
            continue;
        }
        if (*p == '=') x[257] = 4;
        else if (is_dg(*p)) x[258] = 3;
        else if (*p == '(' || *p == ')') x[259] = 2;
        else if (is_op(*p)) x[260] = 3;
        else if (*p == '?') x[261] = 1;
        ++p;
    }
    x[262] = words == 0 ? 3 : 0;
    x[263] = words > 6 ? 2 : 0;
}

#ifndef INTENT_TRAIN
#include "intent_weights.h"

static bool calculation_intent(const char *text, int8_t bias) {
    /* A calculation needs mathematical syntax. Avoid the network cost for
       plain text and let the subject reader handle it directly. */
    const char *p = text;
    while (*p && !is_op(*p)) ++p;
    if (!*p) return false;
    uint8_t x[INTENT_INPUTS];
    intent_features(text,x);
    int h[INTENT_HIDDEN];
    for (unsigned j=0; j<INTENT_HIDDEN; ++j) h[j] = intent_bias[j];
    for (unsigned i=0; i<INTENT_INPUTS; ++i) {
        if (!x[i]) continue;
        for (unsigned j=0; j<INTENT_HIDDEN; ++j)
            h[j] += (int)intent_weights[i][j]*x[i];
    }
    long score = intent_threshold;
    for (unsigned j=0; j<INTENT_HIDDEN; ++j)
        if (h[j] > 0) score += (long)h[j]*intent_output[j];
    /* One phrase point is 2048 units in the quantized output scale. */
    return score + 2048L*bias > 0;
}
#endif
