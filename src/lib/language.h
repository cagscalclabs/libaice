/* LANG is a separate archived AppVar, never a selectable LAIP head.
 * Resolve it on every request because FILEIOC pointers may move. */
static const uint8_t *lang, *reason;
static weight_index_t spelling, related_words;
static uint16_t reason_bytes, shared_bytes;
static const uint8_t *shared, *triggers;
static uint16_t lang_bytes, lang_rows, trigger_bytes;
static intent_hint_t prompt_hint;
static uint8_t explanation_start;
static uint24_t lang_start;
static char lang_topic[128], lang_verb[24];

#include "actions.h"

static void no_language(void) {
    spelling.count = related_words.count = 0;
    trigger_bytes = 0;
    action_model = NULL;
    reason = NULL;
    frame_action = ACT_OTHER;
    frame_topic[0] = 0;
}

static bool lang_open(void) {
    if (g_total_bytes < 338) return false;
    uint8_t tail[10];
    if (!chain_read(g_total_bytes-10, tail, sizeof tail)) return false;
    lang_rows = qa_word(tail+4);
    uint24_t size = 10u + 6u*lang_rows;
    if (size > g_total_bytes-328) return false;
    lang_start = g_total_bytes-size;
    uint8_t h = ti_Open("LANG", "r");
    if (!h) return false;
    lang_bytes = ti_GetSize(h);
    lang = ti_GetDataPtr(h);
    ti_Close(h);
    if (!lang || lang_bytes < 8 || memcmp(lang,"LNG7",4) || memcmp(lang+4,tail,4))
        return false;
    weight_open(&spelling,lang,&lang_bytes);
    if (lang_bytes < 8) return false;
    related_words.count = 0;
    trigger_bytes = 0;
    shared = NULL;
    uint16_t dictionary = 0;
    bool packed = lang_bytes >= 14 && !memcmp(lang+lang_bytes-4,"TRG2",4);
    if (packed || (lang_bytes >= 14 && !memcmp(lang+lang_bytes-4,"TRG1",4))) {
        uint16_t size = qa_word(lang+lang_bytes-6);
        if (size <= lang_bytes-14) {
            lang_bytes -= size+6;
            trigger_bytes = size;
            triggers = lang+lang_bytes;
            if (packed) {
                if (size < 260) return false;
                shared_bytes = qa_word(triggers);
                if (shared_bytes < 256 || shared_bytes > size-4) return false;
                dictionary = qa_word(triggers+2);
                shared = triggers+4;
                triggers = shared+shared_bytes;
                trigger_bytes -= shared_bytes+4;
            }
        }
    }
    if (pack_version == LAIP_VER_8 && g_hdr.n_open > 1 && g_hdr.n_open != dictionary)
        return false;
    action_model = NULL;
    sparse_size = 0;
    reason = NULL;
    h = ti_Open("REASON","r");
    if (h) {
        reason_bytes = ti_GetSize(h);
        const uint8_t *data = ti_GetDataPtr(h);
        if (data && reason_bytes >= 8 && !memcmp(data,"RSN7",4) && !memcmp(data+4,tail,4))
            reason = data;
        if (reason) weight_open(&related_words,reason,&reason_bytes);
        if (reason && reason_bytes >= 14 && !memcmp(reason+reason_bytes-4,"ACT2",4)) {
            uint16_t size = qa_word(reason+reason_bytes-6);
            if (size > 8*ACT_COUNT+2050 && size <= reason_bytes-14) {
                reason_bytes -= size+6;
                action_model = (const int8_t *)(reason+reason_bytes);
                sparse_size = size-8*ACT_COUNT-2050;
            } else reason = NULL;
        } else if (reason && reason_bytes >= 8+ACTION_SIZE &&
            !memcmp(reason+reason_bytes-4,"ACT1",4)) {
            reason_bytes -= ACTION_SIZE;
            action_model = (const int8_t *)(reason+reason_bytes);
        }
        ti_Close(h);
    }
    return true;
}

/* Longest learned frame wins. The unconsumed span is looked up using
 * the subject's normal index, including its spelling correction. */
static uint8_t lang_match(const uint8_t *table, uint16_t size, size_t n) {
    for (uint16_t i = 8; i < size;) {
        if (size-i < 3) return 0;
        uint8_t plan = table[i++], a = table[i++], b = table[i++];
        if (plan < 1 || plan > 11 || a+b > size-i) return 0;
        const uint8_t *frame = table+i;
        i += a+b;
        if (n <= a+b || memcmp(frame,lang_topic,a) ||
            memcmp(frame+a,lang_topic+n-b,b)) continue;
        size_t stop = n-b;
        if (plan == 7) {
            while (stop > a && lang_topic[stop-1] != ' ') --stop;
            if (stop <= a || n-stop >= sizeof lang_verb) continue;
            /* Longer descriptive prompts belong to the semantic ranker. */
            uint8_t words = 0;
            for (size_t k = a; k < stop; ++k) if (lang_topic[k]==' ') ++words;
            if (words > 3) continue;
            strcpy(lang_verb,lang_topic+stop);
            --stop;
        }
        lang_topic[stop] = 0;
        memmove(lang_topic,lang_topic+a,stop-a+1);
        return plan;
    }
    return 0;
}

static size_t lang_normalize(const char *prompt) {
    size_t n = 0;
    bool space = false;
    for (; *prompt; ++prompt) {
        char c = *prompt;
        if (c >= 'A' && c <= 'Z') c += 'a'-'A';
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '?') {
            space = n > 0;
            continue;
        }
        if (n+2 >= sizeof lang_topic) { lang_topic[0] = 0; return 0; }
        if (space) lang_topic[n++] = ' ';
        space = false;
        lang_topic[n++] = c;
    }
    lang_topic[n] = 0;
    return n;
}

static bool trigger_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

/* A phrase can vote once. Keep the strongest vote per action so overlapping
 * matches ("solve", "solve for", "solve for x") cannot swamp the network. */
static intent_hint_t score_triggers(const char *prompt) {
    intent_hint_t hint = {0};
    frame_action = ACT_OTHER;
    frame_size = 0;
    frame_topic[0] = 0;
    memset(preference,0,sizeof preference);
    explanation_start = 0;
    if (pack_version != LAIP_VER_8 || !trigger_bytes) return hint;
    size_t n = lang_normalize(prompt);
    while (n && (lang_topic[n-1] == '!' || lang_topic[n-1] == '.'))
        lang_topic[--n] = 0;
    uint8_t votes[3] = {0};
    uint8_t phrase[128], previous = 0;
    const uint8_t *p = triggers;
    uint16_t left = trigger_bytes;
    while (left >= 3) {
        uint8_t action = p[0], weight = p[1], len = p[2];
        left -= 3;
        p += 3;
        if (action >= 3) {
            uint8_t prefix = 0;
            if (len&128) {
                if (!left) break;
                prefix = *p++;
                --left;
                len &= 127;
            }
            if (!len || prefix > previous || prefix > len || len-prefix > left) break;
            memcpy(phrase+prefix,p,len-prefix);
            previous = len;
            if (action == 255) n = unwrap_request(phrase,len,weight,n);
            else action_frame(phrase,len,weight,action-3,n);
            p += len-prefix;
            left -= len-prefix;
            continue;
        }
        if (!len || len > left || weight > 31) break;
        if (weight > votes[action]) {
            for (size_t i = 0; i+len <= n; ++i) {
                if ((i && trigger_word(lang_topic[i-1])) || trigger_word(lang_topic[i+len])) continue;
                char var = 0;
                uint8_t j = 0;
                for (; j < len; ++j) {
                    char c = lang_topic[i+j];
                    if (p[j] == '#' && c >= 'a' && c <= 'z') var = c;
                    else if (p[j] != (uint8_t)c || p[j] == '#') break;
                }
                if (j == len) {
                    votes[action] = weight;
                    if (action == 0) hint.target = var;
                    if (action == 1 && lang_topic[i+len] == ' ') explanation_start = i+len+1;
                    break;
                }
            }
        }
        p += len;
        left -= len;
    }
    for (uint8_t i = 0; i < 3; ++i) {
        if (!votes[i]) continue;
        int adjusted = votes[i] + levels[0].adjustments[i];
        votes[i] = adjusted < 0 ? 0 : adjusted > 31 ? 31 : adjusted;
    }
    hint.math_bias = (int)votes[0] - votes[2];
    hint.explain = votes[1] >= 6;
    action_score(&hint);
    if (hint.explain && strchr(prompt,'='))
        hint.math_bias += votes[1] >= 6 ? votes[1]/4 : 2;
    return hint;
}

static uint8_t lang_parse(const char *prompt) {
    size_t n = lang_normalize(prompt);
    uint8_t action = reason ? lang_match(reason,reason_bytes,n) : 0;
    return action ? action : lang_match(lang,lang_bytes,n);
}

/* Each triple refers to spans in the decoded source. Never produce an
 * object from a different predicate, even for a confident topic match. */
static bool lang_render(uint24_t selected, uint8_t plan) {
    uint16_t lo = 0, hi = lang_rows;
    while (lo < hi) {
        uint16_t mid = lo+(hi-lo)/2;
        uint8_t r[6];
        if (!chain_read(lang_start+6u*mid,r,sizeof r)) return false;
        uint24_t offset = fact_offset(r);
        if (offset < selected) { lo = mid+1; continue; }
        if (offset > selected) { hi = mid; continue; }
        uint8_t v = r[3], o = r[4], end = r[5];
        char *s = g_reply_scratch;
        if (!v || v+1 >= o || o >= end || end > strlen(s)) return false;
        if (plan == 7) {
            size_t len = strlen(lang_verb);
            if (!len || (o-v-1 != len && !(o-v-2 == len && s[o-2]=='s')) ||
                memcmp(s+v,lang_verb,len)) break;
            memmove(s,s+o,end-o);
            end -= o;
            if (*s >= 'a' && *s <= 'z') *s -= 'a'-'A';
        }
        s[end] = '.';
        s[end+1] = 0;
        return true;
    }
    if (plan == 7) strcpy(g_reply_scratch,"That detail isn't in this pack.");
    return true;
}
