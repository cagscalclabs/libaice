/* LANG is a separate archived AppVar, never a selectable LAIP head.
 * Resolve it on every request because FILEIOC pointers may move. */
static const uint8_t *lang, *reason;
static uint16_t reason_bytes;
static uint16_t lang_bytes, lang_rows;
static uint32_t lang_start;
static char lang_topic[128], lang_verb[24];

static bool lang_open(void) {
    if (g_total_bytes < 338) return false;
    uint8_t tail[10];
    if (!chain_read(g_total_bytes-10, tail, sizeof tail)) return false;
    lang_rows = qa_word(tail+4);
    uint32_t size = 10UL + 6UL*lang_rows;
    if (size > g_total_bytes-328) return false;
    lang_start = g_total_bytes-size;
    uint8_t h = ti_Open("LANG", "r");
    if (!h) return false;
    lang_bytes = ti_GetSize(h);
    lang = ti_GetDataPtr(h);
    ti_Close(h);
    if (!lang || lang_bytes < 8 || memcmp(lang,"LNG7",4) || memcmp(lang+4,tail,4))
        return false;
    reason = NULL;
    h = ti_Open("REASON","r");
    if (h) {
        reason_bytes = ti_GetSize(h);
        const uint8_t *data = ti_GetDataPtr(h);
        if (data && reason_bytes >= 8 && !memcmp(data,"RSN7",4) && !memcmp(data+4,tail,4))
            reason = data;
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

static uint8_t lang_parse(const char *prompt) {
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
    uint8_t action = reason ? lang_match(reason,reason_bytes,n) : 0;
    return action ? action : lang_match(lang,lang_bytes,n);
}

/* Each triple refers to spans in the decoded source. Never produce an
 * object from a different predicate, even for a confident topic match. */
static bool lang_render(uint32_t selected, uint8_t plan) {
    uint16_t lo = 0, hi = lang_rows;
    while (lo < hi) {
        uint16_t mid = lo+(hi-lo)/2;
        uint8_t r[6];
        if (!chain_read(lang_start+6UL*mid,r,sizeof r)) return false;
        uint32_t offset = fact_offset(r);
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
