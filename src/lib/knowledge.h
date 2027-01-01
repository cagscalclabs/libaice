/* LAIP 5. Included after the shared tokenizer and chain reader in hypernet.c.
 * Walk the two variable-length tables sequentially, even across AppVars. */
typedef struct {
    const uint8_t *ptr;
    uint16_t left;
    uint8_t segment;
} qa_cursor_t;

static const uint8_t *qa_take(qa_cursor_t *c, uint8_t n) {
    if (n <= c->left) {
        const uint8_t *p = c->ptr;
        c->ptr += n;
        c->left -= n;
        return p;
    }
    /* Records are at most 24 bytes, except the initial 328-byte skip
       which is handled separately. */
    for (uint8_t i = 0; i < n; ++i) {
        while (!c->left) {
            if (c->segment == g_n_segs) return NULL;
            chain_seg_t *s = &g_segs[c->segment++];
            c->ptr = s->payload;
            c->left = s->part_bytes;
        }
        row_scratch[i] = *c->ptr++;
        --c->left;
    }
    return row_scratch;
}

static uint16_t qa_word(const uint8_t *p) {
    return p[0] | ((uint16_t)p[1] << 8);
}

/* One insertion, deletion, substitution or adjacent transposition. */
static bool qa_near(const char *a, int m, const uint8_t *b, int n) {
    if (m < 5 || n < 5 || m > n+1 || n > m+1) return false;
    int i = 0;
    while (i < m && i < n && a[i] == b[i]) ++i;
    if (i == m || i == n) return true;
    if (m == n && i+1 < m && a[i] == b[i+1] && a[i+1] == b[i])
        return !memcmp(a+i+2, b+i+2, m-i-2);
    /* An insertion consumes a byte only in the longer word. Compare
       the entire remaining suffix of the shorter one, including its tail. */
    return !memcmp(a+i+(m>=n), b+i+(n>=m), (m<n ? m : n)-i-(m==n));
}

static bool qa_expand(uint24_t pos, size_t len) {
    uint8_t depth = 0;
    while (pos < g_total_bytes || depth) {
        uint8_t x = depth ? row_scratch[--depth] : chain_u8(pos++);
        if (!x) {
            g_reply_scratch[len] = 0;
            return len != 0;
        }
        while (x >= 128) {
            const uint8_t *pair = g_hdr.exp_lut + 2u*(x-128u);
            if (!pair[0] || !pair[1] || pair[0] >= x || pair[1] >= x ||
                depth >= sizeof row_scratch) return false;
            row_scratch[depth++] = pair[1];
            x = pair[0];
        }
        if (len >= sizeof g_reply_scratch - 1) return false;
        g_reply_scratch[len++] = x;
    }
    return false;
}

static bool qa_decode(uint24_t pos) {
    return qa_expand(pos, 0);
}

#include "semantic.h"

#define TOPIC_PLAN 12

static bool knowledge_plan(const char *prompt, uint8_t plan) {
    bool greet;
    uint8_t count = extract_prompt_kws(prompt, &greet);
    strcpy(g_reply_scratch, greet ? "Ready! Ask me a question." : "No matching entry in this pack.");
    bool semantic = pack_version >= LAIP_VER_6;
    requested_field = qa_detail;
    /* A general why question may ask about a cause, not an object's purpose.
       Keep the source explanation unless the user asks why to use it. */
    if (semantic && !requested_field && qa_intent == 2 &&
        (!count || str_eq(prompt_kw[0], "use"))) requested_field = 1;
    bool follow = semantic && requested_field && previous_fact != NO_FACT &&
        (!count || (count == 1 && qa_detail));
    if (!count && !follow && pack_version < LAIP_VER_7) return true;

    uint8_t hdr[4];
    if (!chain_read(64, hdr, 4)) return false;
    uint16_t words = qa_word(hdr), rows = qa_word(hdr+2);
    if (!words || !rows || g_segs[0].part_bytes < 328) return false;
    qa_cursor_t c = {g_segs[0].payload+328, g_segs[0].part_bytes-328, 1};
    bool compact = pack_version == LAIP_VER_8 && g_hdr.n_open;
    bool narrow = compact && words < 256;
    uint16_t ids[12] = {0};
    uint8_t lens[12], weight[12] = {0}, state[12] = {0};
    for (uint8_t k = 0; k < count; ++k) lens[k] = strlen(prompt_kw[k]);
    for (uint16_t j = 0; j < words; ++j) {
        const uint8_t *p = qa_take(&c, 2);
        if (!p || !p[1] || p[1] > 15) return false;
        uint8_t n = p[0], importance = p[1];
        if (n&128) {
            if (!compact || g_hdr.n_open == 1 || !shared) return false;
            uint16_t off = qa_word(shared+2*(n&127));
            if (off >= shared_bytes-256) return false;
            p = shared+256+off;
            n = *p++;
            if (n > shared_bytes-257-off) return false;
        } else {
            if (!n || n > 23) return false;
            p = qa_take(&c,n);
        }
        if (!p || !n || n > 23) return false;
        for (uint8_t k = 0; k < count; ++k) {
            if (state[k] == 3) continue;
            if (lens[k] == n && !memcmp(prompt_kw[k], p, n)) state[k] = 3;
            else if (qa_near(prompt_kw[k], lens[k], p, n)) {
                if (state[k]) { state[k] = 2; continue; }
                state[k] = 1;
            } else continue;
            ids[k] = j+1;
            weight[k] = importance;
        }
    }
    uint16_t cues = 0;
    if (semantic && requested_field) {
        static const char *const markers[] = {
            "work","works","use","purpose","example","examples","related","summary",NULL
        };
        for (uint8_t k = 0; k < count; ++k)
            if (word_in_list(prompt_kw[k], markers)) cues |= 1u << k;
    }
    bool unknown = false;
    for (uint8_t k = 0; k < count; ++k)
        if (!state[k] || state[k] == 2) unknown = true;
    if (unknown && !semantic) return true;

    int best = -1;
    uint24_t selected = 0;
    bool tie = false;
    for (uint16_t j = 0; j < rows; ++j) {
        const uint8_t *p = qa_take(&c, compact ? 3 : 4);
        if (!p) return false;
        uint8_t n = p[0] & 15, intent = p[0] >> 4;
        uint24_t offset = qa_word(p+1);
        if (!compact) offset |= (uint24_t)p[3] << 16;
        if (!n || n > 12 || intent > 4) return false;
        p = qa_take(&c, narrow ? n : n*2);
        if (!p) return false;
        if (follow) continue;
        if (unknown && !cues) continue;
        uint8_t hits = 0, relevance = 0;
        bool ordered = n == count;
        uint16_t used = 0;
        for (uint8_t i = 0; i < n; ++i) {
            uint16_t id = narrow ? p[i] : qa_word(p+2*i);
            for (uint8_t k = 0; k < count; ++k) {
                if (state[k] == 2 || id != ids[k] || (used & (1u << k))) continue;
                used |= 1u << k;
                ++hits;
                relevance += weight[k];
                if (k != i) ordered = false;
                break;
            }
        }
        /* Require all short-query terms and substantial coverage both ways.
           Never infer a general definition from one word in a longer question. */
        bool named = cues && n == hits && (used | cues) == ((1u << count)-1);
        if (!named && (unknown || !hits || hits*3 < count*2 || hits*2 < n ||
                       (count == 1 && n != 1))) continue;
        int score = 64*hits + relevance - 12*(n-hits) +
                    8*(intent == qa_intent) + 4*ordered;
        if (plan == TOPIC_PLAN && ordered && hits == count)
            score += 900 + interpretation_score(intent,offset);
        else if (semantic && ordered && hits == count && intent == qa_intent) score += 1024;
        else if (pack_version == LAIP_VER_8)
            score += interpretation_score(intent,offset);
        if (score > best) {
            best = score;
            selected = offset;
            tie = false;
        } else if (score == best && selected != offset) tie = true;
    }
    if (pack_version >= LAIP_VER_7 && !plan && best < 1024) {
        /* Never override an indexed exact match. Use the captured span
           as a fresh query, keeping the signed question-type preference. */
        if (pack_version == LAIP_VER_8 && frame_topic[0] && prompt != frame_topic &&
            frame_action != ACT_COMPARE && frame_action != ACT_SOLVE &&
            frame_action != ACT_CALCULATE) {
            return knowledge_plan(frame_topic, TOPIC_PLAN);
        }
        uint8_t action = lang_parse(prompt);
        /* A pack has no live local data or historical attribution unless
           the author provided an explicit indexed answer. */
        if (action == 11 || (!action && reason && best < 0 &&
            strstr(lang_topic,"most popular ") && strstr(lang_topic," my "))) {
            previous_fact = NO_FACT;
            return true;
        }
        if (action) {
            if (str_eq(lang_topic, "it") || str_eq(lang_topic, "that")) {
                if (previous_fact == NO_FACT) return true;
                requested_field = action;
                return concept_reply(g_segs[c.segment-1].stream_start +
                    g_segs[c.segment-1].part_bytes - c.left, previous_fact, 0);
            }
            return knowledge_plan(lang_topic, action);
        }
    }
    if (!count && !follow) return true;
    if (tie) previous_fact = NO_FACT;
    if (tie) strcpy(g_reply_scratch, "Several entries match. Can you be more specific?");
    if (tie || (best < 0 && !semantic)) return true;
    uint24_t pool = g_segs[c.segment-1].stream_start +
                    g_segs[c.segment-1].part_bytes - c.left;
    if (semantic) {
        if (pack_version == LAIP_VER_8 && best >= 0) {
            level_score = (plan == TOPIC_PLAN ? 3000 : best >= 1024 ? 10000 : 3000) + best;
            for (uint8_t k = 0; k < count; ++k)
                if (state[k] == 1) { level_score -= 512; break; }
        }
        if (best >= 1024) requested_field = 0;
        if (plan == TOPIC_PLAN) requested_field = (frame_action == ACT_SUMMARY ||
            frame_action == ACT_SIMPLE) ? 6 : 0;
        else if (plan) requested_field = plan;
        if (!plan && follow) return concept_reply(pool, previous_fact, 0);
        return concept_reply(pool, best < 0 ? NO_FACT : selected, count);
    }
    return selected < g_total_bytes - pool && qa_decode(pool + selected);
}

static bool knowledge_reply(const char *prompt) {
    return knowledge_plan(prompt, 0);
}
