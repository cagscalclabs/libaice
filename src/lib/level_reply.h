/* Links are scoped to one build. Bits 15..14 select the level, with
 * a one-based fact number in the remaining bits. Zero means no link. */
static uint32_t history_family;

static bool recall_level(uint16_t id, bool display) {
    uint8_t index = id >> 14;
    uint16_t number = id & 0x3fff;
    if (index >= 3 || !number || !levels[index].stream || number > levels[index].count)
        return false;
    level_t *l = &levels[index];
    uint16_t offset = level_word(level_row(l,number-1));
    if (display) {
        uint24_t pos = (uint24_t)l->pool+offset;
        if (!level_select(index) || pos >= chain_u32(l->bytes-4) || !qa_decode(pos))
            return false;
    }
    previous_level = index;
    previous_fact = offset;
    return true;
}

static void restore_topic(void) {
    previous_fact = NO_FACT;
    if (history_family != levels[0].family) g_recent_n = 0;
    history_family = levels[0].family;
    while (g_recent_n && !recall_level(g_recent_cores[g_recent_n-1],false)) --g_recent_n;
}

static void remember_topic(void) {
    if (previous_fact == NO_FACT) return;
    level_t *l = &levels[previous_level];
    for (uint16_t i = 0; i < l->count; ++i) {
        if (level_word(level_row(l,i)) != previous_fact) continue;
        uint16_t id = ((uint16_t)previous_level << 14) | (i+1);
        if (g_recent_n && g_recent_cores[g_recent_n-1] == id) return;
        if (g_recent_n == 6) {
            memmove(g_recent_cores,g_recent_cores+1,5*sizeof g_recent_cores[0]);
            --g_recent_n;
        }
        g_recent_cores[g_recent_n++] = id;
        return;
    }
}

static bool level_related(bool deeper, bool repeat_if_missing) {
    level_t *from = &levels[previous_level];
    if (ranked_pack() && topic_count && frame_action == ACT_CONTINUE) {
        /* Stay on the topic before following a link away from it. */
        match_t m = rank_facts(NULL,0,topic_word,topic_count,BOUND);
        if (m.id) return recall_level(m.id,true);
    }
    if (previous_fact != NO_FACT && from->stream) {
        for (uint16_t j = 0; j < from->count; ++j) {
            const uint8_t *row = level_row(from,j);
            if (level_word(row) != previous_fact) continue;
            for (uint8_t i = 0; i < 6; ++i) {
                uint16_t id = level_neighbor(from,j,i);
                uint8_t index = id >> 14;
                if (deeper && index <= previous_level) continue;
                if (frame_action == ACT_CONTINUE) {
                    uint8_t k = 0;
                    while (k < g_recent_n && g_recent_cores[k] != id) ++k;
                    if (k < g_recent_n) continue;
                }
                if (recall_level(id,true)) return true;
            }
            break;
        }
    }
    /* Links are exhausted. Offer an untold fact about the same topic. */
    if (ranked_pack() && topic_count && !deeper && frame_action != ACT_CONTINUE) {
        match_t m = rank_facts(NULL,0,topic_word,topic_count,BOUND);
        if (m.id) return recall_level(m.id,true);
    }
    if (repeat_if_missing && g_recent_n)
        return recall_level(g_recent_cores[g_recent_n-1],true);
    strcpy(g_reply_scratch,"No supporting fact in installed levels.");
    return true;
}

static bool indexed_exact;
static bool level_search(const char *prompt);
static bool level_lookup(const char *prompt) {
    indexed_exact = false;
    uint8_t action = lang_parse(prompt);
    bool reference = !frame_topic[0] || str_eq(frame_topic,"it") ||
        str_eq(frame_topic,"that") || str_eq(frame_topic,"this") ||
        str_eq(frame_topic,"them") || str_eq(frame_topic,"they");
    if (frame_size && reference && frame_action != ACT_SOLVE &&
        frame_action != ACT_CALCULATE && frame_action != ACT_COMPARE) {
        if (!g_recent_n) {
            strcpy(g_reply_scratch,"Ask about a topic first.");
            return true;
        }
        if (ranked_pack() && (frame_action == ACT_EXPLAIN || frame_action == ACT_WHY ||
                              frame_action == ACT_EXAMPLE)) {
            uint8_t cues = read_query(prompt,false);
            if (query_count+(cues&CUE_WHY ? 1 : 0) && follow_topic(cues,25)) return true;
        }
        if (frame_action == ACT_CONTINUE || frame_action == ACT_DEEPER ||
            frame_action == ACT_EXPLAIN || frame_action == ACT_WHY)
            return level_related(frame_action == ACT_DEEPER,frame_action == ACT_EXPLAIN);
        if (frame_action == ACT_EXAMPLE) {
            strcpy(g_reply_scratch,"No indexed example for this fact.");
            return true;
        }
        if (!recall_level(g_recent_cores[g_recent_n-1],true)) return false;
        if (frame_action == ACT_SUMMARY || frame_action == ACT_SIMPLE)
            return lang_render(previous_fact,6);
        return true;
    }
    if (!action && prompt_hint.explain && explanation_start) {
        const char *subject = lang_topic + explanation_start;
        if (str_eq(subject,"it works") || str_eq(subject,"they work")) {
            if (g_recent_n) return level_related(false,true);
            strcpy(g_reply_scratch,"Ask about a topic first.");
            return true;
        }
    }
    bool pronoun = str_eq(lang_topic,"it") || str_eq(lang_topic,"that") ||
                   str_eq(lang_topic,"they") || str_eq(lang_topic,"them");
    if (ranked_pack() && pronoun && topic_count) {
        read_query(prompt,false);
        if (query_count && !(query_count==1 && str_eq(query_word[0],"work"))) {
            converse(prompt);
            return true;
        }
    }
    if (str_eq(lang_topic,"back") || str_eq(lang_topic,"previous topic")) {
        if (g_recent_n > 1) {
            --g_recent_n;
            restore_topic();
            if (g_recent_n) {
                uint16_t id = g_recent_cores[g_recent_n-1];
                if (!recall_level(id,true)) return false;
                if (ranked_pack()) note_topic(id,false);
                return true;
            }
        }
        strcpy(g_reply_scratch,"No earlier topic in this chat.");
        return true;
    }
    if (str_eq(lang_topic,"more detail") || str_eq(lang_topic,"more details"))
        return level_related(true,false);
    if (str_eq(lang_topic,"support") || str_eq(lang_topic,"related") ||
        str_eq(lang_topic,"tell me more") || str_eq(lang_topic,"more") ||
        (pronoun && action == 4))
        return level_related(false,false);
    if (pronoun && (action == 1 || action == 2) && g_recent_n)
        return level_related(false,true);
    if (pronoun || str_eq(lang_topic,"repeat") || str_eq(lang_topic,"say that again") ||
        str_eq(lang_topic,"what is it") || str_eq(lang_topic,"what was that") ||
        str_eq(lang_topic,"explain it") || str_eq(lang_topic,"what does it do")) {
        if (!g_recent_n) {
            strcpy(g_reply_scratch,"Ask about a topic first.");
            return true;
        }
        if (!recall_level(g_recent_cores[g_recent_n-1],true)) return false;
        if (pronoun && action == 7 && !str_eq(lang_verb,"do")) {
            /* A verb can occur inside a longer clause, outside the LANG span. */
            char verb[27] = " ";
            strcat(verb,lang_verb);
            strcat(verb," ");
            if (!strstr(g_reply_scratch,verb)) return lang_render(previous_fact,7);
        }
        if (pronoun && action == 3)
            strcpy(g_reply_scratch,"No indexed example for this fact.");
        return true;
    }

    return level_search(prompt);
}

static uint16_t current_id(void);
static bool level_search(const char *prompt) {
    /* Keep follow-ups in the stream that owns the previous text offset.
       On a new question rank indexed matches above sparse retrieval. */
    uint24_t prior = previous_fact;
    uint8_t owner = previous_level, winner = 0;
    uint16_t high = 0;
    char *answer = reply_copy;  /* free again before converse() runs */
    uint24_t fact = NO_FACT;
    for (uint8_t i = 0; i < 3; ++i) {
        if (!level_select(i)) continue;
        previous_fact = (owner == i) ? prior : NO_FACT;
        context_level(i);
        level_score = 0;
        if (!knowledge_reply(prompt)) return false;
        if (previous_fact == NO_FACT) continue;
        if (!level_score && i == owner && prior != NO_FACT) return true;
        if (level_score > high) {
            high = level_score;
            winner = i;
            fact = previous_fact;
            strcpy(answer,g_reply_scratch);
        }
    }
    previous_fact = fact;
    previous_level = winner;
    indexed_exact = high >= 10000;
    if (high) strcpy(g_reply_scratch,answer);
    if (ranked_pack()) {
        /* Accept the index only when it covers every word of the request.
         * "What does it block?" has the key of a question about blocks. */
        uint8_t cues = read_query(prompt,false);
        bool points_back = topic_count && (cues&CUE_REFERENCE);
        if (high && (cues&CUE_SWITCH) && carry_request()) indexed_exact = false;
        else if (high >= (points_back ? 10000 : 3900) && !(points_back && query_count<2)) {
            read_query(prompt,true);
            uint16_t id = current_id();
            if (!asks_property(cues) || !topic_count || !mentions(id,topic_word,topic_count)) note_topic(id,true);
        } else converse(prompt);
    }
    return true;
}

/* Present two independently grounded answers side by side. Resolve both
 * without changing chat history until the complete comparison fits. */
static bool compare_topics(void) {
    char *sep = strstr(frame_topic," and ");
    if (!sep) sep = strstr(frame_topic," vs ");
    if (!sep) sep = strstr(frame_topic," versus ");
    if (!sep || sep == frame_topic) {
        strcpy(g_reply_scratch,"Name two topics to compare.");
        return true;
    }
    char *right = strchr(sep+1,' ')+1;
    *sep = 0;
    static char left[sizeof g_reply_scratch];
    frame_action = ACT_OTHER;
    char first[sizeof frame_topic];
    strcpy(first,frame_topic);
    frame_topic[0] = 0;
    frame_size = 0;
    previous_fact = NO_FACT;
    if (!level_search(first)) return false;
    if (previous_fact == NO_FACT) return true;
    strcpy(left,g_reply_scratch);
    previous_fact = NO_FACT;
    if (!level_search(right)) return false;
    if (previous_fact == NO_FACT) {
        restore_topic();
        return true;
    }
    if (strlen(left)+strlen(g_reply_scratch)+2 > sizeof left) {
        strcpy(g_reply_scratch,"Ask about each topic separately.");
        restore_topic();
        return true;
    }
    strcat(left," ");
    strcat(left,g_reply_scratch);
    strcpy(g_reply_scratch,left);
    remember_topic();
    return true;
}

static uint16_t current_id(void) {
    const level_t *l = &levels[previous_level];
    for (uint16_t i = 0; i < l->count; ++i)
        if (level_word(level_row(l,i)) == previous_fact)
            return ((uint16_t)previous_level << 14) | (i+1);
    return 0;
}

static bool level_reply(const char *prompt) {
    restore_topic();
    /* A loaded chat stores fact IDs only. Recover the topic from the last one. */
    if (ranked_pack() && !topic_count && g_recent_n &&
        recall_level(g_recent_cores[g_recent_n-1],true))
        note_topic(g_recent_cores[g_recent_n-1],false);
    if (!level_lookup(prompt)) return false;
    if (!indexed_exact && frame_action == ACT_COMPARE)
        return compare_topics();
    if (!indexed_exact && frame_action == ACT_EXAMPLE && previous_fact != NO_FACT &&
        frame_topic[0] && !strstr(g_reply_scratch,"example") &&
        !strstr(g_reply_scratch,"such as")) {
        strcpy(g_reply_scratch,"No indexed example for this fact.");
        restore_topic();
        return true;
    }
    if (!indexed_exact && frame_action == ACT_VERIFY && previous_fact != NO_FACT) {
        const char prefix[] = "Pack entry: ";
        size_t n = strlen(g_reply_scratch);
        if (n+sizeof prefix <= sizeof g_reply_scratch) {
            memmove(g_reply_scratch+sizeof prefix-1,g_reply_scratch,n+1);
            memcpy(g_reply_scratch,prefix,sizeof prefix-1);
        }
    }
    remember_topic();
    return true;
}
