/* Facts taught on the calculator.
 *
 * CYBERT holds the facts for CYBER1-3. LibAITrn holds facts for any subject.
 *   "AITR", version, u16 count, then for each fact:
 *   u8 text length, TRAIN_SLOTS x { u24 key, u8 weight }, text, NUL
 * Keys are RANK_STEM words, or RANK_TOPIC plus a hash of a whole prompt.
 * The count is written last, so an interrupted write loses only the new fact. */
#define TRAIN_GENERAL "LibAITrn"
#define TRAIN_SLOTS 40u
#define TRAIN_HEAD 7u
#define TRAIN_ROW (1u+4u*TRAIN_SLOTS)
#define TRAIN_TEXT 250u
#define TRAIN_TURNS 4u
/* Percent of a question's weight that a taught fact must cover. */
#define TAUGHT_ALONE 55u   /* the pack has no answer */
#define TAUGHT_RIVAL 75u   /* the pack has an answer that is not indexed */

typedef struct { const uint8_t *entry; uint8_t score; bool linked; } lesson_t;
static uint16_t lesson_offset;
static bool lesson_general;

static bool general_session(void) { return str_eq(g_head_name,TRAIN_GENERAL); }

static bool train_name(const char *pack, char out[9]) {
    if (!pack || !pack[0] || str_eq(pack,TRAIN_GENERAL)) {
        strcpy(out,TRAIN_GENERAL);
        return true;
    }
    size_t n = strlen(pack);
    if (pack[n-1]=='1') --n;
    if (!n || n>7) return false;
    memcpy(out,pack,n);
    out[n] = 'T';
    out[n+1] = 0;
    return true;
}

/* Returns the number of facts, or 0xffff for a file of another kind. */
static uint16_t train_open(const char *name, const uint8_t **data, uint16_t *size) {
    *data = NULL;
    uint8_t h = ti_Open(name,"r");
    if (!h) return 0;
    *data = ti_GetDataPtr(h);
    *size = ti_GetSize(h);
    ti_Close(h);
    if (*size<TRAIN_HEAD || memcmp(*data,"AITR\1",5)) return 0xffff;
    return qa_word(*data+5);
}

static const uint8_t *next_lesson(const uint8_t *data, uint16_t size, const uint8_t *p) {
    p = p ? p+TRAIN_ROW+p[0]+1 : data+TRAIN_HEAD;
    uint24_t at = p-data;
    return at+TRAIN_ROW<size && at+TRAIN_ROW+p[0]<size ? p : NULL;
}

static uint8_t slot_weight(const uint8_t *slot, uint24_t key) {
    for (uint8_t k=0; k<TRAIN_SLOTS; ++k, slot+=4)
        if (slot[3] && record_key(slot)==key) return slot[3];
    return 0;
}

/* Keep the larger weight. A full table drops its weakest association. */
static void associate(uint8_t *slot, uint24_t key, uint8_t weight) {
    uint8_t *low = slot;
    for (uint8_t k=0; k<TRAIN_SLOTS; ++k, slot+=4) {
        if (slot[3] && record_key(slot)==key) {
            if (slot[3]<weight) slot[3] = weight;
            return;
        }
        if (slot[3]<low[3]) low = slot;
    }
    if (weight<=low[3]) return;
    low[0] = key;
    low[1] = key>>8;
    low[2] = ((const uint8_t *)&key)[2];
    low[3] = weight;
}

static uint8_t importance(const char *w) {
    if (is_everyday(w)) return 0;
    uint8_t peak = term_peak(RANK_STEM|stem_of(w));
    return peak ? peak : UNKNOWN_PEAK;
}

/* One key for every prompt with the same content words in the same order. */
static uint24_t prompt_key(void) {
    uint24_t h = 0;
    for (uint8_t k=0; k<query_count; ++k)
        if (!is_everyday(query_word[k])) h = h*33+stem_of(query_word[k])+1;
    return h ? RANK_TOPIC|(h&0x3fffff) : 0;
}

/* Percent of the current query, weighted by rarity, that a fact covers. */
static uint8_t coverage(const uint8_t *slot) {
    unsigned total = 0, sum = 0;
    for (uint8_t k=0; k<query_count; ++k) {
        uint8_t value = importance(query_word[k]);
        total += value;
        sum += ((unsigned)value*(slot_weight(slot,RANK_STEM|stem_of(query_word[k]))+1u))>>8;
    }
    return total ? 100u*sum/total : 0;
}

static void study(uint8_t *slot, uint8_t weight) {
    for (uint8_t k=0; k<query_count; ++k) {
        if (is_everyday(query_word[k])) continue;
        uint24_t key = RANK_STEM|stem_of(query_word[k]);
        associate(slot,key,weight);
        for (const uint8_t *p=seek_record(&related_words,key); p; p=next_record(&related_words,p))
            associate(slot,RANK_STEM|qa_word(p+3),((unsigned)p[5]*weight)>>8);
    }
}

static bool is_decline(const char *s) {
    static const char * const openings[] = {"No match","Nothing index","Several ent","That detail","Ask about"};
    for (uint8_t k=0; k<5; ++k)
        if (!memcmp(s,openings[k],strlen(openings[k]))) return true;
    return false;
}

/* Learn which prompts of the chat this fact answers, newest first. */
static void study_chat(uint8_t *slot, const char *context) {
    const char *turn[TRAIN_TURNS];
    uint8_t turns = 0;
    for (const char *p=context; p && *p; ) {
        if (*p=='>') {
            while (*p=='>' || *p==' ') ++p;
            if (*p!='/') {
                if (turns==TRAIN_TURNS) memmove(turn,turn+1,--turns*sizeof *turn);
                turn[turns++] = p;
            }
        }
        p = strchr(p,'\n');
        if (p) ++p;
    }
    uint8_t weight = 230;
    bool newest = true, follows = false;
    while (turns--) {
        const char *p = turn[turns];
        char *q = g_reply_scratch;
        while (*p && *p!='\n' && q<g_reply_scratch+sizeof g_reply_scratch-1) *q++ = *p++;
        *q = 0;
        /* A pad keeps the prefix comparison inside the caller's string. */
        char reply[14] = {0};
        if (*p) for (uint8_t k=0; k<13 && p[k+1]; ++k) reply[k] = p[k+1];
        bool missed = is_decline(reply);
        uint8_t cues = read_query(g_reply_scratch,true);
        uint8_t fit = coverage(slot);
        /* The newest prompt asked for this if the packs could not answer it. */
        bool wanted = (newest && missed) || fit>=40;
        if (wanted || follows) {
            uint24_t key = prompt_key();
            study(slot,missed || fit>50 ? weight : weight/2);
            if (wanted && (newest || missed) && key && !(cues&CUE_REFERENCE))
                associate(slot,key,255);
        }
        /* "What is its password?" needs the prompt that named the topic. */
        follows = (wanted || follows) && (cues&CUE_REFERENCE);
        newest = false;
        weight -= weight/4;
    }
}

static uint8_t store_lesson(const char *name, uint8_t *entry) {
    const uint8_t *data, *p = NULL;
    uint16_t size = TRAIN_HEAD, count = train_open(name,&data,&size);
    if (count==0xffff) return AI_ERR_STORAGE;
    uint16_t length = TRAIN_ROW+entry[0]+1u, at = TRAIN_HEAD;
    bool known = false;
    for (uint16_t k=0; k<count; ++k) {
        p = next_lesson(data,size,p);
        if (!p) { count = k; break; }
        at = p-data;
        if (p[0]==entry[0] && !memcmp(p+TRAIN_ROW,entry+TRAIN_ROW,entry[0])) {
            /* Teaching a fact again adds to what it is associated with. */
            for (uint8_t j=0; j<TRAIN_SLOTS; ++j)
                if (p[4+4*j]) associate(entry+1,record_key(p+1+4*j),p[4+4*j]);
            length = TRAIN_ROW;
            known = true;
            break;
        }
        at += TRAIN_ROW+p[0]+1u;
    }
    if (at>64000u) return AI_ERR_CAPACITY;
    uint8_t h = ti_Open(name,data ? "r+" : "w");
    if (!h) return AI_ERR_STORAGE;
    uint8_t head[TRAIN_HEAD] = {'A','I','T','R',1,0,0};
    bool ok = data || ti_Write(head,sizeof head,1,h)==1;
    ok = ok && ti_Seek(at,SEEK_SET,h)!=EOF && ti_Write(entry,length,1,h)==1;
    if (ok && !known) {
        ++count;
        ok = ti_Seek(5,SEEK_SET,h)!=EOF && ti_Write(&count,2,1,h)==1;
    }
    ti_Close(h);
    return ok ? AI_OK : AI_ERR_STORAGE;
}

/* Best taught fact for the current query. The pack's own file wins a tie. */
static lesson_t find_lesson(void) {
    lesson_t best = {0};
    uint24_t whole = prompt_key();
    char name[9];
    for (uint8_t pass=0; pass<2; ++pass) {
        if (pass && general_session()) break;
        if (!train_name(pass ? g_head_name : NULL,name)) break;
        const uint8_t *data, *p = NULL;
        uint16_t size, count = train_open(name,&data,&size);
        if (count==0xffff) continue;
        while (count-- && (p = next_lesson(data,size,p))) {
            bool linked = whole && slot_weight(p+1,whole);
            uint8_t score = coverage(p+1);
            if (linked<best.linked || (linked==best.linked && score<best.score)) continue;
            best.entry = p;
            best.score = score;
            best.linked = linked;
            lesson_offset = p-data;
            lesson_general = !pass;
        }
    }
    return best;
}

/* The chat is now about the first word of the fact that the user also typed. */
static void note_lesson(const uint8_t *entry) {
    const char *text = (const char *)entry+TRAIN_ROW;
    char w[24];
    while (*text) {
        if (!next_word(&text,w) || is_everyday(w)) continue;
        for (uint8_t k=0; k<query_count; ++k) {
            if (stem_of(w)!=stem_of(query_word[k])) continue;
            memcpy(earlier_word,topic_word,sizeof topic_word);
            earlier_count = topic_count;
            earlier_fact = topic_fact;
            strcpy(topic_word[0],w);
            topic_count = 1;
            topic_fact = 0;
            aspect_count = 0;
            return;
        }
    }
}

static bool session_reply(const char *prompt) {
    uint16_t last = lesson_offset;
    uint8_t cues = read_query(prompt,true);
    if (last && query_count==1 && str_eq(query_word[0],"repeat")) {
        const uint8_t *data;
        uint16_t size;
        char name[9];
        train_name(lesson_general ? NULL : g_head_name,name);
        train_open(name,&data,&size);
        if (data && last+TRAIN_ROW<size) {
            strcpy(g_reply_scratch,(const char *)data+last+TRAIN_ROW);
            return true;
        }
    }
    if (cues&CUE_REFERENCE)
        for (uint8_t k=0; k<topic_count && query_count<MAX_QUERY; ++k)
            strcpy(query_word[query_count++],topic_word[k]);
    lesson_t lesson = find_lesson();
    previous_fact = NO_FACT;
    indexed_exact = false;
    if (general_session()) strcpy(g_reply_scratch,"No matching entry.");
    else if (!level_reply(prompt)) return false;
    bool answered = previous_fact!=NO_FACT;
    if (lesson.entry && (lesson.linked || (!indexed_exact &&
            lesson.score>=(answered ? TAUGHT_RIVAL : TAUGHT_ALONE)))) {
        const char *text = (const char *)lesson.entry+TRAIN_ROW;
        size_t n = lesson.entry[0];
        /* Keep an indexed answer next to what the user added to it. */
        if (indexed_exact && n+strlen(g_reply_scratch)+2<=sizeof g_reply_scratch) {
            memmove(g_reply_scratch+n+1,g_reply_scratch,strlen(g_reply_scratch)+1);
            g_reply_scratch[n] = ' ';
            memcpy(g_reply_scratch,text,n);
        } else strcpy(g_reply_scratch,text);
        read_query(prompt,true);
        note_lesson(lesson.entry);
    } else lesson_offset = 0;
    return true;
}
