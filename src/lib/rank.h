/* Weighted retrieval and topic memory for LAIP 8 packs.
 *
 * LANG    shortened word -> stem, to correct typos in any subject
 * REASON  question word -> related answer word (learned), plus reviewed
 *         synonyms under RANK_STEM that may satisfy a request
 * NAME1-3 stem, word and word-pair scores per fact, topic records and the
 *         subject's own spelling index
 *
 * stem_length() and the key spaces must match training/context.py. */
#define RANK_LIMIT 320  /* must match READER_LIMIT in training/capacity.py */
#define RANK_STEM  0x010000
#define RANK_GRAM  0x400000
#define RANK_PAIR  0x800000
#define RANK_TOPIC 0xC00000
#define TOPIC_WORDS 3
#define MAX_QUERY 12
/* Set by a sweep over held-out questions and questions from other subjects. */
#define RELATED_SCALE 24u  /* learned relations, in 1/256 of a direct match */
#define TOPIC_BONUS 6u     /* sixteenths of a topic record */
/* Trained by training/gate.py. */
#define COVERAGE_WEIGHT 16
#define SCORE_WEIGHT 64
#define UNKNOWN_WEIGHT (-27)
#define MIN_CONFIDENCE 5521
#define UNKNOWN_PEAK 240u  /* weight of a word that no fact contains */

typedef struct { uint16_t raw, stem; } term_t;
typedef struct { uint16_t id; uint16_t score; uint8_t coverage, unknown; bool tie; } match_t;

static uint16_t evidence[RANK_LIMIT], context_votes[RANK_LIMIT];
/* Percentage of the request and of the topic, weighted by word rarity, that
 * each fact mentions. Unlike the score this ignores how often it does. */
static uint8_t own_share[RANK_LIMIT], topic_share[RANK_LIMIT];
/* Last query word (low nibble) and topic word (high nibble) credited. */
static uint8_t credited[RANK_LIMIT];
static uint8_t mark_credit;

/* What the chat is about, and what was last asked about it. */
static char topic_word[TOPIC_WORDS][24], earlier_word[TOPIC_WORDS][24], aspect_word[2][24];
static uint8_t topic_count, earlier_count, aspect_count;
static uint16_t topic_fact, earlier_fact;
static char query_word[MAX_QUERY][24];
static uint8_t query_count;

static void forget_topic(void) {
    topic_count = earlier_count = aspect_count = 0;
    topic_fact = earlier_fact = 0;
}

/* Records are six bytes, sorted by a 24-bit key. Keys use the native register
 * width because 32-bit arithmetic is a library call on the eZ80. */
static uint24_t record_key(const uint8_t *p) {
#ifdef __ez80__
    return *(const uint24_t *)p;
#else
    return p[0] | (uint24_t)p[1]<<8 | (uint24_t)p[2]<<16;
#endif
}

/* First record at or after key. May point just past the table. */
static const uint8_t *lower_record(const weight_index_t *index, uint24_t key) {
    uint16_t lo=0, hi=index->count;
    while (lo<hi) {
        uint16_t mid=lo+(uint16_t)(hi-lo)/2;
        if (record_key(index->data+6u*mid)<key) lo=mid+1;
        else hi=mid;
    }
    return index->data+6u*lo;
}

static const uint8_t *seek_record(const weight_index_t *index, uint24_t key) {
    if (!index->count) return NULL;
    const uint8_t *p = lower_record(index,key);
    return p<index->data+6u*index->count && record_key(p)==key ? p : NULL;
}

/* Next record with the same key, or NULL. */
static const uint8_t *next_record(const weight_index_t *index, const uint8_t *p) {
    p += 6;
    return p<index->data+6u*index->count && record_key(p)==record_key(p-6) ? p : NULL;
}

static uint8_t stem_length(const char *w, uint8_t n) {
    static const char suffixes[] =
        "ically ical ics ic ations ation ingly ings ing ions ion ies ied ers er ed es ly al s e y ";
    for (const char *s=suffixes; *s; ) {
        uint8_t m = 0;
        while (s[m]!=' ') ++m;
        if (n>=m+4 && !memcmp(w+n-m,s,m)) {
            /* decay, decays */
            if (*s=='y' && strchr("aeiou",w[n-2])) break;
            return n-m;
        }
        s += m+1;
    }
    /* bits, ions, sets */
    return n==4 && w[3]=='s' && w[2]!='s' ? 3 : n;
}

/* Only the low 24 bits of the trainer's 32-bit hash are ever stored. */
static uint24_t hash_word(const char *w, uint8_t n, uint8_t skip) {
    uint24_t h = 5381;
    for (uint8_t i=0; i<n; ++i) if (i!=skip) h = h*33+(uint8_t)w[i];
    return h;
}

static uint16_t word_hash(const char *w) { return hash_word(w,strlen(w),255); }

static uint16_t stem_of(const char *w) {
    return hash_word(w,stem_length(w,strlen(w)),255);
}

static bool ranked_pack(void) {
    return pack_version == LAIP_VER_8 && levels[0].stream && levels[0].weights.count;
}

/* Largest score a term can contribute anywhere in the installed levels. */
static uint8_t term_peak(uint24_t key) {
    uint8_t best = 0;
    for (uint8_t l=0; l<3; ++l) {
        if (!levels[l].stream) continue;
        const weight_index_t *index = &levels[l].weights;
        for (const uint8_t *p=seek_record(index,key); p; p=next_record(index,p)) {
            if (p[5]>best) best=p[5];
        }
    }
    return best;
}

/* mark is the one-based query term, or zero when the vote is only a hint. */
static void vote(const level_t *l, uint16_t *table, uint24_t key, uint16_t scale, uint8_t mark) {
    const weight_index_t *index = &l->weights;
    bool own = table==evidence;
    uint8_t mask = own ? 15 : 0xf0, tag = own ? mark : mark<<4;
    uint8_t *share = own ? own_share : topic_share;
    for (const uint8_t *p=seek_record(index,key); p; p=next_record(index,p)) {
        uint16_t j = qa_word(p+3)-1;
        if (j>=l->count || j>=RANK_LIMIT) continue;
        unsigned points = ((unsigned)p[5]*scale)>>8;
        if (points<60000u-table[j]) table[j] += points;
        if (mark && (credited[j]&mask)!=tag) {
            credited[j] = (credited[j]&~mask)|tag;
            share[j] += mark_credit;
        }
    }
}

static void expand(const level_t *l, uint24_t key, uint16_t scale, uint8_t mark) {
    for (const uint8_t *p=seek_record(&related_words,key); p; p=next_record(&related_words,p)) {
        uint16_t part = ((unsigned)p[5]*scale)>>8;
        if (part) vote(l,evidence,RANK_STEM|qa_word(p+3),part,mark);
    }
}

/* A synonym that exists in the subject can satisfy a word that does not. */
static uint8_t synonym_peak(uint16_t stem) {
    uint8_t best = 0;
    uint24_t key = RANK_STEM|stem;
    for (const uint8_t *p=seek_record(&related_words,key); p; p=next_record(&related_words,p)) {
        uint8_t peak = ((unsigned)term_peak(RANK_STEM|qa_word(p+3))*p[5])>>8;
        if (peak>best) best = peak;
    }
    return best;
}

/* Find the one subject word that differs by a single typed mistake. LANG and
 * the levels store each word with every letter left out in turn. */
static uint16_t respell(const char *w) {
    size_t n = strlen(w);
    uint16_t found = 0;
    uint8_t votes = 0, rival = 0;
    uint16_t stems[8];
    uint8_t counts[8], used = 0;
    if (n<5) return 0;
    for (size_t skip=0; skip<=n; ++skip) {
        /* Dropping either of two equal letters gives the same key. */
        if (skip && skip<n && w[skip]==w[skip-1]) continue;
        uint24_t key = RANK_GRAM|(hash_word(w,n,skip)&0x3fffff);
        uint16_t last[8];
        uint8_t lasts = 0;
        for (uint8_t source=0; source<4; ++source) {
            if (source && !levels[source-1].stream) continue;
            const weight_index_t *index = source ? &levels[source-1].weights : &spelling;
            for (const uint8_t *p=seek_record(index,key); p; p=next_record(index,p)) {
                /* Known from another subject, so this is not a mistake. */
                if (skip==n && p[5]==255) return 0;
                uint16_t s = qa_word(p+3);
                uint8_t j = 0;
                while (j<lasts && last[j]!=s) ++j;
                if (j<lasts) continue;
                if (lasts<8) last[lasts++] = s;
                for (j=0; j<used && stems[j]!=s; ++j);
                if (j==used) {
                    if (used==8 || !term_peak(RANK_STEM|s)) continue;
                    stems[used] = s;
                    counts[used++] = 0;
                }
                ++counts[j];
            }
        }
    }
    for (uint8_t j=0; j<used; ++j) {
        if (counts[j]>votes) { rival=votes; votes=counts[j]; found=stems[j]; }
        else if (counts[j]>rival) rival=counts[j];
    }
    return votes>rival ? found : 0;
}

/* Strongest topic record of a fact, or zero. */
static uint16_t main_topic(uint16_t id) {
    const level_t *l = &levels[id>>14];
    uint24_t key = RANK_TOPIC|(id&0x3fff);
    uint16_t stem = 0;
    uint8_t best = 0;
    for (const uint8_t *p=seek_record(&l->weights,key); p; p=next_record(&l->weights,p)) {
        if (p[5]>best) { best=p[5]; stem=qa_word(p+3); }
    }
    return stem;
}

static bool has_topic(uint16_t id, uint16_t stem) {
    const weight_index_t *index = &levels[id>>14].weights;
    uint24_t key = RANK_TOPIC|(id&0x3fff);
    for (const uint8_t *p=seek_record(index,key); p; p=next_record(index,p)) {
        if (qa_word(p+3)==stem) return true;
    }
    return false;
}

static bool recently_told(uint16_t id) {
    for (uint8_t i=0; i<g_recent_n; ++i) if (g_recent_cores[i]==id) return true;
    return false;
}

static bool is_everyday(const char *w) {
    static const char list[] =
        "another other others several some any each every all both same such own "
        "already still yet just only even also too again once ever never always often "
        "sometimes usually then than so if because while until before after during "
        "toward towards into onto from by at as out up off over there here "
        "i you we my your our us someone something anything everything thing things "
        "need want try trying keep put take let lets help know see look am been being "
        "has have had may might must actually really please called name certain "
        "given happen happens happened dont cant im ive whats "
        "without within through between";
    return in_words(w,list);
}

/* LOOSE: the topic only breaks ties between comparable answers.
 * BOUND: the answer must be about the topic and address the request.
 * EVERY: as BOUND, and it must contain every topic word and request word. */
enum { LOOSE, BOUND, EVERY };
static match_t rank_facts(char (*words)[24], uint8_t n, char (*about)[24], uint8_t m, uint8_t bound) {
    match_t result = {0};
    term_t q[MAX_QUERY], t[TOPIC_WORDS];
    uint16_t peaks[MAX_QUERY];
    uint16_t best=0, total=0, topic_total=0;
    bool known = false;
    uint8_t unknown = 0;
    for (uint8_t k=0; k<n; ++k) {
        q[k].raw = word_hash(words[k]);
        q[k].stem = stem_of(words[k]);
        uint16_t peak = term_peak(RANK_STEM|q[k].stem);
        if (!peak) {
            /* A word with reviewed synonyms is not a typo. */
            uint16_t fixed = synonym_peak(q[k].stem) ? 0 : respell(words[k]);
            if (fixed) {
                q[k].stem = fixed;
                peak = term_peak(RANK_STEM|fixed);
            }
        }
        if (peak) known = true;
        else ++unknown;
        peak += term_peak(q[k].raw);
        if (!peak && bound) peak = synonym_peak(q[k].stem);
        /* A synonym or an everyday word is not evidence of another subject. */
        if (!peak && !bound) peak = is_everyday(words[k]) ? 1 : synonym_peak(q[k].stem);
        peaks[k] = peak ? peak : UNKNOWN_PEAK;
        total += peaks[k];
    }
    for (uint8_t k=0; k<m; ++k) {
        t[k].stem = stem_of(about[k]);
        topic_total += term_peak(RANK_STEM|t[k].stem);
    }
    if ((n && !known && !bound) || (bound && !topic_total)) return result;
    for (uint8_t l=0; l<3; ++l) {
        const level_t *level = &levels[l];
        if (!level->stream) continue;
        uint16_t count = level->count<RANK_LIMIT ? level->count : RANK_LIMIT;
        memset(evidence,0,sizeof evidence);
        memset(context_votes,0,sizeof context_votes);
        memset(own_share,0,sizeof own_share);
        memset(credited,0,sizeof credited);
        memset(topic_share,0,sizeof topic_share);
        for (uint8_t k=0; k<n; ++k) {
            mark_credit = 100u*peaks[k]/total;
            if (!mark_credit) mark_credit = 1;
            vote(level,evidence,q[k].raw,256,0);
            vote(level,evidence,RANK_STEM|q[k].stem,256,k+1);
            if (k) {
                uint16_t a=q[k-1].stem, b=q[k].stem;
                if (a>b) { uint16_t c=a; a=b; b=c; }
                vote(level,evidence,RANK_PAIR|((257u*a+b)&0x3fffff),256,0);
            }
            if (related_words.count) {
                expand(level,q[k].stem,bound ? 60 : RELATED_SCALE,0);
                if (bound) expand(level,RANK_STEM|q[k].stem,256,k+1);
            }
        }
        for (uint8_t k=0; k<m; ++k) {
            mark_credit = topic_total ? 100u*term_peak(RANK_STEM|t[k].stem)/topic_total : 0;
            vote(level,context_votes,RANK_STEM|t[k].stem,256,k+1);
        }
        /* Facts about a requested word outrank facts that mention it. */
        const weight_index_t *index = &level->weights;
        const uint8_t *end = index->data+6u*index->count;
        for (const uint8_t *p=lower_record(index,RANK_TOPIC); p<end; p+=6) {
            uint16_t j = qa_word(p)-1;
            if (j>=count) continue;
            for (uint8_t k=0; k<n; ++k)
                if (qa_word(p+3)==q[k].stem) evidence[j] += p[5]*TOPIC_BONUS/16;
            for (uint8_t k=0; k<m; ++k)
                if (qa_word(p+3)==t[k].stem) context_votes[j] += bound ? p[5] : p[5]/4;
        }
        for (uint16_t j=0; j<count; ++j) {
            if (n && !own_share[j]) continue;
            uint16_t topical = context_votes[j];
            if (bound && topic_share[j]<45) continue;
            /* Three rounded shares can add up to 97. */
            if (bound==EVERY && (topic_share[j]<97 || (n && own_share[j]<97))) continue;
            uint16_t score = evidence[j] + (bound ? topical : topical/2);
            uint16_t id = (uint16_t)((uint16_t)l<<14)|(j+1);
            if (recently_told(id)) {
                if (!n) continue;
                if (bound) score -= score/4;
            }
            if (score<best || !score) continue;
            if (score==best) {
                /* Two wordings of one fact are not an ambiguity. */
                uint16_t a = main_topic(id);
                bool named = a && a==main_topic(result.id);
                for (uint8_t k=0; k<n; ++k)
                    if (has_topic(id,q[k].stem) && has_topic(result.id,q[k].stem)) named = true;
                if (!named) result.tie = true;
                continue;
            }
            result.tie = false;
            best = score;
            result.id = id;
            result.score = evidence[j];
            unsigned share = !total ? 100 : bound ? own_share[j] : 100u*evidence[j]/total;
            result.coverage = share>100 ? 100 : share;
        }
    }
    result.unknown = n ? 100u*unknown/(uint16_t)n : 0;
    return result;
}

/* A logistic classifier, compared with its decision limit before the sigmoid. */
static bool confident(const match_t *m, const char *prompt) {
    /* Ten times log2 of the score, with a straight line between powers. */
    unsigned log = 0, top = 1;
    while (top+top<=m->score) { top += top; log += 10; }
    /* Hide the power of two. Its shift needs a helper the library lacks. */
    volatile unsigned divisor = top;
    if (m->score) log += (m->score-top)*10u/divisor;
#ifdef AICE_TRACE_GATE
    fprintf(stderr,"GATE|%s|%u|%u|%u\n",prompt,m->coverage,log,m->unknown);
    return true;  /* gate.py needs every reply */
#endif
    (void)prompt;
    return (int24_t)m->coverage*COVERAGE_WEIGHT+(int24_t)log*SCORE_WEIGHT+
           (int24_t)m->unknown*UNKNOWN_WEIGHT >= MIN_CONFIDENCE;
}

/* Lowercase the next run of letters and digits. */
__attribute__((noinline))
static uint8_t next_word(const char **text, char out[24]) {
    uint8_t n = 0;
    while (**text) {
        char c = *(*text)++;
        if (c>='A' && c<='Z') c += 'a'-'A';
        if ((c<'a' || c>'z') && (c<'0' || c>'9')) break;
        if (n<23) out[n++] = c;
    }
    out[n] = 0;
    return n;
}

static bool is_reference(const char *w) {
    static const char list[] =
        "it its they them their these those that this one ones both";
    return in_words(w,list);
}

static bool is_comparison(const char *w) {
    static const char list[] =
        "different differ difference differences related relate relation compare compared "
        "similar same versus vs connected two each other";
    return in_words(w,list);
}

/* Words that carry no request of their own once the topic is known. */
static bool is_filler(const char *w) {
    static const char list[] =
        "there some any also then so ok okay now really actually exactly happens happen "
        "get got if but at by from you we my your say know want need more much many thing "
        "things has have kind called going please mean means am as not does up us let "
        "well like";
    return in_words(w,list);
}

enum { CUE_REFERENCE=1, CUE_THE=2, CUE_SWITCH=4, CUE_COMPARE=8, CUE_WHERE=16, CUE_WHY=32, CUE_HOW=64, CUE_ORIGIN=128 };

/* Split a prompt into content words and the cues that link it to the chat.
 * whole keeps every indexed word, as the trainer does. Otherwise only the
 * words that say what a follow-up asks about remain. */
static uint8_t read_query(const char *text, bool whole) {
    uint8_t cues = 0, position = 0, previous = 0;
    bool when = false, who = false;
    char w[24];
    query_count = 0;
    while (*text) {
        uint8_t n = next_word(&text,w);
        if (!n) continue;
        bool about = str_eq(w,"about");
        if (!position && str_eq(w,"and")) cues |= CUE_SWITCH;
        if (position==1 && about && previous) cues |= CUE_SWITCH;
        /* Who did it, or when it happened, as opposed to when it applies. */
        if (position==1 && who && ((n>3 && str_eq(w+n-2,"ed")) ||
                in_words(w,"first was were wrote made found built"))) cues |= CUE_ORIGIN;
        who = !position && str_eq(w,"who");
        if (position==1 && when && in_words(w,"was were did will")) cues |= CUE_ORIGIN;
        when = !position && str_eq(w,"when");
        previous = !position && (str_eq(w,"what") || str_eq(w,"how"));
        ++position;
        if (str_eq(w,"the")) cues |= CUE_THE;
        else if (str_eq(w,"where")) cues |= CUE_WHERE;
        else if (str_eq(w,"why")) cues |= CUE_WHY;
        else if (str_eq(w,"how")) cues |= CUE_HOW;
        if (is_reference(w)) { cues |= CUE_REFERENCE; if (!whole) continue; }
        if (is_comparison(w)) { cues |= CUE_COMPARE; if (!whole) continue; }
        if ((n<2 && (w[0]<'0' || w[0]>'9')) || in_words(w,W_KW_STOP) ||
            in_words(w,W_KW_GREET) || (!whole && is_filler(w)) || query_count==MAX_QUERY) continue;
        /* Repeating a word adds no evidence. */
        uint8_t k = 0;
        while (k<query_count && !str_eq(query_word[k],w)) ++k;
        if (k==query_count) strcpy(query_word[query_count++],w);
    }
    return cues;
}

/* "What is the formula" names a property of the topic, not a new topic. */
static bool asks_property(uint8_t cues) {
    static const char list[] =
        "form formula equation area volume perimeter unit units value size shape graph "
        "domain range purpose stages phases steps types role definition symbol inverse "
        "properties parts";
    if (!(cues&CUE_THE) || (cues&CUE_SWITCH)) return false;
    for (uint8_t k=0; k<query_count; ++k) if (in_words(query_word[k],list)) return true;
    return false;
}

static bool mentions(uint16_t id, char (*words)[24], uint8_t n) {
    const weight_index_t *index = &levels[id>>14].weights;
    for (uint8_t k=0; k<n; ++k) {
        uint24_t key = RANK_STEM|stem_of(words[k]);
        for (const uint8_t *p=seek_record(index,key); p; p=next_record(index,p)) {
            if (qa_word(p+3)==(id&0x3fff)) return true;
        }
    }
    return false;
}

/* Find the word in the decoded reply that a topic hash stands for. */
static bool word_for_stem(const char *text, uint16_t stem, char out[24]) {
    while (*text) {
        uint8_t n = next_word(&text,out);
        if (n && stem_of(out)==stem) return true;
    }
    return false;
}

/* The reply must still be in g_reply_scratch. Prefer words the user typed.
 * Without any (after loading a chat), use the fact's strongest record. */
static void note_topic(uint16_t id, bool typed) {
    const level_t *l = &levels[id>>14];
    uint24_t key = RANK_TOPIC|(id&0x3fff);
    char found[TOPIC_WORDS][24];
    uint8_t count = 0, strongest = 0;
    char rest[2][24] = {{0}};
    uint8_t others = 0, floor = 0;
    if (!l->stream) return;
    /* Minor words of a question describe the request, not its topic. */
    for (uint8_t k=0; typed && k<query_count; ++k)
        for (const uint8_t *p=seek_record(&l->weights,key); p; p=next_record(&l->weights,p)) {
            /* 40 percent, without the 8-bit division the library lacks. */
            uint8_t part = ((unsigned)p[5]*102u)>>8;
            if (qa_word(p+3)==stem_of(query_word[k]) && part>floor) floor = part;
        }
    for (uint8_t pass=0; pass<2 && !count; ++pass) {
        for (uint8_t k=0; k<(pass || !typed ? 1 : query_count); ++k) {
            bool used = false;
            for (const uint8_t *p=seek_record(&l->weights,key); p; p=next_record(&l->weights,p)) {
                if (pass || !typed) {
                    if (p[5]<=strongest) continue;
                    char w[24];
                    if (word_for_stem(g_reply_scratch,qa_word(p+3),w)) {
                        strcpy(found[0],w);
                        strongest = p[5];
                        count = 1;
                    }
                } else if (qa_word(p+3)==stem_of(query_word[k]) && p[5]>=floor) {
                    used = true;
                    if (count<TOPIC_WORDS) strcpy(found[count++],query_word[k]);
                }
            }
            if (!used && typed && !pass && others<2) strcpy(rest[others++],query_word[k]);
        }
        /* A word as common as "limit" in calculus may have no topic record.
         * It is still a better topic than a word the user never typed. */
        for (uint8_t k=0; typed && !pass && !count && k<query_count; ++k) {
            uint8_t peak = term_peak(RANK_STEM|stem_of(query_word[k]));
            if (peak<=strongest || !mentions(id,query_word+k,1)) continue;
            strongest = peak;
            strcpy(found[0],query_word[k]);
        }
        if (typed && !pass && !count && strongest) {
            count = 1;
            uint8_t kept = 0;
            for (uint8_t k=0; k<others; ++k)
                if (!str_eq(rest[k],found[0])) {
                    if (kept!=k) strcpy(rest[kept],rest[k]);
                    ++kept;
                }
            others = kept;
        }
    }
    if (!count) return;
    bool same = topic_count==count;
    for (uint8_t k=0; same && k<count; ++k) same = stem_of(found[k])==stem_of(topic_word[k]);
    if (!same && topic_count) {
        memcpy(earlier_word,topic_word,sizeof topic_word);
        earlier_count = topic_count;
        earlier_fact = topic_fact;
    }
    memcpy(topic_word,found,sizeof topic_word);
    topic_count = count;
    topic_fact = id;
    memcpy(aspect_word,rest,sizeof aspect_word);
    aspect_count = others;
}

static bool recall_level(uint16_t id, bool display);
static char reply_copy[sizeof g_reply_scratch];

static bool tell(uint16_t id) { return recall_level(id,true); }

/* Two topics: prefer one fact that covers both, else show one fact for each. */
static bool relate_topics(void) {
    match_t m = rank_facts(earlier_word,earlier_count,topic_word,topic_count,BOUND);
    if (m.id && m.coverage>=40) return tell(m.id);
    if (!earlier_fact || !topic_fact) return false;
    char *first = reply_copy;
    if (!tell(earlier_fact)) return false;
    strcpy(first,g_reply_scratch);
    if (!tell(topic_fact)) return false;
    if (strlen(first)+strlen(g_reply_scratch)+2 > sizeof reply_copy) return true;
    strcat(first," ");
    strcat(first,g_reply_scratch);
    strcpy(g_reply_scratch,first);
    return true;
}

static void nothing_for_topic(void) {
    strcpy(g_reply_scratch,"Nothing indexed on that for");
    for (uint8_t k=0; k<topic_count; ++k) {
        strcat(g_reply_scratch," ");
        strcat(g_reply_scratch,topic_word[k]);
    }
    strcat(g_reply_scratch,".");
    previous_fact = NO_FACT;
}

/* A question about the current topic. Returns false to try other readings. */
static bool follow_topic(uint8_t cues, uint8_t minimum) {
    if (!topic_count) return false;
    /* A bare "where" or "why" is itself the request. */
    if (query_count<MAX_QUERY && (cues&(CUE_WHERE|CUE_WHY)))
        strcpy(query_word[query_count++],cues&CUE_WHERE ? "where" : "why");
    match_t m = rank_facts(query_word,query_count,topic_word,topic_count,BOUND);
    if (!m.id || (query_count && m.coverage<minimum)) return false;
    if (!tell(m.id)) return false;
    aspect_count = query_count<2 ? query_count : 2;
    memcpy(aspect_word,query_word,sizeof aspect_word);
    return true;
}

static bool tells_origin(uint16_t id) {
    static char word[][24] = {"discovered","invented","developed","proposed"};
    for (uint8_t k=0; k<4; ++k) if (mentions(id,word+k,1)) return true;
    return false;
}

static bool free_question(const char *prompt) {
    uint8_t cues = read_query(prompt,true);
    match_t m = rank_facts(query_word,query_count,topic_word,topic_count,LOOSE);
    if (!query_count || !m.id || !confident(&m,prompt)) return false;
    if ((cues&CUE_ORIGIN) && !tells_origin(m.id)) return false;
    if (m.tie) {
        strcpy(g_reply_scratch,"Several entries match. Can you be more specific?");
        previous_fact = NO_FACT;
        return true;
    }
    if (!tell(m.id)) return false;
    note_topic(m.id,true);
    return true;
}

/* "What about X" keeps the previous request when X has an answer to it. */
static bool carry_request(void) {
    if (!aspect_count || !query_count || query_count>TOPIC_WORDS) return false;
    match_t m = rank_facts(aspect_word,aspect_count,query_word,query_count,EVERY);
    char kept[2][24];
    uint8_t count = aspect_count;
    memcpy(kept,aspect_word,sizeof kept);
    if (!m.id || !tell(m.id)) return false;
    note_topic(m.id,true);
    memcpy(aspect_word,kept,sizeof kept);
    aspect_count = count;
    return true;
}

static bool switch_topic(const char *prompt, uint8_t cues) {
    if (carry_request()) return true;
    if ((cues&CUE_THE) && follow_topic(0,60)) return true;
    /* "The volume of a sphere", "and a cone?": replace one topic word. */
    bool shared_word = false;
    for (uint8_t k=0; k<query_count; ++k)
        for (uint8_t j=0; j<topic_count; ++j)
            if (stem_of(query_word[k])==stem_of(topic_word[j])) shared_word = true;
    if (topic_count>1 && query_count && query_count<=TOPIC_WORDS && !shared_word) {
        match_t best = {0};
        for (uint8_t drop=0; drop<topic_count; ++drop) {
            char kept[TOPIC_WORDS][24];
            uint8_t count = 0;
            for (uint8_t k=0; k<topic_count; ++k)
                if (k!=drop) strcpy(kept[count++],topic_word[k]);
            match_t m = rank_facts(kept,count,query_word,query_count,EVERY);
            if (m.id && m.coverage>best.coverage) best = m;
        }
        if (best.id && best.coverage>=50) {
            if (!tell(best.id)) return false;
            /* Both the kept and the new words now describe the topic. */
            for (uint8_t k=0; k<topic_count && query_count<MAX_QUERY; ++k)
                strcpy(query_word[query_count++],topic_word[k]);
            note_topic(best.id,true);
            aspect_count = 0;
            return true;
        }
    }
    return free_question(prompt);
}

/* Called after the exact index declines, or first when the prompt points
 * back at the topic. */
static void converse(const char *prompt) {
    uint8_t cues = read_query(prompt,false);
    if (!topic_count && (cues&CUE_REFERENCE) && !query_count) {
        strcpy(g_reply_scratch,"Ask about a topic first.");
        return;
    }
    strcpy(g_reply_scratch,"No matching entry in this pack.");
    previous_fact = NO_FACT;
    if ((cues&CUE_COMPARE) && !query_count && topic_count && earlier_count &&
        relate_topics()) return;
    if ((cues&CUE_SWITCH) && switch_topic(prompt,cues)) return;
    bool reference = (cues&CUE_REFERENCE)!=0;
    uint8_t words = query_count;
    if (reference && follow_topic(cues,25)) return;
    if ((cues&CUE_THE) && words<=2 && follow_topic(cues&~(CUE_WHERE|CUE_WHY),60)) return;
    query_count = words;
    /* A short question about "it" has no answer without the topic. */
    bool property = (cues&CUE_THE) && words==1 && topic_count && synonym_peak(stem_of(query_word[0]));
    if (property) reference = true;  /* "What are the types?" */
    if (!(reference && topic_count && words<=3) && free_question(prompt)) return;
    read_query(prompt,false);
    if (!reference && words<=4 && follow_topic(cues,45)) return;
    if (topic_count && (reference || words<=1)) nothing_for_topic();
    else {
        strcpy(g_reply_scratch,"No matching entry in this pack.");
        previous_fact = NO_FACT;
    }
}
