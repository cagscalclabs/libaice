/* ACT1 rows follow training/actions.py. Columns 0..4 are question types,
 * then calculation, worked steps and preference for a supporting fact. */
enum { ACT_SOLVE, ACT_EXPLAIN, ACT_DEFINE, ACT_COMPARE, ACT_CALCULATE,
       ACT_SIMPLE, ACT_EXAMPLE, ACT_WHY, ACT_VERIFY, ACT_SUMMARY,
       ACT_CONTINUE, ACT_DEEPER, ACT_OTHER, ACT_COUNT };
#define ACTION_SIZE (ACT_COUNT*(1024u+8u)+4u)
static const int8_t *action_model;
static uint16_t sparse_size;

static bool add_features(unsigned k, int *scores) {
    const uint8_t *index = (const uint8_t *)action_model + 8*ACT_COUNT;
    if (!sparse_size) {
        const int8_t *row = action_model+(8+k)*ACT_COUNT;
        for (uint8_t i=0; i<ACT_COUNT; ++i) scores[i] += row[i];
        return true;
    }
    uint16_t start = qa_word(index+2*k), end = qa_word(index+2*k+2);
    if (start > end || end > sparse_size || end-start > 2*ACT_COUNT) return false;
    const uint8_t *data = index+2050;
    while (start < end) {
        uint8_t code = data[start++], column = code>>4;
        int w = code&15;
        if (column >= ACT_COUNT) return false;
        if (w == 8) {
            if (start == end) return false;
            w = (int8_t)data[start++];
        } else if (w > 8) w -= 16;
        scores[column] += w;
    }
    return true;
}
static int8_t preference[8];
static uint8_t frame_action, frame_size;
static char frame_topic[128];

/* The raw input is still used for exact lookup and math. */
static size_t unwrap_request(const uint8_t *p, size_t len, bool suffix, size_t n) {
    if (n <= len) return n;
    size_t pos = suffix ? n-len : 0;
    if (memcmp(lang_topic+pos,p,len)) return n;
    if (suffix) {
        if (lang_topic[pos-1] != ' ') return n;
        n = pos-1;
        if (n && lang_topic[n-1] == ',') --n;
        lang_topic[n] = 0;
    } else {
        if (lang_topic[len] == ',') ++len;
        if (len >= n || lang_topic[len] != ' ') return n;
        n -= len+1;
        memmove(lang_topic,lang_topic+len+1,n+1);
    }
    return n;
}

static void action_frame(const uint8_t *p, uint8_t len, uint8_t slot,
                         uint8_t action, size_t n) {
    if (len <= frame_size || action >= ACT_COUNT) return;
    if (slot == 255) {
        if (n != len || memcmp(lang_topic,p,len)) return;
        frame_topic[0] = 0;
    } else {
        if (slot >= len || n < len || p[slot] != '@') return;
        size_t end = n-(len-slot-1);
        if (memcmp(lang_topic,p,slot) || memcmp(lang_topic+end,p+slot+1,n-end)) return;
        memcpy(frame_topic,lang_topic+slot,end-slot);
        frame_topic[end-slot] = 0;
    }
    frame_size = len;
    frame_action = action;
}

/* Score once per turn, before any per-level reader changes the topic.
 * An uncertain model abstains. A reviewed frame supplies stronger evidence. */
static void action_score(intent_hint_t *hint) {
    uint8_t winner = frame_action;
    if (action_model) {
        if (winner == ACT_OTHER) {
            int scores[ACT_COUNT] = {0};
            const char *s = lang_topic;
            while (*s) {
                if (*s < 'a' || *s > 'z') { ++s; continue; }
                unsigned a = 0, b = *s++;
                if (*s < 'a' || *s > 'z') continue;
                while (b) {
                    unsigned c = (*s >= 'a' && *s <= 'z') ? *s++ : 0;
                    unsigned k = (a*37+b*17+c)&1023;
                    if (!add_features(k,scores)) return;
                    a = b;
                    b = c;
                }
            }
            int first = 0, second = 0;
            for (uint8_t i=0; i<ACT_COUNT; ++i) {
                if (scores[i] > first) {
                    second = first;
                    first = scores[i];
                    winner = i;
                } else if (scores[i] > second) second = scores[i];
            }
            if (first-second < 12) return;
        }
        for (uint8_t i=0; i<8; ++i) {
            int value = action_model[8*winner+i];
            preference[i] = value < -8 ? -8 : value > 8 ? 8 : value;
        }
        hint->math_bias += preference[5];
        if (preference[6] >= 6) hint->explain = true;
    }
    if (frame_action == ACT_EXPLAIN) hint->explain = true;
}

/* Resolve links once per level. Only eligible lexical matches receive a
 * context bonus, keyed by the current level and its local pool offset. */
static uint16_t context_offsets[6];
static uint8_t context_count;

static void context_level(uint8_t index) {
    context_count = 0;
    if (!g_recent_n || preference[7] <= 0) return;
    uint16_t last = g_recent_cores[g_recent_n-1];
    const level_t *from = &levels[last>>14];
    for (uint8_t j=0; j<6; ++j) {
        uint16_t id = level_neighbor(from,(last&0x3fff)-1,j);
        uint16_t number = id&0x3fff;
        if ((id>>14)==index && number && number<=levels[index].count)
            context_offsets[context_count++] = level_word(level_row(&levels[index],number-1));
    }
}

static int interpretation_score(uint8_t intent, uint24_t offset) {
    int score = 3*preference[intent];
    for (uint8_t j=0; j<context_count; ++j)
        if (context_offsets[j]==offset) return score+2*preference[7];
    return score;
}
