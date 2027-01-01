/* LAIP 8: three independent compact streams. Only NAME1 is a head.
 * Flag 2 replaces six fixed slots with cumulative ends in a shared link pool. */
#define LEVEL_ROW 14u
typedef struct {
    const uint8_t *data;
    uint16_t count;
} weight_index_t;

static uint16_t level_word(const uint8_t *p) {
    return p[0] | ((uint16_t)p[1] << 8);
}

static bool weight_open(weight_index_t *index, const uint8_t *data, uint16_t *size) {
    index->count = 0;
    if (*size < 6 || memcmp(data+*size-4,"WGT1",4)) return false;
    uint16_t bytes = level_word(data+*size-6);
    if (!bytes || bytes%6 || bytes > *size-6) return false;
    *size -= bytes+6;
    index->data = data+*size;
    index->count = bytes/6;
    return true;
}
typedef struct {
    const uint8_t *stream, *rows;
    uint32_t family;
    int8_t adjustments[3];
    uint16_t bytes, count, pool, link_bytes;
    uint8_t stride;
    weight_index_t weights;
} level_t;

static level_t levels[3];
static const level_t *active_level;
static uint8_t previous_level;
static uint16_t level_score;

static const uint8_t *level_row(const level_t *l, uint16_t i) {
    return l->rows+i*l->stride;
}

static uint16_t level_neighbor(const level_t *l, uint16_t i, uint8_t j) {
    const uint8_t *row = level_row(l,i);
    if (l->stride == LEVEL_ROW) return level_word(row+2+2*j);
    uint16_t start = i ? level_word(row-2) : 0;
    uint16_t end = level_word(row+2);
    if ((start|end)&1 || end > l->link_bytes || start >= end ||
        end-start > 12 || 2*j >= end-start) return 0;
    return level_word(l->rows+4*l->count+start+2*j);
}

static bool level_load(const char *head, uint8_t index, uint32_t family, level_t *out) {
    char name[9];
    size_t n = strlen(head);
    out->stream = NULL;
    if (n < 2 || n > 8 || head[n-1] != '1') return false;
    memcpy(name, head, n+1);
    name[n-1] += index;
    uint8_t h = ti_Open(name, "r");
    if (!h) return false;
    const uint8_t *raw = ti_GetDataPtr(h);
    uint16_t size = ti_GetSize(h);
    ti_Close(h);
    if (!valid_link(raw, size, index ? LAIP_KIND_PART : LAIP_KIND_HEAD, index)) return false;
    const laip_link_hdr_t *hdr = (const laip_link_hdr_t *)raw;
    if (hdr->version != LAIP_VER_8 || hdr->next_name[0] || !hdr->next_crc32 ||
        (index && hdr->next_crc32 != family) || hdr->part_bytes < 340) return false;
    const uint8_t *s = raw+sizeof(*hdr);
    uint16_t base = hdr->part_bytes;
    out->weights.count = 0;
    if ((hdr->flags&4) && (!weight_open(&out->weights,s,&base) || base < 340)) return false;
    uint16_t count = level_word(s+70);
    bool packed = (hdr->flags&2) != 0;
    out->stride = packed ? 4 : LEVEL_ROW;
    out->link_bytes = packed ? level_word(s+base-4) : 0;
    uint24_t tail = (packed ? 4u : 2u)+(uint24_t)count*out->stride+out->link_bytes;
    if (!count || tail+338 > base) return false;
    uint16_t bytes = base-tail;
    uint16_t pool = level_word(s+base-2);
    if (pool < 328 || pool >= bytes-10) return false;
    out->family = hdr->next_crc32;
    if (!memcmp(hdr->next_name+1,"T1",2))
        memcpy(out->adjustments,hdr->next_name+3,3);
    else memset(out->adjustments,0,3);
    out->stream = s;
    out->bytes = bytes;
    out->count = count;
    out->pool = pool;
    out->rows = s+bytes;
    return true;
}

static bool level_select(uint8_t index) {
    level_t *l = &levels[index];
    if (!l->stream) return false;
    active_level = l;
    g_segs[0].payload = l->stream;
    g_segs[0].part_bytes = l->bytes;
    g_total_bytes = l->bytes;
    memcpy(&g_hdr, l->stream, 72);
    memcpy(g_hdr.exp_lut, l->stream+72, 256);
    return lang_open();
}
