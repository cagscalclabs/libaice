/* LAIP 6. Sparse quantized concept rows and optional links, all Flash resident.
 * Pool offsets are zero based. 0xffffff is the missing-field sentinel. */
#define NO_FACT 0xffffffu
static uint24_t previous_fact = NO_FACT;
static uint8_t requested_field;

static uint24_t fact_offset(const uint8_t *p) {
    return qa_word(p) | ((uint24_t)p[2] << 16);
}

#include "language.h"
#include "rank.h"

static bool concept_reply(uint24_t pool, uint24_t selected, uint8_t count) {
    uint24_t model = chain_u32(g_total_bytes-4);
    if (model <= pool || model > g_total_bytes-6) return false;
    uint8_t hdr[2];
    if (!chain_read(model, hdr, 2)) return false;
    uint16_t links = qa_word(hdr);
    uint24_t graph = model+2;
    uint24_t pos = graph + (uint24_t)links*15;
    if (pos > g_total_bytes-4) return false;
    /* A concept definition cannot answer a request for a date or quantity.
       Explicitly indexed questions have already had first refusal. */
    /* Weighted packs rank every level together in rank.h. */
    if (selected == NO_FACT && count && !ranked_pack() && !qa_asks_when &&
        !(qa_intent == 1 && (str_eq(prompt_kw[0], "many") ||
                             str_eq(prompt_kw[0], "much") ||
                             str_eq(prompt_kw[0], "long") ||
                             str_eq(prompt_kw[0], "often")))) {
        uint16_t hashes[12];
        for (uint8_t k = 0; k < count; ++k) {
            char *w = prompt_kw[k];
            size_t n = strlen(w);
            if (n >= 5 && w[n-1]=='s' && w[n-2]!='s') --n;
            hashes[k] = (uint16_t)djb2_str(w, n);
        }
        uint16_t best = 0, second = 0;
        uint8_t best_hits = 0;
        bool compact = pack_version == LAIP_VER_8 && g_hdr.n_open;
        uint8_t header = compact ? 1 : 4;
        for (uint16_t j = 0; j < g_hdr.n_core; ++j) {
            const uint8_t *p = chain_ptr(pos, header, row_scratch);
            if (!p || p[header-1] > 40) return false;
            uint24_t offset = compact ? level_word(level_row(active_level,j)) : fact_offset(p);
            uint8_t n = p[header-1];
            pos += header;
            if (!n) continue;
            p = chain_ptr(pos, n*3, row_scratch);
            if (!p) return false;
            pos += n*3;
            uint16_t score = 0;
            uint8_t hits = 0;
            for (uint8_t i = 0; i < n; ++i, p += 3) {
                uint16_t id = qa_word(p);
                for (uint8_t k = 0; k < count; ++k) {
                    if (id != hashes[k]) continue;
                    score += p[2];
                    ++hits;
                    break;
                }
            }
            if (score > best) {
                second = best;
                best = score;
                best_hits = hits;
                selected = hits >= 2 && hits*3 >= count ? offset : NO_FACT;
            } else if (score > second) second = score;
        }
        if (pos != (pack_version >= LAIP_VER_7 ? lang_start : g_total_bytes-4)) return false;
        if (pack_version == LAIP_VER_8) level_score = best;
        /* Two shared terms can score highly in unrelated contexts.
           Require a proportional lead as well as the absolute margin. */
        if ((pack_version >= LAIP_VER_7 && reason && best_hits == 2 && count > 4) ||
            best < 155 || best-second < 50 ||
            (best_hits == 2 && best-second < (best >> 2))) selected = NO_FACT;
    }
    if (selected == NO_FACT) {
        previous_fact = NO_FACT;
        return true;
    }
    uint24_t reply = selected, extra = NO_FACT;
    if (requested_field == 6 || requested_field == 7) {
        if (selected >= model-pool || !qa_decode(pool+selected)) return false;
        previous_fact = selected;
        return lang_render(selected, requested_field);
    }
    /* Follow a single explicit link before retrieving the mechanism. */
    if (requested_field == 10) {
        reply = NO_FACT;
        for (uint16_t i = 0; i < links; ++i) {
            const uint8_t *p = chain_ptr(graph+15u*i,15,row_scratch);
            if (!p) return false;
            if (fact_offset(p) == selected) { reply = fact_offset(p+12); break; }
        }
        if (reply == NO_FACT) {
            strcpy(g_reply_scratch,"That detail isn't in this pack.");
            return true;
        }
        selected = reply;
    }
    if (requested_field) {
        for (uint16_t i = 0; i < links; ++i, graph += 15) {
            const uint8_t *p = chain_ptr(graph, 15, row_scratch);
            if (!p) return false;
            if (fact_offset(p) == selected) {
                if (requested_field == 10) extra = fact_offset(p+6);
                else if (requested_field == 9) {
                    reply = fact_offset(p+3);
                    extra = fact_offset(p+9);
                }
                else if (requested_field == 8) extra = fact_offset(p+9);
                else if (requested_field == 5) {
                    reply = fact_offset(p+3);
                    extra = fact_offset(p+6);
                } else reply = fact_offset(p + requested_field*3);
                break;
            }
        }
        if (reply == NO_FACT || (reply == selected && !count && requested_field < 8) ||
            (requested_field >= 8 && extra == NO_FACT)) {
            strcpy(g_reply_scratch, "That detail isn't in this pack.");
            return true;
        }
    }
    if (reply >= model-pool || !qa_decode(pool+reply)) return false;
    if (requested_field == 8 && !lang_render(selected,6)) return false;
    if (extra != NO_FACT) {
        size_t len = strlen(g_reply_scratch);
        if (extra >= model-pool || len+2 >= sizeof g_reply_scratch) return false;
        g_reply_scratch[len] = ' ';
        if (!qa_expand(pool+extra, len+1)) return false;
    }
    previous_fact = requested_field == 4 ? reply : selected;
    return true;
}
