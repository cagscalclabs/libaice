/* Tiny zero-.bss string/integer formatting helpers for libAICE Flash App.
 * Replaces snprintf so libAICE uses 0 bytes of .bss (no collision with caller RAM!). */
#ifndef FMT_TINY_H
#define FMT_TINY_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
} sbuf_t;

static inline void sb_init(sbuf_t *sb, char *buf, size_t cap) {
    sb->buf = buf;
    sb->cap = cap;
    sb->len = 0;
    if (cap > 0) buf[0] = '\0';
}

static inline void sb_chr(sbuf_t *sb, char c) {
    if (sb->len + 1 < sb->cap) {
        sb->buf[sb->len++] = c;
        sb->buf[sb->len] = '\0';
    }
}

static inline void sb_mem(sbuf_t *sb, const char *s, size_t n) {
    if (sb->cap == 0 || sb->len + 1 >= sb->cap) return;
    size_t avail = sb->cap - 1 - sb->len;
    if (n > avail) n = avail;
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static inline void sb_str(sbuf_t *sb, const char *s) {
    if (s) sb_mem(sb, s, strlen(s));
}

static inline void sb_long(sbuf_t *sb, long v) {
    unsigned long uv;
    if (v < 0) {
        sb_chr(sb, '-');
        uv = (unsigned long)(-(v + 1)) + 1UL;
    } else {
        uv = (unsigned long)v;
    }
    char tmp[16];
    uint8_t n = 0;
    if (uv == 0) tmp[n++] = '0';
    else {
        while (uv) { tmp[n++] = (char)('0' + (uv % 10UL)); uv /= 10UL; }
    }
    while (n > 0) sb_chr(sb, tmp[--n]);
}

#endif
