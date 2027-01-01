#ifndef AICE_PACK_H
#define AICE_PACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LAIP_MAGIC_0 'L'
#define LAIP_MAGIC_1 'A'
#define LAIP_MAGIC_2 'I'
#define LAIP_MAGIC_3 'P'
#define LAIP_VER_8   8u
#define LAIP_VER_7   7u
#define LAIP_VER_6   6u
#define LAIP_VER_5   5u
#define LAIP_VER_4   4u

#define LAIP_KIND_HEAD 0u
#define LAIP_KIND_PART 1u

#define LAIP_FLAG_MATH 0x01u

#define LAIP_MAX_CHAIN 16u
#define LAIP_MAX_DIN   128u
#define LAIP_MAX_CUE   16u
#define LAIP_MAX_HDIM  48u

/* 24-byte chain link header at byte 0 of every AppVar in a pack group. */
typedef struct __attribute__((packed)) {
    char magic[4];      /* "LAIP" */
    uint8_t version;    /* LAIP engine revision */
    uint8_t kind;       /* 0 = head weights AppVar, 1 = continuation part AppVar */
    uint16_t seq_idx;   /* 0 for head, 1, 2, ... for parts */
    char next_name[9];  /* v8 head: NUL, optional T1 and three signed intent weights */
    uint32_t next_crc32;/* v8 shared build ID, earlier revisions use next CRC */
    uint16_t part_bytes;/* Payload bytes following this header in this AppVar */
    uint8_t flags;      /* bit 0: math, bit 1: packed v8 links, bit 2: weight index */
} laip_link_hdr_t;

/* 348-byte pack metadata header at logical stream offset 0 (right after head link hdr). */
typedef struct __attribute__((packed)) {
    char title[24];
    char desc[40];
    uint16_t d_in;      /* 128 */
    uint8_t n_cue;      /* 16 */
    uint8_t h_dim;      /* 24..48 */
    uint16_t n_open;     /* v8 compact index: 1 local, high bit shared dictionary ID */
    uint16_t n_core;
    uint16_t n_close;
    uint16_t k1_mul;
    uint16_t km_mul;
    uint16_t k2_mul;
    uint16_t m_u;
    uint16_t m_o;
    uint16_t m_c;
    uint16_t m_z;
    int32_t bu;
    uint8_t exp_lut[256];
} laip_pack_hdr_t;

typedef struct {
    int8_t math_bias;
    bool explain;
    char target;
} intent_hint_t;

size_t aice_match_math(const char *prompt, char *out, size_t cap, uint8_t turn, bool legacy, intent_hint_t hint);

#endif
