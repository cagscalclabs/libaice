#ifndef AICE_INTERNAL_H
#define AICE_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "../../src/libaice.h"

/* Model architecture constants (ARCH_XFORMER = 8). */
#define XF_V       2048u
#define XF_D       160u
#define XF_L       5u
#define XF_HQ      5u
#define XF_HKV     1u
#define XF_HD      32u
#define XF_FFN     352u
#define XF_MAX_CTX 128u

#define XF_TOK_PAD  0u
#define XF_TOK_USER 1u
#define XF_TOK_BOT  2u
#define XF_TOK_END  3u

#define XF_LAYER_STRIDE 60416u
#define AICE_CTX_MAGIC  0x414938u /* "AI8" */

/* FileIOC + state anchor provided by the tiny LibLoad stub (lives in stub RAM). */
typedef uint8_t  (*fn_ti_Open_t)(const char *name, const char *mode);
typedef int      (*fn_ti_Close_t)(uint8_t handle);
typedef size_t   (*fn_ti_Read_t)(void *data, size_t size, size_t count, uint8_t handle);
typedef size_t   (*fn_ti_Write_t)(const void *data, size_t size, size_t count, uint8_t handle);
typedef uint16_t (*fn_ti_GetSize_t)(uint8_t handle);
typedef int      (*fn_ti_Delete_t)(const char *name);
typedef int      (*fn_ti_SetArchiveStatus_t)(uint8_t archived, uint8_t handle);

typedef struct {
    void *state; /* Points to aice_ctx_t inside caller's context buffer */
    fn_ti_Open_t ti_Open;
    fn_ti_Close_t ti_Close;
    fn_ti_Read_t ti_Read;
    fn_ti_Write_t ti_Write;
    fn_ti_GetSize_t ti_GetSize;
    fn_ti_Delete_t ti_Delete;
    fn_ti_SetArchiveStatus_t ti_SetArchiveStatus;
} aice_host_t;

/* Packed 48-byte model_blob.bin header in Flash .rodata. */
typedef struct {
    char     magic[4];    /* "AICE" */
    uint8_t  version;     /* 8 */
    uint8_t  arch;        /* 8 */
    uint16_t V;
    uint8_t  D;
    uint8_t  L;
    uint8_t  HQ;
    uint8_t  HKV;
    uint16_t FFN;
    uint16_t MAX_CTX;
    uint32_t off_bpe;
    uint32_t off_kb;
    uint32_t off_tables;
    uint32_t off_embed;
    uint32_t off_layers;
    uint32_t total_size;
    int32_t  reserved[2];
} aice_blob_hdr_t;

/* Complete runtime state stored INSIDE caller's 76,800 B 8bpp VRAM buffer
 * (0xD52C00..0xD657FF). Zero Flash App .bss/.data used! */
typedef struct {
    /* 10,240 B LUT for 20 groups x 256 x 2 B (256-byte aligned, no 64K crossing). */
    uint8_t *q2_lut;

    uint24_t magic;
    uint8_t  active_subj; /* 0=General, 1=core, 2=math, 3=science, 4=ez80, 5=blue, 6=red */
    uint8_t  busy;
    uint8_t  kv_pos;
    uint8_t  turn_count;
    uint24_t seed;
    size_t   orig_ctx_size;

    /* 40,960 B full int8 KV cache across all 5 layers. */
    int8_t k_cache[XF_L][XF_MAX_CTX][XF_HD];
    int8_t v_cache[XF_L][XF_MAX_CTX][XF_HD];

    /* 6,144 B Q8 logits (int24_t fits +/-8.38M cleanly). */
    int24_t logits[XF_V];

    /* Activations & attention scratch (~2.4 KB). */
    int8_t  x[XF_D];
    int8_t  h[XF_D];
    int8_t  q[XF_D];
    int8_t  att[XF_D];
    int8_t  g_buf[XF_FFN];
    int8_t  u_buf[XF_FFN];
    int8_t  ff_buf[XF_FFN];
    int24_t scores[XF_MAX_CTX];
    uint8_t att_w[XF_MAX_CTX];

    /* BPE & RAG working buffers (~1.8 KB). */
    uint16_t tok_buf[256];
    uint16_t fact_toks[128];
    uint16_t out_toks[64];
    uint8_t  fact_seen[XF_V / 8];
    char     fact_buf[256];
    char     inp_buf[448];
    char     dir_buf[168];
} aice_ctx_t;

/* Embedded Flash model blob (app/obj/model_blob.s). */
extern const uint8_t model_blob[];
extern const uint8_t model_blob_end[];

/* Cursor RAM (0xE30800) hot 2-bit Lloyd-Max kernel (app/src/hot_q2.s). */
extern const uint8_t hot_q2_load_start[];
extern uint8_t hot_q2_run_start[];
extern const uint8_t hot_q2_len[];

/* Build 20-group split-int16 LUT (10,240 B, 256-byte aligned, no 64K crossing)
 * from 80 int8 inputs at x80. */
void q2_build_lut(uint8_t *lut, const int8_t *x, uint8_t n_groups);

/* Dot product of 20 packed 2-bit bytes (80 weights) against 20-group LUT. */
int24_t q2_dot20(const uint8_t *codes20, const uint8_t *lut20);

/* Dot product of 8 packed 2-bit bytes (32 weights) against 8-group LUT. */
int24_t q2_dot8(const uint8_t *codes8, const uint8_t *lut8);

/* Copy hot_q2 kernel from Flash to 0xE30800 Cursor RAM. */
void q2_load_cursor_ram(void);

/* Deterministic symbolic math router (<2 ms, exact 24-bit integer/rational).
 * Returns length written (excluding NUL) if handled, 0 if not a math prompt. */
size_t aice_match_math(const char *prompt, char *out, size_t out_size);

/* C entrypoints called by exports.s wrappers. */
uint8_t c_ai_Init(aice_host_t *host, const ai_options_t *options);
uint8_t c_ai_SetDirections(aice_host_t *host, const char *directions);
uint8_t c_ai_Request(aice_host_t *host, const char *input, char *output,
                     size_t output_size, ai_callback_t callback, void *user);
uint8_t c_ai_Forget(aice_host_t *host);
uint8_t c_ai_Close(aice_host_t *host);
uint8_t c_ai_SaveContext(aice_host_t *host, const char *name);
uint8_t c_ai_LoadContext(aice_host_t *host, const char *name);

#endif
