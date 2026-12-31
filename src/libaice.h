#ifndef LIBAICE_H
#define LIBAICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LibLoad interface for libaice (LAIP v4 Chained HyperNet AppVar Engine).
 * Only use the output buffer on AI_OK (or AI_ERR_CANCELLED, which leaves
 * any partial reply written so far).
 */
#define AI_OK 0
#define AI_ERR_UNIMPLEMENTED 1
#define AI_ERR_ARGUMENT 2
#define AI_ERR_NOT_INITIALIZED 3
#define AI_ERR_CAPACITY 4
#define AI_ERR_MODEL 5
#define AI_ERR_PACK 6
#define AI_ERR_STORAGE 7
#define AI_ERR_NO_LANGUAGE 8
#define AI_ERR_MODE 9
#define AI_ERR_FILE 10
#define AI_ERR_CANCELLED 11
#define AI_ERR_BUSY 12

#define AI_CONTEXT_MAX 32768u
#define AI_INPUT_MAX 160
#define AI_OUTPUT_CAPACITY 1024
#define AI_GEN_CONTEXT 0u
#define AI_VRAM_CONTEXT NULL

#define AI_MODE_CHAT 0
#define AI_MODE_JSON 1          /* reserved: AI_ERR_MODE */
#define AI_MODE_FILE 2          /* reserved: AI_ERR_MODE */

#define AI_REASONING_MINIMAL 0  /* active pack (or auto-detected default) */
#define AI_REASONING_NORMAL 1   /* active pack (identical fast integer engine) */
#define AI_REASONING_HIGH 2     /* reserved: AI_ERR_MODE */

typedef struct {
    uint8_t size;           /* sizeof(ai_options_t); 12 accepted (no seed) */
    uint8_t mode;           /* AI_MODE_* */
    void *context;          /* optional caller state buffer, or NULL */
    size_t context_size;    /* ignored when context is NULL */
    const char *pack;       /* head AppVar name of LAIP v4 pack group, or NULL for auto */
    uint8_t reasoning;      /* AI_REASONING_* */
    uint24_t seed;          /* sampling seed; 0 picks one dynamically */
} ai_options_t;

#define AI_STATUS_DIRECTIONS 0
#define AI_STATUS_INPUT 1
#define AI_STATUS_REPLY 2
#define AI_STATUS_DONE 3

typedef struct {
    uint8_t size;             /* sizeof(ai_progress_t) */
    uint8_t status;           /* AI_STATUS_* */
    size_t tokens_in;
    size_t tokens_in_total;
    size_t tokens_out;
    size_t bytes_out;         /* reply bytes written so far, excluding NUL */
    const char *text;         /* new final characters, inside output */
    uint8_t text_len;         /* 0 outside AI_STATUS_REPLY */
} ai_progress_t;

/* Metadata returned by ai_ScanPacks() for each installed LAIP v4 pack group. */
typedef struct {
    char name[9];             /* Head AppVar name (1-8 chars, NUL-terminated) */
    char title[24];           /* Display title from pack header */
    char desc[40];            /* Short pack description */
    uint16_t n_cores;         /* Number of trained core responses/facts */
    uint8_t n_parts;          /* Number of AppVars in this pack chain (>= 1) */
    uint8_t flags;            /* Pack flags (bit 0: math router enabled) */
} ai_pack_info_t;

/* Return 0 to continue, anything else to stop the reply where it is. */
typedef uint8_t (*ai_callback_t)(const ai_progress_t *progress, void *user);

uint8_t ai_Init(const ai_options_t *options);
uint8_t ai_SetDirections(const char *directions);
uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user);
uint8_t ai_Forget(void);
uint8_t ai_Close(void);
uint8_t ai_SaveContext(const char *name);
uint8_t ai_LoadContext(const char *name);

/* Enumerate installed LAIP v4-v7 head AppVars in Flash/RAM. Returns count written
 * (up to max_packs). */
uint8_t ai_ScanPacks(ai_pack_info_t *out, uint8_t max_packs);

#ifdef __cplusplus
}
#endif

#endif
