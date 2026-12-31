#ifndef LIBAICE_H
#define LIBAICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* libload interface. See API.md. Only use the output buffer on AI_OK
 * (or AI_ERR_CANCELLED, which leaves the partial reply). */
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
/* Caller RAM for libAICE v8 (ARCH_XFORMER = 8): 76,800 bytes — fits cleanly
 * inside the spare second half of 8bpp VRAM at (void*)0xD52C00 (0xD52C00..0xD657FF),
 * holding the 10 KiB 2-bit Lloyd-Max LUT, 40 KiB 5-layer KV cache, logits, and scratch. */
#define AI_GEN_CONTEXT  76800u
#define AI_VRAM_CONTEXT ((void *)0xD52C00u)

#define AI_MODE_CHAT 0
#define AI_MODE_JSON 1          /* not yet: AI_ERR_MODE */
#define AI_MODE_FILE 2          /* not yet: AI_ERR_MODE */

#define AI_REASONING_MINIMAL 0  /* built-in engine; no AILANG needed */
#define AI_REASONING_NORMAL 1   /* AILANG, one layer; needs AI_GEN_CONTEXT bytes of context */
#define AI_REASONING_HIGH 2     /* not yet: AI_ERR_MODE */

typedef struct {
    uint8_t size;           /* sizeof(ai_options_t); 12 accepted (no seed) */
    uint8_t mode;           /* AI_MODE_* */
    void *context;          /* MINIMAL: NULL for the built-in 256 bytes */
    size_t context_size;    /* MINIMAL: even, 2..32768 */
    const char *pack;       /* MINIMAL: built-in engine pack name, or NULL */
    uint8_t reasoning;      /* AI_REASONING_* */
    uint24_t seed;          /* NORMAL sampling seed; 0 picks one */
} ai_options_t;

#define AI_STATUS_DIRECTIONS 0   /* reading the directions, before the input */
#define AI_STATUS_INPUT 1
#define AI_STATUS_REPLY 2
#define AI_STATUS_DONE 3

typedef struct {
    uint8_t size;           /* sizeof(ai_progress_t) */
    uint8_t status;         /* AI_STATUS_* */
    size_t tokens_in;
    size_t tokens_in_total;
    size_t tokens_out;
    size_t bytes_out;       /* reply bytes in output so far, excluding the NUL */
    const char *text;       /* new final characters, inside output */
    uint8_t text_len;       /* 0 outside AI_STATUS_REPLY */
} ai_progress_t;

/* Return 0 to continue, anything else to stop the reply where it is. */
typedef uint8_t (*ai_callback_t)(const ai_progress_t *progress, void *user);

/* Input must be readable through NUL or 161 bytes. Output must be writable
 * for output_size bytes, disjoint from input; output_size includes the NUL. */
uint8_t ai_Init(const ai_options_t *options);   /* NULL: chat, MINIMAL, built-in buffer */
uint8_t ai_SetDirections(const char *directions);
uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user);
uint8_t ai_Forget(void);
uint8_t ai_Close(void);
/* Save the open conversation to AppVar name (1-8 letters/digits, letter
 * first; an existing AppVar is replaced only if it is a save). Left in RAM.
 * Load restores it into the open session, which must use the same reasoning
 * level, packs and buffer size; AI_ERR_STORAGE otherwise or if damaged. */
uint8_t ai_SaveContext(const char *name);
uint8_t ai_LoadContext(const char *name);

#ifdef __cplusplus
}
#endif

#endif
