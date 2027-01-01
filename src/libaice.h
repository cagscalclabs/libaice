#ifndef LIBAICE_H
#define LIBAICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AI_RELEASE_VERSION "1.0"
#define AI_ENGINE_REVISION 8

/* LibLoad interface for libaice. The LibLoad ABI version is independent
 * of the release version and the LAIP engine revision.
 * The model is retrieval based. Quantized classifiers select stored facts.
 * It does not generate text.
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
    const char *pack;       /* head AppVar name, e.g. CYBER1, or NULL for auto */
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

/* Metadata returned by ai_ScanPacks() for each installed subject. */
typedef struct {
    char name[9];             /* Head AppVar name (1-8 chars, NUL-terminated) */
    char title[24];           /* Display title from pack header */
    char desc[40];            /* Short pack description */
    uint16_t n_cores;         /* Number of trained core responses/facts */
    uint8_t n_parts;          /* Number of installed subject AppVars (>= 1) */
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

/* Teach a fact of up to 250 characters. It is stored in the training AppVar
 * of a subject (CYBER1 or CYBER gives CYBERT), or in AI_GENERAL_TRAINING when
 * pack is NULL. Every session also searches the general file. The same
 * statement can be taught again to associate it with more prompts.
 *
 * context is the recent chat, oldest first, or NULL. Start each prompt with
 * '>' on its own line, followed by the reply on the next line:
 *     > what is the router password\nNo matching entry in this pack.\n
 * The last four prompts are compared with the statement. Related ones, and a
 * final prompt that had no answer, will return this fact in future chats.
 *
 * Works with or without an open session. The AppVar is left in RAM, where a
 * RAM clear erases it. Archive it when your program can show the OS prompt. */
#define AI_GENERAL_TRAINING "LibAITrn"  /* also a pack name for ai_Init */
uint8_t ai_Train(const char *statement, const char *context, const char *pack);

/* Enumerate installed LAIP v5-v8 head AppVars in Flash/RAM. Returns count written
 * (up to max_packs). */
uint8_t ai_ScanPacks(ai_pack_info_t *out, uint8_t max_packs);

#ifdef __cplusplus
}
#endif

#endif
