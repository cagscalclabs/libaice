#ifndef LIBAICE_H
#define LIBAICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Provisional libload ABI 1. Only use the output buffer on AI_OK. */
#define AI_OK 0
#define AI_ERR_UNIMPLEMENTED 1

#define AI_ERR_ARGUMENT 2
#define AI_ERR_NOT_INITIALIZED 3
#define AI_ERR_CAPACITY 4
#define AI_ERR_MODEL 5
#define AI_ERR_PACK 6
#define AI_ERR_STORAGE 7
#define AI_CONTEXT_MAX 32768u
#define AI_INPUT_MAX 160
#define AI_OUTPUT_CAPACITY 128

/* One RAM session. Forget and Close do not currently touch storage.
 * Input must be readable through NUL or 161 bytes. Output must be writable
 * for capacity bytes, disjoint from input. Capacity includes the final NUL.
 * A failed call leaves output and session progress unchanged. */
uint8_t ai_Init(void);
uint8_t ai_Prompt(const char *input, char *output, size_t capacity);
uint8_t ai_Forget(void);
uint8_t ai_Close(void);
/* Supply even-sized writable RAM (2..32768 bytes) until Close. Do not
 * alias prompt buffers or modify context while the session is open. */
uint8_t ai_InitEx(void *context, size_t bytes);
/* Use one read-only educational AppVar for this prompt. */
uint8_t ai_PromptEx(const char *input, char *output, size_t capacity, const char *pack_name);

#ifdef __cplusplus
}
#endif

#endif
