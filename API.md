# libaice API

[`src/libaice.h`](src/libaice.h) exposes a LibLoad library (`LIBAICE.8xv`,
depending only on `FILEIOC`) for the TI-84 Plus CE.

## Pack Discovery

```c
typedef struct {
    char name[9];             /* Head AppVar name (1-8 chars, NUL-terminated) */
    char title[24];           /* Display title from pack header */
    char desc[40];            /* Short pack description */
    uint16_t n_cores;         /* Number of trained core responses/facts */
    uint8_t n_parts;          /* Number of AppVars in this pack chain (>= 1) */
    uint8_t flags;            /* Pack flags (bit 0: symbolic math router enabled) */
} ai_pack_info_t;

uint8_t ai_ScanPacks(ai_pack_info_t *out, uint8_t max_packs);
```

Scans Flash/RAM via `ti_Detect` for installed `LAIP` v4 head AppVars, follows
their `next_name` chains to verify every shard is present, and writes metadata
for up to `max_packs` packs.

## Session Lifecycle

```c
uint8_t ai_Init(const ai_options_t *options);
uint8_t ai_SetDirections(const char *directions);
uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user);
uint8_t ai_Forget(void);
uint8_t ai_Close(void);
uint8_t ai_SaveContext(const char *name);
uint8_t ai_LoadContext(const char *name);
```

- **`ai_Init(options)`**: Opens the pack named in `options->pack` (or auto-selects
  `"SNARK"` / the first installed `LAIP` v4 pack when `options == NULL` or
  `options->pack == NULL`). Returns `AI_ERR_NO_LANGUAGE` (`8`) if no pack is
  installed, `AI_ERR_PACK` (`6`) if a chained shard is missing/corrupted, or
  `AI_ERR_MODEL` (`5`) if weights metadata is invalid.
- **`ai_Request(input, output, output_size, callback, user)`**: Runs the `<5 ms`
  symbolic math solver when enabled by the pack (`LAIP_FLAG_MATH`), otherwise
  featurizes `input`, runs the multiplicative word-modulated HyperNet (`W1`,
  `WM`, `W2`, `unk_head`, `EO`/`EC`/`EZ`, `T01`/`T12`, `M01`/`M12`) with
  streaming top-24 `EXP_LUT` softmax sampling directly from Flash pointers, and
  substitutes `{TOPIC}` when applicable.
- **`ai_SaveContext` / `ai_LoadContext`**: Saves/restores turn & anti-repeat state
  plus conversation preference memory (`pref_bias`, liked/disliked cores) into
  `LibAISav.8xv` (`AISV` v5, `104 B`), automatically preloading matching-pack
  preferences on `ai_Init`, auto-saving dirty feedback on `ai_Close`, and
  switching pack chains on `ai_LoadContext` if `sv.pack_name` differs.

## Error Codes

`AI_OK` (`0`), `AI_ERR_ARGUMENT` (`2`), `AI_ERR_NOT_INITIALIZED` (`3`),
`AI_ERR_MODEL` (`5`), `AI_ERR_PACK` (`6`), `AI_ERR_STORAGE` (`7`),
`AI_ERR_NO_LANGUAGE` (`8`), `AI_ERR_MODE` (`9`), `AI_ERR_CANCELLED` (`11`),
`AI_ERR_BUSY` (`12`).
