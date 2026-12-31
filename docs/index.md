---
title: libaice
---

# libaice

`libaice` is an offline conversational AI engine for the TI-84 Plus CE. It
combines a **1.48M-parameter 5-layer 2-bit Lloyd-Max Transformer
(`ARCH_XFORMER = 8`)**, a **Weighted Flash Knowledge Bank (173 entries)**, and
a **<10 ms deterministic symbolic math router** inside a single **507 KiB Flash
App (`libAICE`)** invoked through a **415-byte
[LibLoad](https://github.com/CE-Programming/toolchain) jump-table stub**. No
network connection or host computer is required.

**On this page:** [Overview](#overview) · [Installation](#installation) ·
[Memory and speed](#memory-and-speed) · [Example chat app](#example-chat-app) ·
[API reference](#api-reference) · [Saved conversations](#saved-conversations) ·
[Limits](#limits)

---

## Overview

`libaice` v8 is split into two installed pieces on the calculator:

| Component | File / Location | Size | Role |
| --- | --- | ---: | --- |
| Flash App (`libAICE`) | Installed via `AICEINST.8xp` + `AICE.0..7.8xv` | `506.9 KiB` (`519,044 B`) | Contiguous Flash App containing the 1.48M 2-bit Transformer weights (`401 KiB`), ASCII BPE (`29 KiB`), Weighted KB (`28 KiB`), Cursor-RAM 2-bit kernels (`755 B`), hardware-`MLT` rescalers/MQA, and symbolic math router. Uses **0 bytes of `.bss`/`.data`** when called via LibLoad. |
| LibLoad stub (`LIBAICE`) | `bin/libaice.8xv` (archived) | `415 bytes` | Locates `libAICE` via `ti.FindAppStart`, verifies `"AICETB"` at fixed offset `+0x40`, patches its 7 jump slots, and forwards `ai_*` calls with a 24-byte `aice_host_t` (`fileioc` hooks + caller state pointer). |

### How replies work

1. **Symbolic math router (`5–7 ms`):** Exact 24-bit integer/rational parser
   handles variable counting (`HOW MANY VARIABLES IN THE EQUATION 9x+7y`),
   degree/terms, linear & quadratic solving (`solve 3x+4=19`,
   `solve x^2-5x+6=0`), factoring, symbolic polynomial derivatives/integrals,
   and parenthesized arithmetic deterministically before the neural model runs.
2. **Weighted Flash Knowledge Bank (`28 KiB`, 173 entries):** IDF-weighted
   DJB2-16 keyword matching + sentence selection scores curated science, math,
   eZ80, and CE security knowledge entries (optionally biased by `opt.pack`
   Subject Focus: `AIMATH`, `AISCI`, `AIEZ80`, `AIBLUE`, `AIRED`).
3. **5-Layer 2-bit Lloyd-Max Transformer (`ARCH_XFORMER = 8`):** Grounded RAG
   decoding with context-trigram/bigram copy boost and 3-gram repeat blocking.
   Responds naturally to general chat, synthesizes accurate grounded answers
   from retrieved KB entries, and honestly reports when a topic is outside its
   knowledge bank — with **zero refusal/withholding templates**.

## Installation

All calculator-ready release files live in `bin/` (built with `make all chat`):

1. Install **LibLoad** and **FILEIOC** from the CE C Libraries bundle if not
   already present.
2. Transfer `bin/AICEINST.8xp` and `bin/AICE.0.8xv` .. `bin/AICE.7.8xv` to your
   calculator and run `Asm(prgmAICEINST)` once to install the `libAICE` Flash
   App (`506.9 KiB`). Choose **Yes** at *"Delete installer files?"* to remove
   the temporary shards.
3. Transfer `bin/libaice.8xv` (**`415 bytes`**, keep archived) and optionally
   `bin/AICHAT.8xp` (`10.4 KiB`).

*(Do not transfer `bin/libaice.lib` to the calculator — install it into CEdev
on your computer via `make install`.)*

## Memory and speed

All model weights, BPE merge tables, and Knowledge Bank entries execute and
read directly from Flash. Runtime working memory (`76,800 B`) fits inside the
spare second half of zero-wait-state VRAM when the caller uses 8bpp LCD mode.

| Resource | Size |
| --- | --- |
| Installed `libAICE` Flash App | `519,044 B` (`506.9 KiB <= 512 KiB`) |
| Resident LibLoad stub (`libaice.8xv`) | `415 bytes` |
| Flash App `.bss` / `.data` touched by API | `0 bytes` |
| Caller context buffer (`AI_GEN_CONTEXT`) | `76,800 bytes` (`AI_VRAM_CONTEXT = (void *)0xD52C00`) |
| Cursor RAM hot kernels (`0xE30800`) | `755 / 1,020 bytes` (`q2_build_lut`, `q2_matvec_rows20/8`) |
| Recommended output buffer (`AI_OUTPUT_CAPACITY`) | `1,024 bytes` |
| Saved session AppVar (`AICS8`) | `179 bytes` (RAM) |

Measured in CEmu at 48 MHz (100% bit-exact match with Python `IntXFormer8`):

- **Symbolic math router:** `5–7 ms` per reply
- **1.48M 5-layer Transformer (`ARCH_XFORMER = 8`):** `~2.0–2.5 s/token`
  (`~1.8 s/tok` prefill with output-head skipping, `~2.5 s/tok` decode)

## Example chat app

An interactive 8bpp TI-84 Plus CE chat program (`bin/AICHAT.8xp`, `10.4 KiB`)
is included in `chat/` and built with `make chat`:

- Runs in 8bpp palettized LCD mode (`0xD40000..0xD52BFF`) with a built-in 5×7
  bitmap font, giving `0xD52C00..0xD657FF` (`76,800 B`) directly to `libAICE`.
- Streams tokens incrementally with zero full-screen flicker (`CLEAR` cancels
  mid-reply).
- Disables TI-OS APD during active generation and re-enables it when idle;
  cleanly clears VRAM and restores 16bpp TI-OS mode on exit.
- **Controls:** `ALPHA`/`TRACE` cycles `abc`/`ABC`/`123`, `2ND` one-shot
  digits & symbols, `Y=`/`MODE` opens Subject Focus menu, `ZOOM` saves chat
  (`AICHATSV`), `WINDOW` loads chat, `GRAPH` starts a new chat, `UP`/`DOWN`
  scrolls history, `CLEAR` clears input or exits when empty.

## API reference

Run `make install` to copy `src/libaice.h` to `$(CEDEV_TOOLCHAIN)/include/` and
`bin/libaice.lib` to `$(CEDEV_TOOLCHAIN)/lib/libload/`. Then `#include
<libaice.h>` in any CEdev C program. Every function returns `AI_OK` (`0`) or
an error code.

### Functions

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

| Function | Description |
| --- | --- |
| `ai_Init` | Locates `libAICE` via `ti.FindAppStart`, verifies the `+0x40` export table, patches the stub jump table, initializes the `76,800 B` caller context, and loads Cursor-RAM kernels. Returns `AI_ERR_NO_LANGUAGE` (`8`) if `libAICE` is not installed. |
| `ai_SetDirections` | Stores optional standing directions (up to 160 printable ASCII chars). `NULL` clears directions. |
| `ai_Request` | Routes math prompts to the `<10 ms` symbolic solver, otherwise retrieves from the Weighted KB and runs `ARCH_XFORMER = 8`, writing NUL-terminated text into `output` (up to `output_size`). |
| `ai_Forget` | Resets conversation turn state and KV cache while keeping the session open. |
| `ai_Close` | Closes the active session and clears the state pointer. |
| `ai_SaveContext` | Saves session metadata (active subject focus, turn count, seed, directions) to a `179 B` `AICS8` AppVar in RAM; refuses to overwrite non-`AICS8` AppVars. |
| `ai_LoadContext` | Restores a saved `AICS8` AppVar into the open session. |

### Options

```c
typedef struct {
    uint8_t size;           /* sizeof(ai_options_t) */
    uint8_t mode;           /* AI_MODE_CHAT (JSON and FILE: planned) */
    void *context;          /* AI_VRAM_CONTEXT ((void *)0xD52C00) in 8bpp mode */
    size_t context_size;    /* AI_GEN_CONTEXT (76,800 bytes) */
    const char *pack;       /* optional KB Subject Focus: "AIMATH", "AISCI", "AIEZ80", "AIBLUE", "AIRED", or NULL */
    uint8_t reasoning;      /* AI_REASONING_NORMAL (or AI_REASONING_MINIMAL) */
    uint24_t seed;          /* RNG seed; 0 picks a default */
} ai_options_t;
```

### Streaming and cancellation

```c
typedef struct {
    uint8_t size;
    uint8_t status;         /* AI_STATUS_DIRECTIONS, _INPUT, _REPLY, _DONE */
    size_t tokens_in;
    size_t tokens_in_total;
    size_t tokens_out;
    size_t bytes_out;       /* reply bytes written so far, excluding NUL */
    const char *text;       /* new characters for this step, inside output */
    uint8_t text_len;       /* 0 outside AI_STATUS_REPLY */
} ai_progress_t;

typedef uint8_t (*ai_callback_t)(const ai_progress_t *progress, void *user);
```

- `output` is NUL-terminated on every callback; reported `text` never changes
  retroactively.
- Returning a non-zero value cancels generation and returns `AI_ERR_CANCELLED`,
  leaving the partial reply in `output`.
- Do not call any `ai_*` function from inside a callback (`AI_ERR_BUSY`).

### Error codes

| Code | Name | Meaning |
| ---: | --- | --- |
| 0 | `AI_OK` | Success |
| 1 | `AI_ERR_UNIMPLEMENTED` | Not available in this build |
| 2 | `AI_ERR_ARGUMENT` | Invalid pointer, length, capacity, or AppVar name |
| 3 | `AI_ERR_NOT_INITIALIZED` | No active session |
| 4 | `AI_ERR_CAPACITY` | Context buffer smaller than `AI_GEN_CONTEXT` (`76,800 B`) |
| 5 | `AI_ERR_MODEL` | `libAICE` export table or embedded model blob invalid |
| 6 | `AI_ERR_PACK` | Pack error (reserved) |
| 7 | `AI_ERR_STORAGE` | Save file missing, damaged, or non-`AICS8` AppVar |
| 8 | `AI_ERR_NO_LANGUAGE` | `libAICE` Flash App is not installed |
| 9 | `AI_ERR_MODE` | Mode or reasoning level not supported |
| 10 | `AI_ERR_FILE` | File input missing (planned mode) |
| 11 | `AI_ERR_CANCELLED` | Stopped by the progress callback |
| 12 | `AI_ERR_BUSY` | An `ai_*` function was called from inside a callback |

## Saved conversations

`ai_SaveContext` writes a `179-byte` `AICS8` AppVar in RAM storing active
Subject Focus, turn count, RNG seed, and standing directions. It refuses to
overwrite any existing AppVar that does not begin with `"AICS8\0"`.

## Limits

- **Hardware APD during long prompts:** Clients should call `os_DisableAPD()`
  around `ai_Request` (as `AICHAT.8xp` does) and re-enable it afterward.
- **Cursor RAM (`0xE30800`–`0xE30BFF`):** `libAICE` copies its 755-byte 2-bit
  kernels to Cursor RAM at the start of each neural request.
- **Knowledge scope:** Topics covered in the 173-entry Knowledge Bank or
  symbolic math router answer with high accuracy; uncovered factual trivia
  honestly returns *"I don't have information on that in my knowledge bank."*
- **Planned features:** `AI_MODE_JSON`, `AI_MODE_FILE`, and `AI_REASONING_HIGH`
  return `AI_ERR_MODE`.
