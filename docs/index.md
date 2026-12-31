---
title: libaice
---

# libaice

libaice is an offline conversational AI engine that runs entirely on a TI-84
Plus CE. It requires no internet connection or host computer. Shipped as a
[LibLoad](https://github.com/CE-Programming/toolchain) library in eZ80
assembly, it runs a 2-layer whole-word ternary language model directly on the
calculator at about **207–217 ms per full word (~4.6–4.8 words/sec)**. Any CE
program can call it from C or assembly.

**On this page:** [Overview](#overview) · [Packs and installation](#packs-and-installation) ·
[Memory and speed](#memory-and-speed) · [Example chat app](#example-chat-app) ·
[API reference](#api-reference) · [Saved conversations](#saved-conversations) ·
[Limits](#limits)

---

## Overview

libaice is organized into three layers:

| Layer | Where it lives | What it does |
| --- | --- | --- |
| Library (`LIBAICE`) | `libaice.8xv` (~41 KB) | Runs the engine, loads multi-part packs, validates CRC-32s, normalizes input, handles streaming and saved chats. |
| Language pack (`AILANG`) | `AILANG.8xv` + `AILANG1..3.8xv` (~228 KB total, archived) | 2-layer whole-word ternary GRU (`840,848` weights, `V = 2,048` words, `H = 220`, `E = 128`), causal self-attention (`K = 32`), 11-bit n-gram table, and default directions. Required for `NORMAL` mode. |
| Subject pack (optional) | One archived AppVar (~25–29 KB) | Adds a `U = 64` domain expert, 11-bit n-gram fluency boosts, and verified quick-reference fact cards on top of `AILANG`. |

### Reasoning levels

| Level | Requirements | Speed (CEmu, 48 MHz) | Notes |
| --- | --- | --- | --- |
| `AI_REASONING_MINIMAL` | `LIBAICE` only (no `AILANG`) | ~2 ms per reply | Lightweight built-in engine; uses a 256-byte built-in buffer (or caller buffer). |
| `AI_REASONING_NORMAL` | `AILANG` (+ `AILANG1..3`) + optional subject pack + `AI_GEN_CONTEXT` RAM | ~207 ms/word (`AILANG`), ~210–217 ms/word (with subject pack) | 4-AppVar whole-word 2-layer generative engine (`ARCH_WORD2 = 6`) with attention, subject experts, and verified fact cards. Also backward compatible with legacy 1-AppVar packs (`arch 1, 2, 5`, ~69–73 ms/subword). |
| `AI_REASONING_HIGH` | Planned | — | Not yet implemented (returns `AI_ERR_MODE`). |

### How replies work

- **Whole-word generation (`V = 2,048`):** Unlike subword tokenizers that can
  stitch fragments into misspelled non-words, `ARCH_WORD2` generates complete
  alphanumeric English words (`ez80`, `2nd`, `3x`, `d40000h`, etc.) with
  causal self-attention, repetition penalties, Min-P filtering, and no-repeat
  3-gram blocking.
- **Verified fact cards:** Subject packs include a compact table of verified
  concept and reference cards stored in Flash (115 cards across all 5 packs).
  When your question matches a card, libaice responds accurately and
  immediately while keeping the 2-layer hidden state and attention memory
  updated for follow-up questions.
- **Unrestricted input:** Numbers and math expressions pass to the model as
  written. Hint-first tutoring in educational packs is learned behavior, not a
  hard lock.

## Packs and installation

All calculator-ready release files are in `bin/` (after `make all chat`).
Keep model packs **archived** on your TI-84 Plus CE so they read directly
from Flash without using RAM:

1. **LibLoad** and **FILEIOC** from the CE C Libraries bundle, if not already
   installed (`AICHAT.8xp` needs no additional libraries)
2. `bin/libaice.8xv` (~41 KB, archived)
3. Required base language pack (4 archived AppVars, ~228 KB total):
   - `bin/AILANG.8xv` (~54 KB) — main header, vocab, output/attention weights, n-gram table
   - `bin/AILANG1.8xv` (~59 KB) — embeddings, magnitudes, logit biases
   - `bin/AILANG2.8xv` (~52 KB) — Layer 1 recurrent weights
   - `bin/AILANG3.8xv` (~63 KB) — Layer 2 recurrent weights
4. Any optional subject packs you want (archived):

| Pack | AppVar size | Focus |
| --- | ---: | --- |
| `bin/AIMATH.8xv` | ~29 KB | Algebra, calculus I–III, linear algebra, diff eq, statistics (41 fact cards) |
| `bin/AISCI.8xv` | ~27 KB | Physics, chemistry, biology (24 fact cards) |
| `bin/AIEZ80.8xv` | ~28 KB | TI-84 Plus CE hardware and eZ80 ADL assembly (30 fact cards) |
| `bin/AIBLUE.8xv` | ~25 KB | Calculator defensive security / blue team (10 fact cards) |
| `bin/AIRED.8xv` | ~25 KB | Calculator security research / red team (10 fact cards) |

5. Optional interactive chat client: `bin/AICHAT.8xp` (~10 KB)

*(Do not transfer `bin/libaice.lib` to the calculator — it is the CEdev
LibLoad link descriptor for your development machine.)*

### Pack safety and compatibility

- Packs are unsigned and open-format; anyone can build one (see
  [PACKFORMAT.md](https://github.com/cagscalclabs/libaice/blob/main/PACKFORMAT.md)).
- Pack files are **data only** and are never executed.
- Before using any pack or part, libaice checks its magic, back-reference,
  CRC-32, section bounds, vocabulary structure, and lookup tables. Part AppVars
  are opened sequentially and closed immediately so multi-part packs never
  exhaust `fileioc`'s 5-slot handle limit.
- Each subject pack and part file is bound to the exact `AILANG` build it was
  created for. If a pack is missing, damaged, or mismatched, `ai_Init` refuses
  it cleanly with `AI_ERR_PACK` (or `AI_ERR_NO_LANGUAGE` for `AILANG` or a
  missing part).

## Memory and speed

All model weights, fluency tables, and fact cards are read straight from
archived AppVars in Flash—nothing is copied into RAM.

| Resource | Size |
| --- | --- |
| Library (`libaice.8xv`) | ~41 KB |
| Base language pack (`AILANG` + `AILANG1..3`) | ~228 KB total (archived) |
| Subject pack (`AI*.8xv`) | ~25–29 KB each (archived) |
| Base + all 5 subject packs | ~363 KB total (~12% of CE Archive) |
| Caller RAM for `NORMAL` (`AI_GEN_CONTEXT`) | 27,135 bytes |
| Recommended output buffer (`AI_OUTPUT_CAPACITY`) | 1,024 bytes (any `output_size` up to 65,535 accepted) |
| Saved conversation AppVar (`LAIC`) | ~460 bytes to ~4.9 KB (RAM) |

Performance measured in CEmu at 48 MHz:

- **`AI_REASONING_NORMAL` (`AILANG` + `AILANG1..3`):** ~207 ms per full word (~4.8 words/sec)
- **`AI_REASONING_NORMAL` (with subject pack):** ~210–217 ms per full word
  (matched fact-card replies are significantly faster because they skip token sampling)
- **`AI_REASONING_MINIMAL`:** ~2 ms per reply
- **Consistent speed:** The engine automatically chooses a bank-safe 2-stripe
  table layout inside your `AI_GEN_CONTEXT` buffer, giving **0% 64 KiB
  bank-crossing fallback** regardless of where the buffer sits in RAM.

## Example chat app

An interactive TI-84 Plus CE chat program (`AICHAT.8xp`) is included in `chat/`
and built with `make chat`:

- Streams replies word by word directly into a scrollable chat view (press
  `CLEAR` mid-reply to cancel generation).
- Type prompts using the calculator's keyboard (`ALPHA` / `2ND` / numbers /
  math operators / `DEL` / `ENTER`).
- Press **`MODE`** (or **`Y=`**) to switch or disable subject packs on the fly
  (`General / None`, `AIMATH`, `AISCI`, `AIEZ80`, `AIBLUE`, `AIRED` — with
  automatic detection of which packs are installed).
- Press **`GRAPH`** for New Chat (`ai_Forget`), **`STAT`** / **`WINDOW`** to
  Save/Load the chat (`ai_SaveContext` / `ai_LoadContext`), and **`CLEAR`** on
  an empty prompt to exit.

## API reference

Run `make install` to copy `src/libaice.h` into `$(CEDEV_TOOLCHAIN)/include/`
and `bin/libaice.lib` into `$(CEDEV_TOOLCHAIN)/lib/libload/`. Then `#include
<libaice.h>` in any CEdev C program—LibLoad resolves every symbol
automatically. Every function returns `AI_OK` (`0`) or an error code.

### Quick start

```c
#include <tice.h>
#include <libaice.h>

static uint8_t ram[AI_GEN_CONTEXT];
static char reply[AI_OUTPUT_CAPACITY];

int main(void) {
    ai_options_t o = {
        sizeof o,
        AI_MODE_CHAT,
        ram, sizeof ram,
        "AIMATH",            /* or NULL for AILANG only */
        AI_REASONING_NORMAL,
        0                    /* RNG seed; 0 picks a default */
    };

    if (ai_Init(&o) == AI_OK) {
        if (ai_Request("what is an eigenvalue?", reply, sizeof reply, NULL, NULL) == AI_OK) {
            os_PutStrFull(reply);
        }
        ai_Close();
    }
    return 0;
}
```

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
| `ai_Init` | Starts a session, verifies `AILANG` (plus any parts `AILANG1..3`) and the optional subject pack, and loads default directions. Calling it again resets the session. Passing `NULL` starts `AI_REASONING_MINIMAL` with the built-in buffer. |
| `ai_SetDirections` | Sets standing instructions (up to 160 printable ASCII characters) fed before the next request. Passing `NULL` restores the pack's default directions. |
| `ai_Request` | Sends one prompt (printable ASCII, up to 160 characters) and writes the NUL-terminated reply into `output` (up to `output_size`, `1..65,535`; `AI_OUTPUT_CAPACITY` is `1,024`). `output` must not overlap `input`. |
| `ai_Forget` | Clears conversation history while keeping open packs and directions. |
| `ai_Close` | Closes the active session. |
| `ai_SaveContext` | Saves the conversation state to an AppVar (1–8 alphanumeric characters, letter first). |
| `ai_LoadContext` | Restores a saved conversation into an open session that uses the same reasoning level, packs, and buffer size. |

### Options

```c
typedef struct {
    uint8_t size;           /* sizeof(ai_options_t) */
    uint8_t mode;           /* AI_MODE_CHAT (JSON and FILE: planned) */
    void *context;          /* caller RAM; NORMAL needs AI_GEN_CONTEXT (27,135 B) */
    size_t context_size;
    const char *pack;       /* subject pack AppVar name, or NULL */
    uint8_t reasoning;      /* AI_REASONING_MINIMAL or AI_REASONING_NORMAL */
    uint24_t seed;          /* NORMAL sampling seed; 0 picks a default */
} ai_options_t;
```

### Streaming and cancellation

Pass a callback to `ai_Request` to display text as it is generated or let the
user cancel mid-reply:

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

- `output` is NUL-terminated on every callback, and reported text never changes
  retroactively—your UI can append `text` directly without redrawing.
- Returning a non-zero value stops generation and returns `AI_ERR_CANCELLED`,
  keeping the partial reply in `output`.
- Your callback may draw to the screen and scan keys, but must not call any
  `ai_*` function (returns `AI_ERR_BUSY`) or modify `output` or the context
  buffer.

### Error codes

| Code | Name | Meaning |
| ---: | --- | --- |
| 0 | `AI_OK` | Success |
| 1 | `AI_ERR_UNIMPLEMENTED` | Not available in this build |
| 2 | `AI_ERR_ARGUMENT` | Invalid pointer, length, capacity, or AppVar name |
| 3 | `AI_ERR_NOT_INITIALIZED` | No active session |
| 4 | `AI_ERR_CAPACITY` | Context buffer too small |
| 5 | `AI_ERR_MODEL` | Built-in model data damaged |
| 6 | `AI_ERR_PACK` | Subject pack or part damaged, or built for another `AILANG` |
| 7 | `AI_ERR_STORAGE` | Save file missing, damaged, mismatched, or refused |
| 8 | `AI_ERR_NO_LANGUAGE` | `AILANG` (or a required part `AILANG1..3`) missing |
| 9 | `AI_ERR_MODE` | Mode or reasoning level not supported |
| 10 | `AI_ERR_FILE` | File input missing (planned mode) |
| 11 | `AI_ERR_CANCELLED` | Stopped by the progress callback |
| 12 | `AI_ERR_BUSY` | An `ai_*` function was called from inside a callback |

### Program integration notes

- **One session at a time:** Calls are synchronous.
- **Hardware cursor RAM (`$E30800`–`$E30BFF`):** During `NORMAL` replies,
  libaice temporarily disables and restores the LCD hardware cursor while using
  cursor image RAM for fast execution. If your program displays a hardware
  cursor, redraw its image after `ai_Request` (and pass your own buffer if
  using `MINIMAL`).

## Saved conversations

Because the model keeps conversation memory in a fixed-size state rather than a
growing transcript, saves are compact: about **460 bytes** without attention
memory, or up to **4.9 KB** with full 128-token attention memory (`ARCH_WORD2`
2-layer state).

- **Compatibility:** A save can only be loaded into a session with the same
  reasoning level, packs, and buffer size; mismatches return `AI_ERR_STORAGE`
  without altering the current session.
- **Safe writes:** `ai_SaveContext` writes to a temporary AppVar first before
  replacing an existing save, and refuses to overwrite any AppVar that is not
  already a libaice save (so it cannot overwrite libraries or user data).
- **Storage location:** Saves are created in RAM so they never trigger an
  unexpected OS garbage-collect prompt; your program can archive them with
  `ti_SetArchiveStatus` if desired. `ai_LoadContext` reads from RAM or archive.

## Limits

- **Not yet tested on physical hardware:** All verification and timings are
  from CEmu at 48 MHz.
- **Small-model accuracy:** Verified fact cards give accurate answers on
  covered topics, while open-ended neural replies from a ~164 KiB ternary model
  can still be wrong. Treat open-ended replies as a study aid, not an
  authoritative reference.
- **Long conversations:** A recurrent state gradually forgets earlier turns
  over long chats.
- **Tutoring behavior:** Hint-first tutoring is learned, not enforced—a subject
  pack may still give away an answer.
- **Planned features:** `AI_MODE_JSON`, `AI_MODE_FILE`, and `AI_REASONING_HIGH`
  are not yet implemented.

---

Source: [github.com/cagscalclabs/libaice](https://github.com/cagscalclabs/libaice).
Credits: Qwen3-32B-AWQ (Apache-2.0), Qwen2.5 (Apache-2.0),
smol-smoltalk (Apache-2.0), and potion-base-8M (MIT).
