# libaice

An offline conversational AI library for the TI-84 Plus CE. It runs a quantized
2-layer whole-word ternary language model directly on the calculator in eZ80
assembly via [LibLoad](https://github.com/CE-Programming/toolchain), with no
network connection or host computer required. Any CE program can call it from C
or assembly.

Full user documentation and API reference: **[docs/index.md](docs/index.md)**.
Engineering history and training ablations: **[ENGINEERING_LOG.md](ENGINEERING_LOG.md)**.

## Features

- **On-device whole-word text generation (`AI_REASONING_NORMAL`):** Runs a
  2-layer residual ternary GRU with causal self-attention (`840,848` ternary
  weights, `V = 2,048` whole-word vocabulary, `H = 220`, `E = 128`) split
  across 4 archived AppVars (`AILANG` + `AILANG1..3`). Decodes full English
  words at **~207–217 ms/word (~4.6–4.8 words/sec)** (measured in CEmu at
  48 MHz) using **27,135 bytes** of caller RAM (`AI_GEN_CONTEXT`, 0% 64 KiB
  bank-crossing cliff). Model weights are read straight from Flash.
- **Subject packs:** Optional archived AppVars (~25–29 KB each) add a `U = 64`
  domain expert, 11-bit n-gram fluency boosts, and verified quick-reference
  fact cards (115 total across all 5 subjects):
  - `AIMATH` — Math (algebra, calculus I–III, linear algebra, differential equations, statistics)
  - `AISCI` — Science (physics, chemistry, biology)
  - `AIEZ80` — TI-84 Plus CE hardware and eZ80 ADL assembly
  - `AIBLUE` — Calculator defensive security (blue team)
  - `AIRED` — Calculator security research (red team)
- **Built-in lightweight mode (`AI_REASONING_MINIMAL`):** Works with no model
  packs installed (~2 ms per reply, 256 bytes of built-in state).
- **Streaming, long replies, directions, and saved chats:** Stream replies word
  by word with a progress callback (with cancellation support), up to
  `AI_OUTPUT_CAPACITY` (**1,024 bytes**, with `ai_Request` accepting any
  `output_size` up to 65,535 bytes and up to 192 reply tokens), set standing
  instructions via `ai_SetDirections`, and save or resume conversations via
  `ai_SaveContext` / `ai_LoadContext`.
- **Example chat app (`AICHAT.8xp`):** Included in [chat/](chat/) (`make chat`)
  — lets you type messages, stream replies live, toggle subject packs on/off,
  start a new chat, and save/load conversations directly on the calculator.
- **Open, data-only packs:** Packs are unsigned and never contain executable
  code. Every pack and part is verified (CRC-32, bounds, back-reference, and
  `AILANG` compatibility) before use. See [PACKFORMAT.md](PACKFORMAT.md).

## Current status

| Feature | Status |
| --- | --- |
| 4-AppVar whole-word engine (`ARCH_WORD2 = 6`, `AI_REASONING_NORMAL`) | Working, bit-exact in CEmu |
| Base pack (`AILANG` + `AILANG1..3`) + 5 subject packs (`AIMATH`, `AISCI`, `AIEZ80`, `AIBLUE`, `AIRED`) | Working, bit-exact in CEmu |
| Streaming callbacks, cancellation, 1,024-byte replies, and standing directions | Working, verified in CEmu |
| Saved conversations (`ai_SaveContext` / `ai_LoadContext`) | Working, verified in CEmu |
| Example chat program (`bin/AICHAT.8xp`) with subject pack switcher | Working, verified in CEmu |
| Lightweight built-in mode (`AI_REASONING_MINIMAL`) | Working, verified in CEmu |
| Legacy 1-AppVar packs (`arch 1, 2, 5`) | Backward compatible, verified in CEmu |
| `AI_MODE_JSON`, `AI_MODE_FILE`, `AI_REASONING_HIGH` | Planned (returns `AI_ERR_MODE`) |
| Physical TI-84 Plus CE hardware testing | Pending |

## Files to transfer to your calculator

All release files are placed in `bin/` (built with `make all chat`). Keep
model packs **archived** on your TI-84 Plus CE so they read directly from
Flash without consuming RAM:

1. **LibLoad** and **FILEIOC** from the CE C Libraries bundle, if not already
   installed (`AICHAT.8xp` needs no additional libraries)
2. `bin/libaice.8xv` (~41 KB) — the runtime library (archived)
3. Required base language pack (4 archived AppVars, ~228 KB total):
   - `bin/AILANG.8xv` (~54 KB)
   - `bin/AILANG1.8xv` (~59 KB)
   - `bin/AILANG2.8xv` (~52 KB)
   - `bin/AILANG3.8xv` (~63 KB)
4. Any optional subject packs you want (~25–29 KB each, archived):
   - `bin/AIMATH.8xv` — Math
   - `bin/AISCI.8xv` — Science
   - `bin/AIEZ80.8xv` — eZ80 / TI-84+ CE
   - `bin/AIBLUE.8xv` — Calculator defensive security
   - `bin/AIRED.8xv` — Calculator security research
5. Optional interactive chat client: `bin/AICHAT.8xp` (~10 KB)

*(Note: `bin/libaice.lib` is the CEdev developer import descriptor installed
on your computer via `make install` — do not send it to the calculator.)*

Subject packs and `AILANG1..3` are bound by CRC-32 to the `AILANG.8xv` build
they were exported with; update them together. Total Flash for base + all 5
subject packs is **~363 KB** (~12% of a TI-84 Plus CE's 3 MB Archive).

## Using libaice in a C program

Install the header and LibLoad import descriptor into your CEdev toolchain
with `make install` (copies `src/libaice.h` to `$(CEDEV_TOOLCHAIN)/include/`
and `bin/libaice.lib` to `$(CEDEV_TOOLCHAIN)/lib/libload/`). Then simply
`#include <libaice.h>` in any CEdev C program — CEdev automatically links
against `libaice` via LibLoad with no extra makefile flags required.

```c
#include <tice.h>
#include <libaice.h>

static uint8_t ram[AI_GEN_CONTEXT];
static char reply[AI_OUTPUT_CAPACITY];

int main(void) {
    ai_options_t opt = {
        sizeof opt,
        AI_MODE_CHAT,
        ram, sizeof ram,
        "AIMATH",            /* optional subject pack, or NULL for AILANG only */
        AI_REASONING_NORMAL,
        0                    /* RNG seed; 0 picks a default */
    };

    if (ai_Init(&opt) == AI_OK) {
        if (ai_Request("what is an eigenvalue?", reply, sizeof reply, NULL, NULL) == AI_OK) {
            os_PutStrFull(reply);
        }
        ai_Close();
    }
    return 0;
}
```

- Pass `ai_Init(NULL)` to use `AI_REASONING_MINIMAL` with no packs and no
  caller RAM buffer.
- Input is printable ASCII, up to 160 characters (`AI_INPUT_MAX`). Output must
  be a separate buffer (`AI_OUTPUT_CAPACITY` is **1,024 bytes**, including the
  NUL; `ai_Request` accepts any `output_size` from `1` to `65,535`).
- Only read `output` when `ai_Request` returns `AI_OK` (or `AI_ERR_CANCELLED`
  for a partial streamed reply).
- Use `ai_Forget()` to clear the current conversation while keeping the open
  packs and directions, or `ai_SaveContext("CHAT1")` / `ai_LoadContext("CHAT1")`
  to save and resume a session.

See [docs/index.md](docs/index.md) for the complete API reference, streaming
callback details, error codes, and memory notes.

## Building & Testing

- `make` — builds `bin/libaice.8xv`, `bin/libaice.lib`, and stages the release
  v5 packs into `bin/` (internal build/test files go into `obj/`)
- `make chat` — installs `libaice` into CEdev and builds `bin/AICHAT.8xp`
- `make test` — runs the 23 host Python unit tests
- `make emulate kernel-test damage-test proof-emulate` — runs CEmu regression suites
- `make gen-profile GEN_CKPT=host/lm/word_v5/word-v5-lang-full.pt` — verifies
  bit-exact parity and profiles cycles/word in CEmu

## Limitations

- **Emulator-verified only so far:** Everything has been verified bit-exact in
  CEmu at 48 MHz; physical calculator hardware testing is recommended before
  final distribution.
- **Small-model accuracy:** Verified subject fact cards answer core concepts
  accurately, while open-ended neural replies come from a ~164 KiB ternary
  model and can still make mistakes or drift in long conversations. Treat
  open-ended replies as a study aid rather than an authoritative reference.
- **Tutoring behavior:** Hint-first tutoring is learned rather than locked; a
  subject pack may still give a direct answer depending on how you phrase a
  question.
- **Planned features:** `AI_MODE_JSON`, `AI_MODE_FILE`, and `AI_REASONING_HIGH`
  are not yet implemented.

## Credits

- Subject and language training conversations distilled with **Qwen3-32B-AWQ**
  (Apache-2.0), **Qwen2.5** open-weight models (Apache-2.0), and
  **smol-smoltalk** (Apache-2.0).
- Built-in `MINIMAL` mode vocabulary derived from
  [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) by The
  Minish Lab (MIT), distilled from BAAI/bge-base-en-v1.5 (MIT).
