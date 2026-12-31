# libaice

An offline conversational AI library for the TI-84 Plus CE. It packages a
**1.48M-parameter 5-layer 2-bit Lloyd-Max Transformer (`ARCH_XFORMER = 8`)**,
a **Weighted Flash Knowledge Bank (173 entries across 6 subjects)**, and a
**<10 ms deterministic symbolic math router** inside a single **507 KiB TI-84
Plus CE Flash App (`libAICE`)** called through a tiny **415-byte
[LibLoad](https://github.com/CE-Programming/toolchain) jump-table stub**. No
network connection or host computer is required. Any CE program can call it
from C or assembly.

Full user documentation and API reference: **[docs/index.md](docs/index.md)**.
Engineering history, Colab A100 runs, and ablations: **[ENGINEERING_LOG.md](ENGINEERING_LOG.md)**.

## Architecture Highlights

- **Single `<= 512 KiB` CE Flash App (`libAICE`, `519,044 B` / `506.9 KiB`):**
  Installed directly into Archive Flash via the bundled `app_tools` installer
  (`AICEINST.8xp` + `AICE.0..7.8xv` shards, which can be deleted immediately
  after installation). Uses **0 bytes of `.bss`/`.data`** when invoked as a
  library.
- **Tiny 415-byte LibLoad stub (`libaice.8xv`):** `ai_Init` locates the
  installed `libAICE` Flash App via `ti.FindAppStart`, validates the `"AICETB"`
  export table at fixed offset `+0x40`, patches its 7-slot jump table, and
  forwards every `ai_*` call cleanly with a 24-byte host block (`fileioc`
  hooks + caller state pointer in stub RAM).
- **1.48M-parameter 5-layer RoPE SwiGLU MQA Transformer (`ARCH_XFORMER = 8`):**
  - `D = 160`, `L = 5`, `H_Q = 5` / `H_KV = 1` (Multi-Query Attention, `HD = 32`),
    `FFN = 352`, `V = 2,048` ASCII BPE (`1,948` merges), `MAX_CTX = 128`.
  - Native 2-bit Lloyd-Max `{-3, -1, +1, +3}` QAT weights (`401 KiB`),
    executed in zero-wait-state Cursor RAM (`0xE30800`, `755 / 1,020 B`) with
    telescoping LUT builders and hardware `MLT` eZ80 assembly kernels.
  - Trained on Google Colab A100 (`Cosmopedia-100k` + `TinyStories` +
    refusal-free `SmolTalk` + Qwen3-32B dialogues + grounded `SciQ`/`SQuAD v2`
    RAG) with **zero refusal/withholding templates**.
- **Weighted Flash Knowledge Bank (`28 KiB`, 173 entries):**
  IDF-weighted DJB2-16 retriever + sentence selector + context-trigram/bigram
  copy boost. Supports optional Subject Focus biasing (`AIMATH`, `AISCI`,
  `AIEZ80`, `AIBLUE`, `AIRED`) and honest *"I don't have information on that
  in my knowledge bank."* fallback when ungrounded.
- **Deterministic Symbolic Math Router (`5–7 ms`, exact 24-bit integer/rational):**
  Instantly solves algebra, calculus, and arithmetic prompts on-device with
  100% accuracy — variable counting (`HOW MANY VARIABLES IN THE EQUATION
  9x+7y`), degree & terms, linear and quadratic solving (`solve 3x+4=19`,
  `solve x^2-5x+6=0`), factoring, symbolic polynomial derivatives & integrals,
  and parenthesized rational arithmetic.
- **8bpp VRAM Context (`AI_VRAM_CONTEXT = 0xD52C00`, `AI_GEN_CONTEXT = 76,800 B`):**
  Apps running in 8bpp LCD mode (`0xD40000..0xD52BFF`) hand the spare second
  half of zero-wait-state VRAM (`0xD52C00..0xD657FF`) straight to `libAICE`
  for the 10 KiB 2-bit LUT, 40 KiB 5-layer KV cache, logits, and scratch.
- **Interactive 8bpp Chat App (`bin/AICHAT.8xp`, `10.4 KiB`):**
  Built-in 5×7 font, zero-flicker incremental streaming, `CLEAR` cancellation,
  Subject Focus menu (`Y=` / `MODE`), Save/Load (`ZOOM` / `WINDOW`), New Chat
  (`GRAPH`), APD guard during generation, and clean 16bpp TI-OS restore on exit.

## Verified CEmu Results (48 MHz eZ80, Bit-Exact with Python `IntXFormer8`)

| Prompt | Engine | Latency (CEmu) | Verified Output |
| --- | --- | ---: | --- |
| `HOW MANY VARIABLES IN THE EQUATION 9x+7y` | Symbolic Math | `7 ms` | `2 variables (x, y) in 9x+7y. Note: without '=', it is an expression.` |
| `solve 3x+4=19` | Symbolic Math | `5 ms` | `3x+4=19 -> 3x=15 -> x=5.` |
| `hey there. whats up` | Neural Transformer | `2.24 s/tok` | `Hey! Not much, just running offline on your TI-84 Plus CE. What's up with you?` |
| `what is the sun` | Transformer + KB | `2.25 s/tok` | `The Sun is a G-type main-sequence star at the center of our solar system.` |
| `how hot is the sun?` | Transformer + KB | `2.50 s/tok` | `The Sun makes energy by fusing hydrogen into helium, with a hot 5500 C surface 150 million km from Earth.` |
| `what is a black hole` | Transformer + KB | `2.49 s/tok` | `A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon.` |
| `who won the 1998 world cup?` | Honest Uncovered | `2.03 s/tok` | `I don't have information on that in my knowledge bank.` |

## Files to Transfer to Your Calculator

All release files are placed in `bin/` (built with `make all chat`):

1. **LibLoad** and **FILEIOC** from the CE C Libraries bundle (if not already installed).
2. **One-time Flash App installer:**
   - `bin/AICEINST.8xp` (`2.7 KiB`) — installer program
   - `bin/AICE.0.8xv` through `bin/AICE.7.8xv` (`~507 KiB` total) — temporary installer shards
   - Run `Asm(prgmAICEINST)` on your calculator to install the **`libAICE`** Flash App. When prompted `"Delete installer files?"`, select **Yes** to reclaim all shard space immediately.
3. **Resident runtime stub & chat client:**
   - `bin/libaice.8xv` (**`415 bytes`**) — LibLoad jump-table stub (keep archived)
   - `bin/AICHAT.8xp` (`10.4 KiB`) — interactive 8bpp offline chat client

*(Note: `bin/libaice.lib` is the CEdev developer import descriptor installed on
your computer via `make install` — do not send it to the calculator.)*

## Using `libaice` in a C Program

Install the header and LibLoad import descriptor into your CEdev toolchain with
`make install` (copies `src/libaice.h` to `$(CEDEV_TOOLCHAIN)/include/` and
`bin/libaice.lib` to `$(CEDEV_TOOLCHAIN)/lib/libload/`). Then `#include
<libaice.h>` in any CEdev C program — CEdev links via LibLoad automatically.

```c
#include <libaice.h>
#include <sys/lcd.h>
#include <sys/power.h>
#include <tice.h>

static char reply[AI_OUTPUT_CAPACITY];

int main(void) {
    /* Switch to 8bpp LCD mode so 0xD52C00..0xD657FF (76,800 B) is free for libAICE */
    uint24_t saved_ctrl = lcd_Control;
    lcd_Control = (saved_ctrl & ~(uint24_t)0x0Eu) | 0x06u;

    ai_options_t opt = {
        sizeof opt,
        AI_MODE_CHAT,
        AI_VRAM_CONTEXT,     /* (void *)0xD52C00 */
        AI_GEN_CONTEXT,      /* 76,800 bytes */
        NULL,                /* or "AIMATH", "AISCI", "AIEZ80", "AIBLUE", "AIRED" */
        AI_REASONING_NORMAL,
        0
    };

    if (ai_Init(&opt) == AI_OK) {
        os_DisableAPD();
        if (ai_Request("what is the sun", reply, sizeof reply, NULL, NULL) == AI_OK) {
            /* display reply in 8bpp framebuffer at 0xD40000 */
        }
        os_EnableAPD();
        ai_Close();
    }

    memset(lcd_Ram, 0xFF, LCD_SIZE);
    lcd_Control = saved_ctrl;
    return 0;
}
```

See [docs/index.md](docs/index.md) for the complete API reference, streaming
callback details, error codes, and memory notes.

## Building & Testing

- `make all` — builds `app/bin/libAICE.8ek`, splits `bin/AICE.0..7.8xv`, builds
  `bin/AICEINST.8xp`, and assembles the 415-byte `bin/libaice.8xv` + `bin/libaice.lib`
- `make install` — installs `src/libaice.h` and `bin/libaice.lib` into `$(CEDEV_TOOLCHAIN)`
- `make chat` — installs `libaice` into CEdev and builds `bin/AICHAT.8xp`
- `make clean` — cleans all build outputs (`app/data/model_blob.bin` is preserved)
- `make test` — runs host Python unit tests

## Credits

- Pretraining & RAG data: **Cosmopedia-100k**, **TinyStories**, **SmolTalk**,
  **SciQ**, **SQuAD v2**, and **Qwen3-32B-AWQ** (Apache-2.0) distilled dialogues.
- Flash App installer infrastructure based on **CE-Programming `app_tools`**.
