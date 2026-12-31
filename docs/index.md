---
title: libaice
---

# libaice

`libaice` is an offline conversational AI engine (`LIBAICE.8xv`), interactive
chat client (`AICHAT.8xp`), and multi-format dataset pack converter for the
TI-84 Plus CE. No Flash App installer, network connection, or host computer is
required once the files are on the calculator.

Instead of hardcoding a single monolithic model in Flash, `libaice` separates
a **`27 KiB` LibLoad runtime engine** (`bin/LIBAICE.8xv`, built from C with
`ce-libify` and depending only on `FILEIOC`) from **installable, chained
`LAIP` v4 AppVar packs (`.8xg` / `.8xv`)**. Install `SNARK.8xg` for the
sarcastic 11th-Doctor calculator persona, any combination of the **11 individual
subject packs** (`ALGEBRA`, `GEOM`, `TRIG`, `CALC`, `STATS`, `PHYSICS`, `CHEM`,
`BIOLOGY`, `CLANG`, `EZ80`, `CYBER`), or convert your own JSONL/JSON/CSV/TSV/
Markdown/Parquet flashcards into calculator packs with
[`training/converter.py`](../training/converter.py).

**On this page:** [Overview](#overview) · [Inference pipeline](#inference-pipeline) ·
[Installation](#installation) · [Memory and speed](#memory-and-speed) ·
[Chat app (`AICHAT.8xp`)](#chat-app-aichat8xp) · [API reference](#api-reference) ·
[Saved conversations](#saved-conversations) · [Custom packs & Colab](#custom-packs--colab)

---

## Overview

| Component | File | Size | Role |
| --- | --- | ---: | --- |
| Runtime Engine (`LIBAICE`) | `bin/LIBAICE.8xv` (archived) | `30,464 B` (`29.8 KiB`) | LibLoad HyperNet + symbolic math engine reading `LAIP` v4 chains directly from Flash via `FILEIOC` (`ti_Open` + `ti_GetDataPtr`). |
| Chat Client (`AICHAT`) | `bin/AICHAT.8xp` (`zx0`, archived) | `9,560 B` (`9.3 KiB`) | 8bpp interactive chat UI with `ai_ScanPacks()` training-source picker, chat reload, prefix-free colored output, and `LibAISav` save/load. |
| Knowledge & Persona Packs | `training/out/*.8xg` (archived) | `9.8–35 KiB` local (up to `~1 MiB` chained) | Chained `LAIP` v4 AppVars (`SNARK` + 11 individual subfields, or custom user-converted datasets). |

*(Do not copy `bin/LIBAICE.lib` to the calculator — `make install` installs it
into your host CEdev toolchain alongside `src/libaice.h`.)*

---

## Inference pipeline

When `ai_Request()` runs on a prompt:

1. **Deterministic Symbolic Math Solver (`<5 ms`, `LAIP_FLAG_MATH`):**
   If the active pack sets `LAIP_FLAG_MATH` (`bit 0` of `laip_link_hdr_t.flags`),
   [`lib/snark_math.c`](../lib/snark_math.c) runs first for exact integer/rational
   arithmetic, variable/degree checks, linear/quadratic equations, factoring,
   and simple polynomial calculus.
2. **128-Dim Prompt-to-Bias Featurizer (`matrix_featurize`):**
   Tokenizes up to 24 lowercase alphanumeric words and builds a signed `int8`
   feature vector `x[128]`:
   - `112` DJB2-hashed buckets summing unigrams (`+/-4`), 3-char subword
     trigrams (`+/-1` for words `>= 4` chars), and adjacent word bigrams
     (`+/-6`), clamped to `[-16, 16]` and scaled to `int8` (`[-120, 120]`).
   - `16` structural, intent, and attitude cues (`+/-8` before scaling):
     question/wh-word, exclamation, digits, short (`<= 2` words) vs long
     (`>= 6` words) prompt, compliment, insult, trivia, Doctor/calculator lore,
     second-person, first-person, math keywords, AI comparison keywords,
     time/weather, and mixed compliment/insult + question polarity.
3. **Word-Modulated Residual HyperNet (`matrix_compose`):**
   Streams weight rows directly from Flash pointers (`chain_ptr`) without
   loading the pack into RAM:
   - Hidden projection: `h = clamp(relu((W1 * x + B1) * k1_mul >> 9), 0, 127)`
   - Multiplicative modulation bias: `mw = clamp((WM * x + BM) * km_mul >> 9, -48, 48)`,
     producing `h_mod = clamp((h * (64 + mw)) >> 6, 0, 191)`
   - Residual mix + feedback bias: `u0 = clamp(((W2 * h + B2) * k2_mul >> 9) + h_mod + g_pref_bias, 0, 127)`
   - Honest-unknown trivia head: `unk_s = (WU * u0 + bu) * m_u >> 10`, boosting
     honest `"not in my pack"` / fallback cores when `unk_s > 0` (`unk_boost <= 640`).
4. **Autoregressive Probabilistic Slot Assembly:**
   Uses a 24-entry streaming top-K heap (`g_topk[24]`) and the pack's 256-entry
   `EXP_LUT` with hardware-RTC + turn-mixed LCG PRNG sampling (no argmax collapse):
   - **Opener (`O`):** Scores `EO * u0 + BO`, samples `oid` (`min_p_gap = 72`).
   - **Modulate `u0 -> u1`:** `u1 = clamp((u0 * (64 + T01[oid])) >> 6, 0, 127)`.
   - **Core (`C`):** Scores `EC * u1 + BC`, filtering disallowed `M01[oid][c] == -128`,
     missing `{TOPIC}` when required, applying `-80` anti-repeat penalty over the
     last 6 cores plus `unk_boost`, then samples `cid` (`min_p_gap = 68`).
   - **Modulate `u1 -> u2`:** `u2 = clamp((u1 * (64 + T12[cid])) >> 6, 0, 127)`.
   - **Closer (`Z`):** Scores `EZ * u2 + BZ` (`M12[cid][z] != -128`), samples
     `zid` (`min_p_gap = 64`).
   - **Assembly:** Joins Opener + Core (substituting up to 3 extracted topic
     words into `{TOPIC}` if present) + Closer into `output`.

---

## Installation

1. Transfer **`LibLoad` + `FILEIOC`** (`clibs.8xg`) to your calculator.
2. Transfer **`bin/LIBAICE.8xv`** (`27.6 KB`, keep archived) and
   **`bin/AICHAT.8xp`** (`9.6 KB`, `zx0`).
3. Transfer one or more **`training/out/*.8xg`** packs (keep all pack AppVars
   archived in Flash):
   - **Persona:** `SNARK.8xg`
   - **Math:** `ALGEBRA.8xg`, `GEOM.8xg`, `TRIG.8xg`, `CALC.8xg`, `STATS.8xg`
   - **Science:** `PHYSICS.8xg`, `CHEM.8xg`, `BIOLOGY.8xg`
   - **Programming & Security:** `CLANG.8xg`, `EZ80.8xg`, `CYBER.8xg`

---

## Memory and speed

| Resource | Requirement |
| --- | --- |
| `LIBAICE.8xv` (archived in Flash) | `30,464 B` |
| `AI_GEN_CONTEXT` | `0 bytes` (`ai_Init` accepts `context = NULL`) |
| Pack storage in Flash (`LAIP` v4) | `~10–35 KiB` per local pack; chains up to 16 parts (`~1 MiB`) |
| Save AppVar (`LibAISav.8xv` / `AISV` v5) | `104 bytes` (RAM) |
| Symbolic math latency | `< 5 ms` at 48 MHz |
| HyperNet composition latency | Interactive sub-second reply on 48 MHz eZ80 |

---

## Chat app (`AICHAT.8xp`)

Built from [`chat/src/main.c`](../chat/src/main.c) via `make chat`:

- Runs in 8bpp palettized LCD mode (`0xD40000..0xD52BFF`) with a built-in 5×7
  bitmap font and color-differentiated prefix-free AI replies.
- Discovers all installed `LAIP` v4 packs via `ai_ScanPacks()`.
- **Controls:**
  - `Y=` / `MODE` — Open **Select Training Source** menu; `ENTER` closes the
    current session, clears history, and reloads chat on the selected pack
  - `ALPHA` / `TRACE` — Cycle `abc` / `ABC` / `123`
  - `2ND` — One-shot digits & punctuation
  - `ZOOM` — Save chat state & feedback memory (`LibAISav`)
  - `WINDOW` — Load saved chat (`LibAISav`), switching back to the saved pack
    automatically if it is installed
  - `GRAPH` — Start a new chat (`ai_Forget`)
  - `UP` / `DOWN` — Scroll history
  - `CLEAR` — Clear input or exit cleanly to 16bpp TI-OS Homescreen (`Done`)

---

## API reference

Include `<libaice.h>` after `make install`:

```c
uint8_t ai_ScanPacks(ai_pack_info_t *out, uint8_t max_packs);
uint8_t ai_Init(const ai_options_t *options);
uint8_t ai_SetDirections(const char *directions);
uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user);
uint8_t ai_Forget(void);
uint8_t ai_Close(void);
uint8_t ai_SaveContext(const char *name);
uint8_t ai_LoadContext(const char *name);
```

See [`API.md`](../API.md) and [`src/libaice.h`](../src/libaice.h) for full
struct fields and error codes.

---

## Saved conversations

`ai_SaveContext` writes a 104-byte `AISV` v5 AppVar (`LibAISav` by default in
`AICHAT`) storing `pack_name[9]`, `turn_counter`, `recent_n`, `recent_cores[6]`,
and conversation feedback memory (`pref_bias[48]`, `liked_cores[8]`,
`disliked_cores[8]`). `ai_Init` preloads matching-pack preferences from
`LibAISav` automatically, `ai_Close` persists dirty feedback updates to
`LibAISav`, and `ai_LoadContext` automatically switches pack chains if a save
was created under another installed `LAIP` v4 pack. `ai_Forget()` clears
in-session feedback back to baseline pack weights.

---

## Custom packs & Colab

Convert any `.jsonl`/`.ndjson` (prompt/response, question/answer, ShareGPT,
Alpaca, or OpenAI `messages`), `.json`, `.csv`/`.tsv`, `.md`/`.txt` flashcards,
or `.parquet` file with [`training/converter.py`](../training/converter.py):

```sh
python3 training/converter.py \
    --input training/data/sample_flashcards.csv \
    --name PHY101 --title "Physics 101" --desc "Mechanics & waves" \
    --format both --out training/out
```

For larger Qwen3-distilled multi-AppVar subfield packs, open
[`training/colab/subject_packs_colab.ipynb`](../training/colab/subject_packs_colab.ipynb)
on an A100/L4 Colab GPU runtime.
