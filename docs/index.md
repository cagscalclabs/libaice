---
title: libaice
---

# libaice

libaice is a conversational engine that runs entirely on a TI-84 Plus CE. It
doesn't use a network connection or a host computer. A small recurrent language model,
written in eZ80 assembly as a [libload](https://github.com/CE-Programming/toolchain)
library, reads what you type and writes a reply one token at a time, at about
65 to 80 ms per token. Any CE program can call it from C or assembly.

It is not a rule-based chatbot and does not pick replies from a list. Every
reply is decoded by the model. A few fixed rules that the model cannot turn
off sit around it: input normalization, the numeral mask for educational
packs, answer-request detection, and output validation.

**On this page:** [How it fits together](#how-it-fits-together) ·
[The model](#the-model) · [From training to the calculator](#from-training-to-the-calculator) ·
[How the calculator runs it](#how-the-calculator-runs-it) ·
[Packs and trust](#packs-and-trust) · [API reference](#api-reference) ·
[Building and testing](#building-and-testing) · [Limits](#limits)

---

## How it fits together

| Layer | Where it lives | What it does |
| --- | --- | --- |
| Core heuristics | Inside the library | Normalize input, mask numbers, detect "just tell me the answer", the fixed replies, validate output. Always on. |
| Language pack `AILANG` | One AppVar (about 60 KB), required | General English: tokenizer, embeddings, the recurrent model, output head, attention, default directions. |
| Subject pack | One AppVar, optional | A small *expert* that reads the language model's state and nudges its predictions toward a subject, plus that subject's directions. Bound to one `AILANG` build. |

Subjects: high school math and science (educational), eZ80 assembly, and
TI-84 Plus CE security, blue team and red team (dev).

- **Educational packs** are unsigned. Anyone can make one. They explain
  concepts but don't hand out answers: numbers in the input become a
  placeholder, the model can't print digits or operators, and "just tell me
  the answer" gets "What have you tried so far?".
- **Dev packs** are signed with ML-DSA-44 (FIPS 204). The signature covers
  capability flags that lift those limits one by one, for example to show
  code and numbers in an eZ80 pack.

There are three reasoning levels:

| Level | What runs | Speed |
| --- | --- | --- |
| MINIMAL | The first-generation engine built into the library: small networks that choose among reviewed replies. Needs no packs. | About 2 ms per reply |
| NORMAL | `AILANG`'s recurrent layer, plus the subject expert if a pack is open | About 65 to 80 ms per token |
| HIGH | A second recurrent layer on top (planned) | About twice NORMAL |

## The model

### Shape

A gated recurrent unit (GRU) language model:

- **Vocabulary:** 1,024 tokens: 5 special tokens (`<pad>`, `<user>`,
  `<bot>`, `<end>`, `<num>`) and text pieces. Text is lowercased
  printable ASCII, and a leading space is part of a piece (`" the"`).
  Tokenization is greedy longest match, the same on the host and the
  calculator. Capitalization is restored when the reply is written
  (sentence starts and "I").
- **Embedding:** 64 values per token.
- **Hidden state:** 192 values, stored as int8. This is the whole memory of
  the conversation, about 200 bytes.
- **Output:** the output layer reuses the embedding table (tied weights):
  the logit for token *t* is the dot product of its embedding with a
  64-value vector computed from the hidden state, plus a per-token bias.

About 225,000 weights in all, 44 KiB as ternary.

### One step

For each token `x` with embedding `e(x)` and state `h`:

```
gi = IX · e(x)            576 values: input part of the r, z, n gates
gh = HH · h               576 values: recurrent part
r  = sigmoid(gi_r + gh_r)
z  = sigmoid(gi_z + gh_z)
n  = tanh(gi_n + r * gh_n)
h' = n + z * (h - n)
```

To predict the next token:

```
pre    = OUT · h                       64 values
pre   += CTX · attention_context       (attention packs)
pre   += XP · act8(XW · h)             (subject expert, U = 64 or 192)
logits = EMBED · tanh(pre) + bias
```

### Attention over what you said

A recurrent model drifts away from the question as it writes. The
attention variant keeps a 32-value key for each of the last 128 tokens you
typed. At each reply position it computes a query from the state, takes a
softmax over the keys, and mixes the matching embedding rows into the
prediction. A *copy gate* can also pick one of your tokens directly, so
names and terms from the question come back verbatim. On held-out data,
attention made a reply depend on its question about 9 times more than without it.

### Subject experts

An expert is a low-rank correction: `XW` reads the 192-value state into U
values (64 or 192), and `XP` maps those to a 64-value adjustment added to
`pre`. Only the expert is trained for a subject. The language pack stays
frozen, so one `AILANG` serves every subject, and a subject pack is small
(about 4 to 14 KB with a signature). In one experiment a 64-wide expert cut held-out loss on math and science from
3.97 to 3.48.

### Choosing a token

1. Tokens used in the last 24 positions lose 1.5 nats (a repetition
   penalty).
2. Banned tokens are removed: special tokens, and in educational packs every
   token containing a digit or one of `+ * / = ^ < > %`.
3. The 20 most likely tokens remain. They are weighted by
   `exp(-(best - logit) / 0.7)` from a 256-entry table.
4. A 24-bit LFSR draws one of them by weight, redrawing until the value
   falls below the total, so there is no modulo bias.

Given the same pack, seed and input, the calculator produces exactly the
same reply as the Python reference, `host/lm/intref.py`. The test suite
checks this byte for byte, and checks the hidden state after every reply.

## From training to the calculator

### Data

All of it is in the repository or pinned by checksum; see
[`data/`](https://github.com/cagscalclabs/libaice/tree/main/data).

- **Open conversation corpora** for general English: SODA (CC BY 4.0) and
  smol-smoltalk (Apache-2.0), converted into about 52 million tokens of
  short exchanges.
- **Teacher conversations** for the subjects: two-turn conversations written by
  Qwen2.5-7B-Instruct (Apache-2.0), run locally. Each subject has its own
  system prompt. For educational subjects the teacher never sees the
  numbers, and replies containing digits are dropped, so the model never
  learns to give values.
- **Directed conversations:** the same openers with a *directions* turn
  first ("Be brief", "Quiz me"), so the model learns to follow standing
  instructions.

### Training

The model is trained in PyTorch (`host/lm/model.py`, `host/lm/train_lm.py`)
the way the calculator will run it:

- **Ternary weights.** Every matrix weight is −1, 0 or +1, with one scale per
  output row (BitNet-style absmean rounding). Training keeps float weights
  and uses straight-through fake quantization, so the float model learns
  under the same rounding.
- **int8 activations.** Every matrix input is rounded to int8 during
  training.
- **Stages.** First the language pack: open corpora plus teacher data. Then
  an assistant fine-tune. Then each subject expert, with the language pack
  frozen and the expert's output starting at zero, so before training the
  expert changes nothing.
- **Loss** covers reply tokens and `<end>` only. The model learns to answer,
  not to imitate the user.

### Export

`host/lm/intref.py` turns a checkpoint into integers and writes the pack:

- **Trits, five to a byte.** 3⁵ = 243 fits in a byte: code = Σ dⱼ·3ʲ with digit
  0 → 0, 1 → +1, 2 → −1. Rows are padded to a multiple of five.
- **Row scales** become an 8-bit multiplier `M` and a shift `k`:
  `pre = round((Σ trit·x) · M / 2ᵏ) + bias`. The sum fits in 24 bits, so the
  eZ80 needs no wider arithmetic.
- **Fixed-point formats.** Activations are int8 (v/127), pre-activations
  int16 Q8 (saturated), gates uint8 (v/256), logits int24.
- **Lookup tables** for sigmoid, tanh and exp ship in the pack. The library
  accepts only the exact expected bytes (CRC-checked).
- **Token renumbering.** Pieces are sorted by first character, longest first,
  so the calculator's tokenizer scans one contiguous range per character
  through a 96-entry index.

## How the calculator runs it

### The row kernel

Most of the time goes into matrix-vector products with ternary rows. A
weight multiply would be slow on the eZ80, so the library precomputes
instead. For each group of five inputs, it builds a table of all 243 possible
signed sums of those five values. A row's packed byte for that group *is* the
index into the table. A 192-input row becomes 39 table lookups and adds,
with no multiplies.

The 39 tables take 20 KB of the caller's RAM and are rebuilt for each input
vector. Two tricks keep this fast:

- **Bank-local tables.** The fast kernel uses 16-bit addressing inside one
  64 KiB bank. The library places the tables at the start or the end of the
  context buffer, whichever stays inside a bank. When neither does (about 1
  in 8 placements), it falls back to a checked kernel that is about 1.7×
  slower.
- **Hot code in cursor RAM.** The innermost loops (about 1 KB) are copied
  to the LCD cursor image RAM at `$E30800`. On the CE this memory runs code
  about 22% faster than the library's own RAM. The library copies the code
  back whenever something else has used that memory.

### Memory

| What | Size |
| --- | --- |
| Library | about 39 KB |
| `AILANG` | about 60 KB, read in place from the archive |
| Subject pack | about 4 to 14 KB, read in place |
| Caller RAM for NORMAL (`AI_GEN_CONTEXT`) | 31,743 bytes: tables, state, attention memory, scratch |

Weights are never copied to RAM. The kernels read them straight from the
archived AppVar.

### Speed

Measured in CEmu at 48 MHz:

| Configuration | Per token |
| --- | --- |
| Language pack | 64 ms |
| With attention | 71 ms |
| With a 64-wide expert | 67 ms |
| With attention and an expert | 80 ms |
| Tables split across a bank (fallback kernel) | 113 to 131 ms |

## Packs and trust

### Format

A pack (`LAIP`, format 3) has a fixed prefix (magic, version, type), an
optional signature, then a body. The body holds its own length, capability
flags, key ID, pack version, AppVar name, subjects, title, directions, model
dimensions and a table of typed sections (vocabulary, embedding, gate
weights, output, bias, attention, expert, lookup tables). It ends with a
CRC-32. The full layout is in
[PACKFORMAT.md](https://github.com/cagscalclabs/libaice/blob/main/PACKFORMAT.md).

### What the library checks

Before using a pack, the library checks every length, offset, count and
table entry. Pack bytes are data only and are never executed:

- the body CRC-32, once per session;
- every section's type, bounds and exact size for the declared dimensions;
- the vocabulary structure, so every piece is inside the vocabulary area;
- the lookup tables, byte for byte;
- the logit bias range;
- for a subject pack: that it names the open `AILANG`'s CRC and vocabulary
  size, so an expert never runs on weights it wasn't trained for;
- for a dev pack: the ML-DSA-44 signature over the whole body, with the
  context string `libaice-dev-pack-v1`, under the built-in public key the
  body names. This takes about 3 s, once per session.

### Capability flags

Only a validly signed dev pack can set these. Unsigned packs get none, and
changing the type byte alone doesn't help, because it moves where the body
starts and the length check fails.

| Bit | Effect |
| ---: | --- |
| 0 | Raw input: the model sees numbers and code as typed |
| 1 | Numerals: replies may contain digits and operators |
| 2 | Answer requests reach the model instead of the fixed reply |
| 3 | No hint limit |
| 4–15 | Reserved; a pack setting any of them is refused |

Directions, saves and the model can't change flags. No flag disables
bounds checks, the signature check or output validation, and no flag lets a
pack run code.

The verifier is lwip-ce's ML-DSA-44 code (Keccak, NTT and the verify kernels),
converted to fasmg. On the CE it passes the NIST ACVP sigVer vectors for the
pure ML-DSA-44 interface.

## API reference

Include `src/libaice.h` and link `libaice.lib` as an `EXTRA_LIBLOAD_LIBS`
dependency. All calls return `AI_OK` (0) or an error code.

### Quick start

```c
#include "libaice.h"

static uint8_t ram[AI_GEN_CONTEXT];
char reply[AI_OUTPUT_CAPACITY];

ai_options_t o = { sizeof o, AI_MODE_CHAT, ram, sizeof ram,
                   NULL /* or "AIMATH" */, AI_REASONING_NORMAL, 0 /* seed */ };
if (ai_Init(&o) == AI_OK) {
    if (ai_Request("why is the sky blue?", reply, sizeof reply, NULL, NULL) == AI_OK)
        os_PutStrFull(reply);
    ai_Close();
}
```

### Calls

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

| Call | Does |
| --- | --- |
| `ai_Init` | Starts a new session, like a new chat. Opens `AILANG` and the subject pack, verifies them, and applies the pack's directions. Calling it again discards the conversation. `NULL` gives MINIMAL with the built-in buffer. |
| `ai_SetDirections` | Replaces the standing directions (at most 160 characters). `NULL` restores the pack's. They're fed to the model before the next request. |
| `ai_Request` | Sends one message and writes the reply. Input is printable ASCII, at most 160 characters. `output_size` includes the NUL, and the output must not overlap the input. |
| `ai_Forget` | Clears the conversation, keeping the packs and directions. |
| `ai_Close` | Ends the session. |
| `ai_SaveContext` | Saves the conversation to an AppVar, 1 to 8 letters and digits, letter first. |
| `ai_LoadContext` | Restores a save into the open session. |

### Options

```c
typedef struct {
    uint8_t size;           /* sizeof(ai_options_t) */
    uint8_t mode;           /* AI_MODE_CHAT (JSON and FILE: planned) */
    void *context;          /* caller RAM; NORMAL needs AI_GEN_CONTEXT bytes */
    size_t context_size;
    const char *pack;       /* subject pack AppVar name, or NULL */
    uint8_t reasoning;      /* AI_REASONING_MINIMAL / NORMAL (HIGH: planned) */
    uint24_t seed;          /* sampling seed; 0 picks one */
} ai_options_t;
```

### Streaming and cancelling

Pass a callback to `ai_Request` to see each token as it's made:

```c
typedef struct {
    uint8_t size, status;     /* AI_STATUS_DIRECTIONS, _INPUT, _REPLY, _DONE */
    size_t tokens_in, tokens_in_total, tokens_out, bytes_out;
    const char *text;         /* the new characters, inside output */
    uint8_t text_len;         /* 0 outside AI_STATUS_REPLY */
} ai_progress_t;

typedef uint8_t (*ai_callback_t)(const ai_progress_t *progress, void *user);
```

- It's called once per token while reading directions and input, and while
  generating.
- Text never changes once shown. Masking, spacing and capitalization are
  settled before a character reaches `output`, so a client can print `text`
  and never redraw. `output` is NUL-terminated at every call.
- Return non-zero to stop. The request ends with `AI_ERR_CANCELLED`, and the
  partial reply is kept.
- The callback may draw and read keys, but it must not call `ai_*` functions
  (they return `AI_ERR_BUSY`) or touch `output` or the context buffer.

### Directions

Directions are a standing instruction, such as "Explain each step in simple
words." They're model input only, so they change what the model tends to
say, never what it's allowed to say. The model follows the kinds of
directions it was trained on (explain, be brief, quiz me, check my
reasoning, ...) and ignores unfamiliar ones.

### Saved conversations

The hidden state already summarizes the conversation, so a save holds the
state, not a transcript: about 210 bytes, or up to 4.6 KB with a full
attention memory. A save made with other packs or another level is refused,
since a state only means something to the weights that made it. Every field
is checked before anything changes, so a damaged or foreign file returns
`AI_ERR_STORAGE` and leaves the session alone.

`ai_SaveContext` overwrites an existing AppVar only if it's already a
libaice save, so `ai_SaveContext("GRAPHX")` can't destroy a library. It
writes to a temporary file first, so a failed save keeps the old one. Saves
stay in RAM. Archiving is the caller's choice, because it can bring up the
OS garbage-collect prompt.

### Error codes

| Code | Name | Meaning |
| ---: | --- | --- |
| 0 | `AI_OK` | Success |
| 1 | `AI_ERR_UNIMPLEMENTED` | Not available in this build |
| 2 | `AI_ERR_ARGUMENT` | Bad pointer, length or name |
| 3 | `AI_ERR_NOT_INITIALIZED` | No session open |
| 4 | `AI_ERR_CAPACITY` | Buffer too small |
| 5 | `AI_ERR_MODEL` | Built-in model damaged |
| 6 | `AI_ERR_PACK` | Subject pack missing, damaged, foreign or badly signed |
| 7 | `AI_ERR_STORAGE` | Save could not be written or read |
| 8 | `AI_ERR_NO_LANGUAGE` | `AILANG` missing or damaged |
| 9 | `AI_ERR_MODE` | Mode or level not supported |
| 10 | `AI_ERR_FILE` | FILE input missing (planned mode) |
| 11 | `AI_ERR_CANCELLED` | The callback stopped the request |
| 12 | `AI_ERR_BUSY` | Called from inside a callback |

### Notes for programs

- The library uses the LCD cursor image RAM (`$E30800`–`$E30BFF`) during
  NORMAL replies and signature checks. A program that draws a hardware
  cursor should redraw it afterwards, and should pass its own buffer for
  MINIMAL.
- One session at a time. Calls are synchronous.

## Building and testing

You need the CE C toolchain (CEdev), fasmg, Python 3.10+, and CEmu's
autotester for the emulator tests.

| Command | Does |
| --- | --- |
| `make` | Builds `bin/libaice.8xv` and `bin/libaice.lib` |
| `make test` | Host unit tests |
| `make gen-test GEN_CKPT=…` | Runs a checkpoint's pack on the CE (CEmu) and checks every reply and hidden state against the Python reference. `GEN_DEV=FLAGS` tests a signed dev pack. |
| `make crypto-test` | SHA-3 and ML-DSA-44 on the CE against hashlib and the NIST vectors |
| `make emulate kernel-test damage-test proof-emulate` | API, kernels, damaged packs, the demo |
| `make data-check`, `make open-data` | Verify or fetch the training data |
| `python3 host/devpack.py IN OUT --flags N --key KEY.pem` | Sign a dev pack |

The CEmu tests take `CLIBS=` (the CE libraries bundle) and `AUTOTESTER_ROM=`.

## Limits

- Nothing has run on a physical calculator yet. All timings are from CEmu.
- A model this small writes fluent-looking text that is often wrong. Treat
  replies as a study partner's guesses, not facts.
- Educational packs can't print numbers or operators. Wording that gives an
  answer away can only be discouraged by training, not ruled out.
- A recurrent state slowly forgets early turns of a long conversation.
- JSON and FILE modes and the HIGH level are designed but not built.

Source: [github.com/cagscalclabs/libaice](https://github.com/cagscalclabs/libaice).
Credits: training conversations by Qwen2.5-7B-Instruct (Apache-2.0); SODA
(CC BY 4.0) and smol-smoltalk (Apache-2.0); the old engine's word table from
potion-base-8M (MIT); the ML-DSA-44 verifier from
[lwip-ce](https://github.com/cagscalclabs/lwip-ce).
