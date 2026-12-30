# libaice API (draft)

Status: design agreed with the author on 2026-12-29, not implemented.
Replaces the provisional `ai_Init`, `ai_InitEx`, `ai_Prompt` and
`ai_PromptEx` when the generative engine lands. Nothing has been released, so
there is no version number to bump.

## Layers

| Layer | Where | Role |
| --- | --- | --- |
| Core heuristics | Built into the library | Input normalization, number masking, answer-request detection, the fixed neutral replies, output validation. Run in every mode and cannot be turned off by a pack, by directions, or by the model. |
| Language pack `AILANG` | One AppVar, required for generation | General English and conversation: tokenizer, embeddings, base recurrent model, output head, default directions. Every generative request uses it. |
| Subject pack | One AppVar, optional | A smaller expert that reads the language model's hidden state and adjusts its predictions, plus the pack's own directions. Built for one language pack version and rejected with any other. |

Without `AILANG`, generative modes fail at `ai_Init` with
`AI_ERR_NO_LANGUAGE` rather than quietly degrading. A subject pack never
works alone.

## Calls

```c
#define AI_MODE_CHAT 0   /* multi-turn; replies build on earlier turns */
#define AI_MODE_JSON 1   /* single request; output constrained to valid JSON */
#define AI_MODE_FILE 2   /* input names a variable whose text is processed per the directions */

#define AI_REASONING_MINIMAL 0   /* built-in engine only; no packs, no AILANG needed */
#define AI_REASONING_NORMAL  1   /* language pack, one recurrent layer */
#define AI_REASONING_HIGH    2   /* language pack, two layers; about twice the time per token */

typedef struct {
    uint8_t size;          /* sizeof(ai_options_t), for forward compatibility */
    uint8_t mode;          /* AI_MODE_* */
    void *context;         /* NULL: built-in session buffer */
    size_t context_size;   /* even, 2..32768; ignored when context is NULL */
    const char *pack;      /* subject pack AppVar name, or NULL for language only */
    uint8_t reasoning;     /* AI_REASONING_*; NORMAL when options is NULL */
} ai_options_t;

#define AI_STATUS_DIRECTIONS 0   /* processing custom directions not yet cached */
#define AI_STATUS_INPUT      1   /* reading the input or FILE text */
#define AI_STATUS_REPLY      2   /* generating; text holds new characters */
#define AI_STATUS_DONE       3   /* last call of a successful request */

typedef struct {
    uint8_t size;             /* sizeof(ai_progress_t), for forward compatibility */
    uint8_t status;           /* AI_STATUS_* */
    size_t tokens_in;         /* input tokens processed so far */
    size_t tokens_in_total;   /* known up front for input and FILE text */
    size_t tokens_out;        /* reply tokens generated so far */
    size_t bytes_out;         /* reply bytes written to output so far, excluding the NUL */
    const char *text;         /* the new characters from this step, inside output */
    uint8_t text_len;         /* their length; 0 outside AI_STATUS_REPLY */
} ai_progress_t;

/* Return 0 to continue, anything else to cancel the request. */
typedef uint8_t (*ai_callback_t)(const ai_progress_t *progress, void *user);

/* Starts a new session, like opening a new chat. Called again, it discards
 * the current conversation and starts fresh from the packs in options. Applies
 * the subject pack's directions, or the language pack's default. */
uint8_t ai_Init(const ai_options_t *options);   /* NULL: chat, built-in buffer, no subject pack */
/* Replace the standing directions. NULL restores the pack's (or default's). */
uint8_t ai_SetDirections(const char *directions);
uint8_t ai_Request(const char *input, char *output, size_t output_size,
                   ai_callback_t callback, void *user);   /* callback may be NULL */
uint8_t ai_Forget(void);   /* clear conversation, keep options and directions */
uint8_t ai_Close(void);
/* Save the conversation to an AppVar (1..8 letters/digits, left in RAM), or
 * resume one into the open session with the same level and packs. */
uint8_t ai_SaveContext(const char *name);
uint8_t ai_LoadContext(const char *name);
```

Error codes keep their current values. New: `AI_ERR_NO_LANGUAGE` (8),
`AI_ERR_MODE` (9) for a mode the library or the selected packs do not
support, `AI_ERR_FILE` (10) for a missing or unreadable FILE input,
`AI_ERR_CANCELLED` (11) when the callback stopped the request, and
`AI_ERR_BUSY` (12) for any `ai_*` call made from inside a callback.

## Reasoning levels

| Level | Uses | Speed | Notes |
| --- | --- | --- | --- |
| MINIMAL | The library's built-in engine | Fastest | Works without `AILANG`. Short replies from the built-in vocabulary, more or less fixed. CHAT only, and `pack` must be NULL: other modes or a subject pack return `AI_ERR_MODE`. |
| NORMAL | `AILANG` layer 1, plus the subject expert if a pack is open | ~65 to 75 ms per token, measured in CEmu | The default. |
| HIGH | `AILANG` layers 1 and 2, plus the subject expert | About twice NORMAL | Needs a language pack that ships layer 2, normally in a part AppVar. Without it, `AI_ERR_MODE`. |

Layer 2 is trained as a correction on top of the frozen layer 1: the output
reads layer 1's state plus a learned share of layer 2's. NORMAL therefore
gives exactly the same replies whether or not layer 2 is installed, and
HIGH starts from NORMAL and can only learn to improve on it. Subject
experts are trained with layer 2 randomly present or absent, so one
expert works at both levels. Hidden width stays capped at 192. The second
layer adds depth, not width.

A saved conversation records its level, and `ai_LoadContext` rejects a
save made at a different level, since the state includes layer 2's part.

## Progress callback

When `callback` is not NULL, the library calls it once per token: while
processing directions and input, so FILE jobs can show a progress bar, and
while generating, so a client can print the reply as it appears. `user` is
passed through untouched.

- **Text never changes once shown.** Each token is masked and validated
  before it reaches `output`, and capitalization and spacing are decided as
  it is written. Bytes reported in one callback are final. A client can print
  `text` and never redraw. JSON mode's closing brackets arrive as ordinary
  final text.
- **`output` is NUL-terminated at every callback**, so `output` itself is
  always the reply so far.
- **Cancelling.** A non-zero return stops the request with
  `AI_ERR_CANCELLED`. `output` keeps the partial reply for display, but the
  session is restored to its state before the request, as if it never
  happened. Every other error also restores the session. Without a callback,
  a failed call still leaves `output` unchanged.
- **Rules for the callback.** It runs on the caller's stack, between tokens,
  roughly every 0.1 to 0.2 s. It may draw, read keys and return, but it must
  not call any `ai_*` function (those return `AI_ERR_BUSY`), must not modify
  `output` or the context buffer, and should stay short, since its time adds
  to every token. The pointer and fields are valid only during the call.

## Directions

Directions are a standing pre-prompt, at most 160 characters, that tells the
model what is expected, for example a security pack's "You are a security
researcher for the TI-84 Plus CE. Your job is to ...". The language pack
holds a default. Each subject pack holds its own in its header, and
`ai_Init` applies it as if it called `ai_SetDirections` with that text.
`ai_SetDirections` replaces them for the rest of the session.

- **Directions never change capabilities.** They are model input only.
  Restrictions are lifted only by the capability flags in a signed pack's
  header. "Give the full answer" in directions changes nothing the flags
  forbid.
- **Cost.** Each token takes a model step, 80 to 200 ms, so a full
  160-character string costs several seconds. Packs store the model state
  after their own directions, so `ai_Init` pays nothing. A custom string is
  paid once per `ai_SetDirections`, and its resulting state is kept so that
  `ai_Forget` can restart from it for free.
- **Training.** Every training conversation starts with a directions turn.
  The model follows the kinds of directions it was trained on (explain,
  define, summarize, quiz me, check my reasoning, review this file, rewrite
  more simply). Unfamiliar directions are ignored: the model carries on under
  its context and the open packs.

## Modes

- **CHAT.** Multi-turn. Each reply builds on the conversation so far.
- **JSON.** At every token, the decoder masks everything that would make the
  output invalid JSON, and closes open strings and brackets before
  `output_size` runs out. The structure is guaranteed. The content is only as
  good as the model.
- **FILE.** `input` names an AppVar or program. The library reads its text,
  read-only and in pieces, and processes it according to the current
  directions, for example "summarize this" or "find bugs in this routine".
  TI-BASIC programs are detokenized to text first. Binary variables
  (assembly programs, compressed data) are rejected unless the open pack is
  signed with capability bit 4 (read-only program inspection). Reading is
  slow: about 0.1 to 0.2 s per token, so a 1 KB text file takes roughly a
  minute.

## Numbers

The digit mask depends on what is open and what was asked:

| Situation | Digits in output |
| --- | --- |
| Language pack only, input not flagged as a problem | Allowed ("WWII ended in 1945") |
| Input flagged by the core heuristics as a math or science problem | Masked, neutral reply |
| Educational subject pack open | Masked |
| Signed pack with capability bit 1 | Allowed |

## Long conversations

There is no context window to overflow. The model is recurrent: everything
said so far lives in a fixed-size hidden state of about 200 bytes per model,
updated once per token. A long chat never runs out of room, and no
summarize-and-reinject step is needed.

The real limit is that a small recurrent model gradually forgets early
turns. Directions are protected from that: the library keeps the state right
after the directions, and training includes long conversations where the
directions must still hold at the end. If that proves too weak in testing,
the fallback is to re-run the directions on top of the current state every
few turns. That is cheap, since packs store directions already processed.

## Saved conversations

The hidden state already is a compressed summary of the conversation, so a
save holds that instead of a transcript. Format `LAIC` version 1, as
implemented:

| Size | Field |
| ---: | --- |
| 4 + 1 | Magic `LAIC`, version 1 |
| 1 + 1 | Reasoning level, mode |
| 1 + d | Directions set with `ai_SetDirections` (length 0 for none) |
| MINIMAL: 9 + 2 + 9 + r | Old-engine pack name, session and hint counters, ring size, used bytes, cursor offset, then the ring buffer |
| NORMAL: 4 + 192 + 3 + 1 + 34 n | CRC-32 of the `AILANG` body, int8 hidden state, RNG, attention memory count and entries (key + token) |
| 4 | CRC-32 of the above |

A NORMAL save without attention is about 210 bytes; one with a full memory
(128 tokens) about 4.6 KB. `ai_LoadContext` restores into the session that is
open, which must have the same level, packs and buffer size: the pack CRC (or
old-engine pack name and ring size) must match, because a state only means
something to the weights that produced it. Everything is checked before
anything changes (CRC, lengths, printable directions, counters, memory size,
every remembered token inside the vocabulary), so a damaged or foreign file
returns `AI_ERR_STORAGE` and leaves the session as it was. A save holds no
permissions: capability flags always come from the signed pack that is open.

`ai_SaveContext` takes 1 to 8 letters and digits, letter first
(`AI_ERR_ARGUMENT` otherwise). It overwrites only an AppVar that already
carries the `LAIC` magic and refuses any other existing variable
(`AI_ERR_STORAGE`). It writes a temporary `LAICTMP` first and replaces the
old save only once that is complete, so a failed save leaves the old file
intact. The save is left in RAM: archiving can bring up the OS
garbage-collect prompt, so that is the caller's choice
(`ti_SetArchiveStatus`). Loading works from RAM or archive.

## Implementation status

What the library does today, where it differs from the design above:

- CHAT mode only, at MINIMAL and NORMAL. JSON, FILE and HIGH return
  `AI_ERR_MODE`. NORMAL takes an optional subject pack (`pack`); MINIMAL
  takes the old engine's pack name there instead. `ai_Init(NULL)` is MINIMAL
  with the built-in buffer.
- NORMAL needs `AI_GEN_CONTEXT` (31,743) bytes of context.
- An educational subject pack (unsigned) has no capability flags: input
  numbers become `<num>`, tokens holding a digit or
  one of `+*/=^<>%` are never produced or copied, and an input holding an
  answer request ("just tell me", "the answer", "do it for me", ...) gets the
  fixed reply "What have you tried so far?", fed through the model so the
  conversation stays consistent. A dev pack (ML-DSA-44 signed, PACKFORMAT.md)
  lifts these by its flags: bit 0 raw input, bit 1 numerals, bit 2 answer
  requests. Its signature is verified on the first open of a session (about
  3 s); a bad or unknown-key signature is `AI_ERR_PACK`.
- Directions are fed to the model as a first user turn,
  `<user> directions <bot> <end>`, before the next request after
  `ai_SetDirections` (or `ai_Init`, when the subject pack or `AILANG` has
  directions in its header). The callback sees `AI_STATUS_DIRECTIONS` for
  those tokens. Packs do not store a precomputed state yet, so this costs
  one step per token, and `ai_Forget` feeds them again. A save records
  whether they were still pending. The model follows them only once it is
  trained on directed conversations (host/distill/directed.py).
- A cancelled request keeps the partial reply in the conversation (a stop
  button), rather than rolling the session back.
- The library uses the LCD cursor image RAM ($E30800 to $E30BFF) as fast
  memory. During a NORMAL reply it holds code: a callback may use it, since
  the library copies its code back afterwards. A MINIMAL session started
  without a context buffer keeps its state there, so a program that draws a
  hardware cursor should pass its own buffer.
- The row kernels need their 20 KB of tables inside one 64 KiB bank. The
  library places them at the start or the end of the context buffer to
  achieve that; for buffers where neither works (about 1 in 8 placements) it
  falls back to a slower kernel, about 1.7 times slower overall.

## Open questions

None at the moment.
