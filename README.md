# libaice

A thin, offline conversational inference engine for the TI-84 Plus CE. It
runs small quantized neural networks in eZ80 assembly as a libload library,
so any CE program can send a prompt and get a reply. Subject knowledge comes
from optional model packs stored as archived AppVars.

The project is in transition. A working first-generation engine exists and
is tested in CEmu. The generative engine it is meant to become is still being
built, by training a set of slim weights off Qwen.

## Goals

- A real language model on the calculator: replies decoded token by token,
  not picked from a list. Weights are distilled from an open-weight model and
  quantized to fit one AppVar (about 60 KB) per pack.
- Subject packs: high school math and science, eZ80 assembly, and TI-84 Plus
  CE cybersecurity (blue team and red team).
- Educational packs explain facts but decline to give answers to specific
  problems and ask the student to reason it through. Anyone may make one.
- Dev packs (eZ80, blue team, red team) may answer directly. They must be
  signed with ML-DSA-44, and the signature covers capability flags that relax
  individual constraints. See [PACKFORMAT.md](PACKFORMAT.md). I can release the key to individuals who can be trusted to not abuse it.

## Status

| Part | State |
| --- | --- |
| libload library, ABI 1, six exports | Working, tested in CEmu |
| First-generation engine: a neural network that picks a reviewed reply | Working, tested in CEmu |
| Subject packs for that engine, with an open-vocabulary word table | Working, tested in CEmu |
| Weight format benchmark (ternary vs 4-bit) | Done, ternary chosen |
| Training corpus distilled from Qwen2.5-7B-Instruct | Generating |
| Ternary recurrent language model and trainer | Written, not yet trained on real data |
| Pack format 3 and ML-DSA-44 verification | Designed, not implemented. Public key in `keys/` |
| eZ80 token decoder | Not started |
| Saved conversations (LibAISav), physical hardware testing | Not started |

### The current engine

Six small integer networks choose which of a fixed set of reviewed replies to
send. They don't write their own text. Word knowledge comes from about 5,800
words per subject trimmed from the open
[potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) embeddings.
On 117 held-out test phrases it gives the preferred reply 61% of the time.
A reply takes about 1.7 ms in CEmu. See [INFERENCE.md](INFERENCE.md).

### The generative engine

- **Weights:** ternary (−1, 0, +1, five per byte) with one scale per row, read
  straight from the archived AppVar. Nothing is copied to RAM. In CEmu this
  costs 13.7 cycles per weight, against 80.3 for 4-bit with the hardware
  multiply (`make bench-ce`).
- **Model:** a GRU of about 180K–230K weights with a 1,024-token vocabulary.
  The output layer reuses the embedding table. Estimated 80–100 ms per token
  and about 20 KB of RAM, to be confirmed on the calculator.
- **Training data:** two-turn conversations written by Qwen2.5-7B-Instruct
  (Apache-2.0) on this Mac. Educational prompts have numbers masked so the
  teacher cannot leak values. Dev prompts include reference notes to keep
  answers accurate.

## Try the current engine

With CEdev, fasmg and Python 3.10+ on PATH, run `make proof`. Transfer these
to CEmu or the calculator, then run AIPROOF:

1. LibLoad and FILEIOC from the CE libraries bundle, if absent
2. `bin/libaice.8xv`
3. `bin/AIWORDS.8xv` and any subject packs (AIMATH, AISCI, AIEZ80, AIBLUE,
   AIRED), about 52 KB of archive each
4. `proof/bin/AIPROOF.8xp`

Replace all of them together. Packs only work with the library build they
came from.

**Keys:** 2ND switches subject. ALPHA switches between letters and numbers.
In letter mode, 0 types a space, + an apostrophe and (−) a question mark.
X,T,θ,n types x and Y= an equals sign. ENTER sends, DEL deletes, MODE clears
the conversation and CLEAR exits.

## Use from C

`make` builds the LIBAICE AppVar and its import descriptor. Set
`EXTRA_LIBLOAD_LIBS` to the absolute path of `bin/libaice.lib` before including
the CEdev makefile, and include `src/libaice.h`.

```c
char reply[AI_OUTPUT_CAPACITY];
if (ai_Init() == AI_OK) {
    if (ai_Prompt("help", reply, sizeof reply) == AI_OK)
        os_PutStrFull(reply);
    ai_Close();
}
```

- One synchronous session. Input is printable ASCII, up to 160 bytes plus NUL.
  Output needs a separate buffer.
- A failed call leaves the output buffer and the conversation unchanged. Only
  read the output when the result is `AI_OK`.
- `ai_PromptEx(input, output, capacity, "AIEZ80")` uses one subject pack for
  that prompt. `AI_ERR_PACK` means it is missing or unknown and `AI_ERR_MODEL`
  means it is damaged.
- `ai_InitEx(buffer, bytes)` gives the session up to 32 KiB of your RAM for
  conversation history, in place of the built-in 256 bytes.
- `ai_Forget` clears the conversation. Nothing is saved to storage yet.

This API will change when the generative engine replaces the current one.

## Development

| Command | Does |
| --- | --- |
| `make test` | Host unit tests |
| `make train`, `make evaluate` | Rebuild and score the current engine's networks (downloads 30 MB of donor weights) |
| `make emulate kernel-test proof-time damage-test CLIBS=… AUTOTESTER_ROM=…` | CEmu tests: ABI, kernel vs Python, conversations, typed chat, timing, damaged packs |
| `make bench-ce CLIBS=… AUTOTESTER_ROM=…` | Weight format benchmark in CEmu |
| `.venv/bin/python -I host/distill/run.py host/teacher/<model>` | Generate the training corpus (resumable). `host/distill/supervise.sh` runs it gently in the background |
| `.venv/bin/python -I host/lm/train_lm.py host/distill/out/full` | Train the generative model |

The generative pipeline uses a virtual environment in `.venv`
(`host/requirements-train.txt`). The teacher model, donor weights and corpus
are downloaded or generated locally and are not committed. Screen hashes were
recorded on OS 5.4.0.0034.

**Layout:** `src/` library, `host/` training, export and tests, `host/distill/`
corpus generation, `host/lm/` generative model, `bench/` kernel benchmark,
`proof/` demo and CEmu checks, `smoke/` ABI test, `keys/` dev pack public key.

## Limitations

- Nothing has run on a physical calculator.
- Accuracy figures come from small, author-written test sets.
- The teacher model is weak on eZ80 details. Dev pack content needs expert
  review before signing.
- No guarantee about what a reader may infer from a reply. Educational
  behavior is learned from data, backed only by masking digits and operators.

## Credits

- Word table derived from potion-base-8M by The Minish Lab (MIT), distilled
  from BAAI/bge-base-en-v1.5 (MIT). Include the upstream notices when
  distributing model files.
- Training conversations generated with Qwen2.5-7B-Instruct (Apache-2.0).
- The ML-DSA-44 verifier will be adapted from
  [lwip-ce](https://github.com/cagscalclabs/lwip-ce).

How it works internally, and the API: [docs/index.md](docs/index.md)
(the GitHub Pages site). Training data: [data/](data/README.md).

More detail: [DIRECTIONS.md](DIRECTIONS.md) (design rules and decisions),
[PACKFORMAT.md](PACKFORMAT.md), [INFERENCE.md](INFERENCE.md) and
[PROGRESS.md](PROGRESS.md) (handoff log).
