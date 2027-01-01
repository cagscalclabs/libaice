---
title: Building and training libaice
---

# Development guide for libaice v1.0

The release uses engine revision v8 and LibLoad ABI 1. The v8 suffix in
training files identifies the engine revision.

[Installation and benchmarks](index.md) · [Reasoning design](reasoning.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/` | Public header, C runtime in lib, chat client, build and release tools |
| `obj/` | Temporary objects, staging files, QA reports and emulator harness |
| `bin/` | Calculator binaries, LibLoad descriptor and validated pack bundle |
| `release/` | Complete user distribution and SDK |
| `tests/host/` | Python unit tests, host C probe and question fixtures |
| `tests/smoke/` | CE verification harness |
| `training/` | Subject data, three-level compiler, archive importer and standalone Colab workflow |
| `docs/` | GitHub Pages source |

## Build from the repository root

Install CEdev, ce-libify, fasmg, Python 3.10 or later, Make and a host C
compiler. CI uses CEdev v16.0 and ce-libify v1.1.3. When installing ce-libify
from its source directory, run `make install CE_TOOLCHAIN_REF=v15.0 PYTHON=python3`.
This selects the last fasmg includes while keeping the v16 compiler.
The local build and tests use the Python standard library.
`src/tools/fasmg_escaped.sh` decodes the strings from ce-libify before assembly,
which saves about 5 KB. LIBAICE must fit in one AppVar
and now uses 65,214 bytes of it, so new features need to save space elsewhere.
Qwen and its GPU dependencies stay in Colab.

```sh
make release
```

| Command | Result |
| --- | --- |
| `make` | Build LIBAICE and AICHAT against the local header and descriptor |
| `make install` | Explicitly install the SDK into CEdev |
| `make test` | Run host unit tests |
| `make packs` | Import the recorded Colab output, rebuild it, replay questions and create `bin/libaice-v1.0.zip` |
| `make test-qa` | Run pack validation, synthetic shard tests and the multi-turn chats in `tests/host/qa/dialogue_*.json` |
| `make smoke` | Run the CYBER smoke test using cemu-autotester |
| `make docs` | Rebuild packs and refresh the marked benchmark sections in the README and Pages |
| `make release` | Run unit and pack tests, then assemble `release/libaice.zip` and its unpacked files |
| `make clean` | Remove obj, bin and release only |

For CEmu, set `CLIBS` to the CE libraries group and `AUTOTESTER_ROM` to a
local calculator ROM. The emulator test is separate from release assembly.
The test covers a short CYBER exchange and all three levels.
Use a ROM that can launch assembly programs. It does not measure
physical calculator speed or validate every subject.

## CI and releases

Pull requests against main, pushes to main, version tags and manual runs
build the distribution in GitHub Actions. The job runs `make release` and
checks that the generated results match the committed pages. Run `make docs`
and commit the updated Markdown when benchmarks change. The tables come
from report.json inside the tested bundle. Edit the
surrounding prose outside the generated sections.

Download the libaice-v1.0 artifact for a CI build. The `v1.0` tag publishes
the tested ZIP as a GitHub Release. CEmu requires a local ROM and runs separately.

The `archive/legacy-engines` branch retains the earlier assembly engine,
Flash App, training experiments and their tests at commit `0d30f02`.

## C API

The SDK includes `sdk/include/libaice.h` and
`sdk/lib/libload/libaice.lib`. Install those into the matching CEdev
directories or use the local paths as the chat build does. A minimal
session can request a specific subject.

```c
#include <libaice.h>

static char answer[AI_OUTPUT_CAPACITY];

uint8_t ask(void) {
    ai_options_t options = {
        .size = sizeof options, .mode = AI_MODE_CHAT,
        .reasoning = AI_REASONING_NORMAL, .pack = "CYBER1"
    };
    uint8_t rc = ai_Init(&options);
    if (rc != AI_OK) return rc;
    rc = ai_Request("What is a firewall?", answer, sizeof answer, NULL, NULL);
    ai_Close();
    return rc;
}
```

Use `ai_ScanPacks` to enumerate subject heads. A missing level 1 pack or
incompatible LANG can prevent initialization. `ai_Forget` resets the session.
`ai_SaveContext` and `ai_LoadContext` persist session state. Engine revision v8
uses the six recent-fact slots for level-qualified IDs and stores the
pack build identifier in the legacy preference field. Loading skips
unavailable levels and clears references from another build. The public header defines status codes,
callbacks and buffer limits. REASON is detected by AppVar name.

## Model architecture

libaice is a retrieval system built from small classifiers. It contains no
generative language model. Each request passes through these stages.

| Stage | Model | Size | Trained by | Read by |
| --- | --- | --- | --- | --- |
| Calculation intent | Feedforward network, 264 inputs, 6 ReLU units, 1 output | 1,600 bytes | `training/intent.py` | `src/lib/intent.h` |
| Request type | Multiclass perceptron, 1,024 hashed trigrams, 13 classes | `ACT2` trailer in REASON | `training/actions.py` | `src/lib/actions.h` |
| Exact question | Compressed index, no learning | Each level | `training/levels.py` | `src/lib/knowledge.h` |
| Fact selection | Sparse linear softmax classifier, one class per fact | About 195,000 unsigned 8-bit weights in all packs | `training/context.py` | `src/lib/rank.h` |
| Word relations | Normalized pointwise mutual information, plus reviewed synonyms | 9,270 records in REASON | `training/context.py` | `src/lib/rank.h` |
| Answer or decline | Logistic regression, 3 integer weights and a limit | In the library | `training/gate.py` | `src/lib/rank.h` |
| Taught facts | Weighted word associations set by rules on the calculator | 40 per fact in the training AppVar | `ai_Train` | `src/lib/train.h` |
| Spelling | Deletion index, no learning | LANG and each level | `training/capacity.py` | `src/lib/rank.h` |
| Topic memory | Written rules over recent topics and facts | RAM | Not trained | `src/lib/rank.h` |

Fact selection starts from BM25 weights. `context.train` then fits them to
the training questions with softmax cross-entropy, leaving out 40% of the
words at random on each step. The calculator only adds the weights and
compares totals, so it never computes the softmax. Learned relations
and topic records add smaller votes.

Qwen2.5 7B Instruct AWQ is the offline teacher. It writes facts and
practice questions in Colab and is not part of the release. The revision 4
text generator is also excluded from the release build by `AICE_INDEXED_ONLY`.

## Teaching facts on the calculator

```c
uint8_t ai_Train(const char *statement, const char *context, const char *pack);
```

`pack` selects the training AppVar: `CYBER1` or `CYBER` gives `CYBERT`, and
`NULL` gives `LibAITrn`. The subject must be installed, because its weights and the
synonyms in REASON decide how much each word matters. An open session is optional.
Pass `AI_GENERAL_TRAINING` as the pack in `ai_Init` for a session with no subject.

`context` is the recent chat as text, or `NULL`. Each prompt starts with `>`
on its own line and its reply follows on the next line.

```c
ai_Train("The router password is under the desk.",
         "> what is the router password\nNo matching entry in this pack.\n", "CYBER1");
```

`src/lib/train.h` builds up to 40 weighted associations for a fact:

1. Each content word of the statement gets weight 255. Reviewed synonyms get
   about half. A pronoun adds the chat's current topic.
2. The last four prompts are compared with the statement, newest first. A
   prompt is related if at least 40% of its weight is covered, or if it is
   the newest and had no answer. Its words are added with a
   weight that starts at 230 and drops by a quarter for each older prompt.
3. A related prompt that was the newest, or had no answer, also stores a hash
   of its content words. The same prompt then returns the fact directly.
4. A prompt such as “what is its password” also brings in the one before it.

This is association by rules, not gradient training, and it never changes the
subject packs. Teaching the same statement again adds associations to the
existing entry. When all 40 are in use the weakest is replaced.

A taught fact that is not linked to the exact prompt answers only if it covers
55% of the question and the pack declines, or 75% if the pack has an unindexed answer. In a
host test that taught 40 facts from another subject to each of the 11 subjects,
404 of 440 came back for the prompt asked before teaching and 224 of 440 for a
wording never seen. One of 1,650 existing pack answers changed.

| Training AppVar field | Size |
| --- | --- |
| `AITR`, format version 1 | 5 bytes |
| Number of facts | 2 bytes |
| Per fact: text length | 1 byte |
| Per fact: 40 associations of a 24-bit key and an 8-bit weight | 160 bytes |
| Per fact: text and NUL | Up to 251 bytes |

The fact count is written last, so an interrupted write cannot damage earlier
facts. `ai_Train` leaves the AppVar in RAM. Archive it from your program when
the OS can show its garbage collection prompt, as `archive_training` does in
AICHAT. Legacy v5 to v7 packs can't use taught facts.

## Shared language and action scoring

The calculator release builds the indexed readers for revisions 5 through 8
with `AICE_INDEXED_ONLY`. The revision 4 generator plus the new interpreter
would exceed the AppVar size limit. Revision 4 source remains in the repo.

LANG holds 24 weighted cues and 157 reviewed action patterns. A pattern can
capture a topic at `@`. Requests can combine greetings, polite introductions,
a pattern and a trailing courtesy. An explicit frame takes priority. For
unmatched wording the optional REASON pack scores hashed letter trigrams
using a signed 8-bit multiclass perceptron. If the top score leads by fewer
than 12 points the classifier abstains. Only reviewed patterns can remove
words or initiate a follow-up.

The `ACT2` trailer stores a 13 by 8 signed matrix and 1,025 little-endian
16-bit offsets into 1,024 sparse feature rows. Each nonzero uses the high
nibble for its action column and the low nibble for a signed weight from
−7 to 7. Code 8 introduces a full signed byte for larger magnitudes.
A 16-bit byte count and the marker end the trailer. This preserves the
trained integer scores. Dense models can still use `ACT1` when smaller. Twelve rows represent actions
and the last is neutral. Edit the matrix and patterns in
`training/data/actions.json`. The first five columns favor or penalize
ordinary, how, why, when and where matches. The final three influence
calculation, worked steps and linked context. Only candidates that meet
the lexical requirements receive these adjustments. Direct indexed matches
take priority over interpretations of a shorter captured topic.

Comparisons display two independent entries. Explanations may follow a
support link. Summary and simplification use existing clause spans where
available. Verification shows matching evidence and example requests need
indexed evidence. A successful equation stays available for a follow-up
in the current session. Saving chat history persists subject IDs only.

## Calculation intent

For prompts containing math symbols, a six-unit neural network chooses
between calculation and subject lookup. Its 264 inputs encode hashed
three-character patterns and eight structural features. The calculator
uses integer arithmetic and 1,600 bytes of parameters, including a
32-bit output bias. The symbolic parser validates and evaluates the
expression. Other questions continue through LANG and the subject index.

### Tuning prompt cues

Edit `training/data/triggers.json` and run `make release notebook`.
This uses the existing facts and neural weights. LANG stores the shared
phrases in a `TRG2` trailer. The trailer begins with a dictionary length,
identifier and 128 shared word offsets followed by length-prefixed words.
The high bit of an action pattern length signals a prefix count copied
from the previous pattern. The reader also accepts `TRG1`. Each level 1 header stores three signed
adjustments in the unused bytes after the empty next-name field.
Older headers use zero adjustments.

Give each phrase a weight from 1 to 31. The slot `<var>` matches a
single letter. Only the strongest match for each action counts, so
`solve for x` does not also score points for `solve`. The active subject
adjusts only actions that matched. Solve points favor calculation and
lookup points favor retrieval. Each net point adds 2,048 to the neural
output score. An explain score of at least 6 requests worked steps
when the solver can isolate the variable. For prompts containing `=`,
that score also adds one calculation point per four explain points.
A frame or classifier requesting steps without a strong trigger adds two
calculation points for an equation.

### Retraining the neural classifier

The weights are checked into `src/lib/intent_weights.h`. To retrain
after changing the labeled templates or features, install NumPy and run
`python3 training/intent.py`, then `make release notebook`. The trainer
uses the C feature extractor and includes subject questions containing
math symbols as negative examples. The training match count measures
fit to those examples. Host tests separately exercise unseen wording.

## Three-level training

Upload [libaice-v8-colab.ipynb](https://github.com/cagscalclabs/libaice/blob/main/training/colab/libaice-v8-colab.ipynb)
to Colab. Select an L4 or A100 and connect Drive. Use `make notebook-v8`
to refresh this standalone notebook after changing the code.
Leave `reuse_bank` checked to reuse existing answers and links. The
compiler also imports standalone supplemental questions, reserving
existing definition aliases first. It estimates levels for these extra
entries from question type and length. The source level and links of
existing entries remain unchanged. Newly added entries may lack links.
Uncheck the box to regenerate the source bank. The plan cell counts
missing jobs before starting the GPU paraphrase pass.

1. Pass 1 asks Qwen for the full scholastic subject, then for each syllabus
   unit and gaps in its coverage. The raw arrays are checkpointed in
   `pages/`. The merged `facts/NAME.json` contains only objects such as
   `{"fact":"A rectangle has four right angles.","level":1}`. A single
   request is bounded to 60 facts. Exhaustive coverage is a goal, and
   omissions or errors are possible. Review the arrays before use.
2. Pass 2 chooses up to twelve candidate neighbors by weighted term
   overlap. Qwen writes a lookup question and selects up to three numbered
   supporting facts. Source IDs are one-based array positions. Changes to
   a subject invalidate its link checkpoints. Rerun pass 2 after editing.
3. Pass 3 shares one Qwen session across 12 intents in four styles and
   batches of up to six answers. It requests five phrasings per answer.
   Drive stores resumable `actions/` and `semantic/` checkpoints. The
   latter are keyed by the exact batch and instructions. The trainer
   discards ambiguous question keys and holds out one unique question per
   eligible answer. Remaining questions train the fact classifier and the
   word associations.
   Review `train.log` for incomplete batches and rerun the training cell
   to retry them. `actions.json` and `report.json` preserve the accepted
   training examples in the ZIP. The local release uses the existing
   examples only. Generated test questions share a teacher with training
   and measure retrieval against the source answer, not its truth.
4. The compiler embeds all three levels separately and replays indexed
   questions with 1, 1+2, 1+3 and 1+2+3. The last profile includes REASON.
   The ZIP contains the complete fact arrays and a report with counts,
   replay results, source-to-pack ID mappings and omitted indices. Check
   `overflow` for duplicate question keys or capacity exclusions. Reorder
   or shorten facts and rerun pass 2 to prioritize different material.

Run `make packs` to rebuild `bin/libaice-v1.0.zip` from
`training/data/inputs/colab-v8.zip` without a GPU. The importer preserves
the numbered facts and links, fills missing core questions from
`training/data/definitions.json` and the curated subfield entries, adds
short lookup questions for definitions
and checks both sets of questions against the host runtime. Install all
levels for a subject from the same build.

To use another complete engine v8 export, run
`make release COLAB_ZIP=/path/to/libaice-v8.zip`. The training export
keeps the engine revision in its filename. The release includes the facts,
replay report, calculator files, SDK and documentation. Review the
[measured results](index.md#measured-results) after rebuilding.

The runtime also reads older LAIP revisions 5–7. An older continuation may
occupy the name reserved for level 1. Remove the older subject chain before
transferring its replacement.

### Level format

Each subject has exactly three AppVars with a shared build identifier.
For example, CYBER1 is the only selectable subject head. CYBER2 and CYBER3
can be installed independently. Use LANG from the bundle and optionally
REASON. Try `more detail` after a successful lookup for a linked fact at a
higher installed level, or `support` for a linked fact at any installed
level. Links represent proposed associations and do not prove a claim.

The suffix needs one of the eight TI name characters. Each level holds
a standalone compressed index and fact bank. The compiler budgets 64,000
AppVar payload bytes including the 24-byte link header. A TI transfer
file adds 76 bytes. The reader scores at most 320 facts per level. The version 8 link header repurposes the next-link checksum as
a common build identifier. Each directory row starts with a 16-bit text
offset. Header flag 2 selects a second 16-bit field giving the cumulative
byte end of this row's links in a pool after the directory. The pool's
16-bit length precedes the final text pool field. Dense levels can use
the original six inline neighbor IDs per fact when that takes less space.
A nonzero ID stores level minus one in the top two bits and a one-based
ordinal in the low 14 bits. A final 16-bit field locates the text pool.
IDs are stable across install combinations within the same build.
Cross-build optional levels are ignored. Use `make verify-v8` with the
CEmu variables above to test the packaged CYBER levels.

The compact subject header contains display metadata, counts and a 256-byte
pair expansion table. A vocabulary and question index point into compressed
answer text. The 16-bit field at byte 68 selects the original format
(0), compact local vocabulary (1) or a matching LANG dictionary ID.
Compact vocabulary records with the length high bit set use the low
seven bits as a dictionary index. Question rows use 16-bit pool offsets
and one-byte word IDs for vocabularies below 256 terms, otherwise two.
The sparse concept table is empty in current packs. Older packs use it to store
16-bit term fingerprints and 8-bit weights for each fact.

Each level includes sorted six-byte clause records before the model pointer. Each
uses a 24-bit fact offset followed by three byte positions for the verb,
object and clause end. A four-byte LANG identifier and 16-bit clause count
precede the final 32-bit model pointer. LANG and REASON hold a magic tag,
compatibility identifier and bounded question patterns. The C reader
retains a separate path for older chained subjects.

## Full-size weight indexes

Each of the 35 data AppVars uses its remaining space for six-byte records.
The last zero to five bytes of capacity stay unused. The `WGT1` trailer
ends with the byte count as a little-endian 16-bit value and the four-byte
marker. Flag 4 marks this extension in subject files. Each record holds a
24-bit feature key, a 16-bit target and an unsigned 8-bit weight. The reader
binary-searches the sorted records in Flash.

`training/context.py` builds the weights and `src/lib/rank.h` reads them.
Words are reduced to stems first. Keep `stem` in the trainer and
`stem_length` in the reader identical.

| Subject key | Target | Weight |
| --- | --- | --- |
| Word hash, or `0x010000` + stem hash | Fact ordinal | Trained classifier weight, starting from BM25 over all three levels |
| `0x400000` + 22-bit spelling hash | Stem hash | 255 for a complete word, 100 with one letter left out |
| `0x800000` + 22-bit stem pair | Fact ordinal | Trained weight for two adjacent words |
| `0xC00000` + fact ordinal | Stem hash | How strongly the fact is about that stem, for up to four stems |

LANG holds the same spelling records for every subject. REASON relates
stems to each other. Keys below `0x010000` are associations learned from
the indexed questions and answers. Keys from `0x010000` are reviewed
synonyms such as stages and phases, plus the words that answer a
question word such as where. Edit both lists in `training/data/aspects.json`.
Synonyms for everyday wording are in `training/data/word_families.json`. The
compiler copies 40% of a word's weight to each of its synonyms.

The exact question index is tried first. Otherwise the reader sums the
weights of each requested word per fact. A logistic gate
then decides whether to answer. Its inputs are the share of the request
that matched, ten times the base-2 logarithm of the score and the
percentage of unknown words. Run `python3 training/gate.py` after changing the weights and copy
the printed values to `src/lib/rank.h`. On questions left out of the fit it kept
1,699 of 1,732 correct replies and answered 107 of 2,367 unrelated questions.

Questions about who did something, or when it happened, need a fact about a
discovery or invention. A tie between facts on different topics asks for clarification. Edit these limits in
`src/lib/rank.h`. Hash collisions and unrelated facts that share a word
can still produce wrong answers.

### Topic memory

After each answer the session keeps up to three words for the current
topic, three for the topic before it and two for the last request.

| Prompt | Use of the topic |
| --- | --- |
| `what are its stages` | The answer must be about the topic and address stages |
| `what about meiosis` | Repeats the last request for the new topic when one fact covers both |
| `how are they different` | Compares the current and earlier topics |
| `tell me more` | Gives another fact about the topic before following links |
| `what are the types` | A property without a topic stays on the current one |

A follow-up that finds nothing replies `Nothing indexed on that for` and
the topic. A complete question about something else replaces the topic.
`ai_Forget` and `ai_Init` clear it. Saved chats store fact IDs only, so loading recovers
the topic from the last fact and loses the earlier topic and request.

Before weighting, `context.clean` drops syllabus headings and merges cut-off
or repeated facts into the complete version. `report.json` lists them under
`pruned`, and the remaining facts are renumbered.

Run `python3 tests/host/qa/dialogue.py -v bin/libaice-v1.0.zip` to print each
chat. Tune against the development suite only. The reserved suite estimates
performance on new chats.

Run `python3 training/levels.py plan --run obj/v8` to see the workload
without loading Qwen. The default embedded bank has 5,170 indexed answers.
The release compiler and Colab both check the 64,000-byte target.
