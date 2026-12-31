# LAIP 6 subject packs

Install LibLoad and FILEIOC, then transfer the updated LIBAICE.8xv, AICHAT.8xp
and selected packs. Replace the old subject AppVars by name. Keep variables
archived. Choose CYBER with MODE. Try these in order.

    What is a firewll?
    How does it work?
    Give me an example
    Summary
    Related

The last request moves to the linked web application firewall entry.
A subsequent example refers to that concept. The context is local to the
current conversation and resets on a new chat or load. Old v4 and v5 packs
continue using their original models. The active pack determines the vocabulary.

## Full training on Google Colab

Open [Colab](https://colab.research.google.com/) and upload
`training/colab/libaice-v6-full-colab.ipynb`. Select an L4 or A100, run all cells
and authorize Drive. The notebook includes all 11 datasets and the
current calculator binaries. The teacher runs once for the whole corpus
on Colab. It keeps 18 reviewed entries and generates annotations for
the other 2,726 unique answers. It also fits the sparse weights in Colab.

Drive stores a versioned folder under `MyDrive/libaice-v6-full` containing
batch checkpoints, draft annotations, missing rows, a test report and
`libaice-v6-full.zip`. Reopen the same notebook to resume. Edit the draft
JSONL files and rerun just the build and download cells to incorporate
corrections. Running distillation again regenerates drafts from checkpoints.
Generated details still need factual review.

To refresh the standalone notebook after changing code, source data or CE
binaries, run `python3 training/colab/package_full.py` from the repository
root with the current library and client built. Packaging uses the Python
standard library and never starts the teacher.

## Local ranking calibration after Colab

Place the full Colab ZIP at `training/out/full/libaice-v6-full.zip`.
From the repository root run `make calibrate`. This uses the CPU, NumPy,
PyTorch (imported by the converter), CEdev and a host C compiler. The
teacher stays offline. The source ZIP and pilot builds are preserved.
The bundled client comes from `chat/bin/AICHAT.8xp`.

The trainer reads the actual compressed text and sparse weights from the
archive. Four deterministic passes compare each target against the highest
scoring alternative and adjust relevant feature weights within bounded
limits. Reviewed questions receive stronger updates than generated fields.
The trainer merges fallback evidence for reviewed equivalent answers,
keeps the per-row limit of 40 features and quantizes the weights to bytes.
The files under `training/data/rank_*.json` provide the reviewed examples,
equivalent answers, short aliases and content corrections. The VRAM
corrections use CEdev's `gfx_vram` and `lcd_Ram` definitions. Superscripts
in source answers are converted to caret notation before ASCII conversion.

The calibrated ZIP at `bin/libaice-v6-calibrated.zip` contains the updated
library, chat client, eleven packs and JSON reports. Install both AppVars in
each of the CYBER and CHEM folders when using those packs. Raw outputs live
in `training/out/calibrated/`. The host replay in `host/qa/calibration.py`
compares both sets of weights with the same runtime. It reports exact
answer matches, different answers and declines. Alternate wording can
count as a mismatch. Development, heldout and transfer cases informed
calibration. The fresh cases were checked after freezing the weights.
None of the replay tests establish factual correctness of every card.

For a calculator smoke test run `make verify-calibrated` after calibration
with `CLIBS` pointing to the CE libraries group and `AUTOTESTER_ROM` to
a local TI-84 Plus CE ROM. The CEmu harness tests both CYBER shards.
The runtime requires a quarter-score lead for two-hit semantic matches
in addition to its ordinary absolute thresholds. It compares entire word
suffixes during single-edit correction and keeps source explanations
for causal questions.

## Local workflow

From the repository root with NumPy, PyTorch, a host C compiler and CEdev
for the calculator library, run the following.

    make lib
    make test-semantic
    make bundle-v6

The bundle target uses the current chat/bin/AICHAT.8xp. Run make chat to
rebuild that client if needed. The new packs live under training/out/v6.
The v5 workflow and its separate output directory remain available.

For a custom JSONL, use the same prompt and response pairs as v5, optionally
with a list of aliases. Use distinct prompts for distinct facts. The earliest
answer wins if the same question occurs multiple times after normalization.
Run this command with the desired source file and AppVar name.

    python3 training/semantic.py --input my.jsonl --name MYDATA --concepts reviewed

The optional reviewed/MYDATA.jsonl file can contain one annotation per
unique answer. Match prompt exactly to the source and use name for a short
alias. Write purpose and mechanism as complete sentences that work together.
Keep each detail under 180 ASCII bytes. The optional related field names
another prompt in the same pack. See training/data/concepts/CYBER.jsonl.

    {"prompt":"What is a firewall?","name":"Firewall","purpose":"A firewall helps limit network access.","mechanism":"It checks connections against rules.","example":"It can block incoming connections.","paraphrases":["What filters network packets?","What controls incoming traffic?"]}

## Expanding with Qwen

The included pilot used a local 4-bit Qwen2.5 7B Instruct model with MLX.
The stored annotations include human-readable revisions to the teacher
drafts. The calculator only receives compressed facts, indexes and weights.

    python3 training/distill_concepts.py training/data/subfields/CYBER.jsonl drafts/CYBER.jsonl --rows 282 240

Omit --rows for a full subject. The extractor appends to the draft file,
skips completed prompts, and reports rejected rows. Use a fresh draft when
the source changes. Check correctness, overly general aliases, ambiguous
queries and examples before adding approved rows to training/data/concepts.
Some source questions are context dependent and make poor standalone cards.

For GPU distillation on Colab, open training/colab/semantic_v6.ipynb and
upload bin/v6-training.zip in its setup cell. The notebook uses vLLM with
Qwen2.5 7B Instruct AWQ, writes drafts to Drive, and compiles selected
subjects from reviewed annotations. The local workflow does not require
Colab. Large packs use the existing 16-part limit. Transfer every shard
in the pack folder if the compiler reports the TI group size limit.

## Model and binary layout

Each pack fits its own sparse classifier. Training treats each question,
answer, alias, reviewed detail and teacher paraphrase as a document for
one answer class. It uses the v5 tokenizer, drops common words, strips
simple plural suffixes, and hashes features with the low 16 bits of DJB2.
A feature's weight is proportional to its log frequency in that class
and inverse frequency across classes. See ConceptModel.fit for the exact
formula. Weights are rounded to unsigned bytes and pruned to 7 features
per ordinary answer or 40 per enriched answer. A fingerprint collision is
possible. No teacher weights or generated question strings are needed on CE.

The version 6 link encloses the v5 stream, with optional detail sentences
in the same byte-pair-compressed text pool. A trailing little-endian u32
points to the start of the appended model in the logical stream.

* A u16 counts enriched records. Each is five little-endian u24 offsets
  into the text pool for the base answer, purpose, mechanism, example
  and related answer. Missing fields use 0xffffff.
* One row per base answer follows. A u24 answer offset and byte count
  precede that many (u16 fingerprint, u8 weight) pairs.
* Decoding a summary concatenates the purpose and mechanism. A related
  request follows a single link. There is no free-form text generation.

The C runtime first checks indexed terms and spellings. On a miss, it
scores the sparse rows with integer additions. A winner needs two distinct
feature hits, coverage of at least a third of the query, score 155 and a
50-point lead. Timing and quantity requests bypass this fallback. The
thresholds are heuristic. Subject coverage and wording affect accuracy.
Requests scan a single pack in Flash with bounded scratch space. Latency
grows with pack size and has not been measured on hardware.

The host check builds the production C reader and math solver against a
FILEIOC shim. It checks indexed recall, deletion errors, CYBER paraphrases,
unrelated questions, graph navigation, and multi-shard reads. Both CYBER
sets have informed tuning and serve as regression fixtures. Use fresh
questions for an independent evaluation.

## LAIP 7 preview

Run `make v7` with the calibrated v6 ZIP in bin. This builds
`training/out/v7/libaice-v7.zip` locally from the existing calibrated facts
and reviewed vocabulary. It runs no teacher. Use `make verify-v7` with the
same ROM and CLIBS settings as above for the CEmu test.

Install the updated library, chat client, **LANG.8xv** and all shards for
each chosen subject. **REASON.8xv** is optional. Keep AppVars archived.
Choose the subject in MODE. LANG and REASON are shared resources and do
not appear as subjects. A missing or incompatible LANG prevents loading
v7 subjects. A missing REASON or a REASON built for another LANG leaves
basic inference available. Older subject formats remain standalone.

Try this conversation in CYBER with just LANG.

    What is a firewll?
    What does it monitor?
    Why do I need it?
    How does it work?

With REASON installed, also try these.

    Explain a firewall with an example
    Why use it and give an example
    How does the concept related to it work?

LANG supplies basic question patterns. A pattern selects a response plan
and leaves a topic for the subject index. Indexed exact matches have priority.
REASON adds more patterns, stricter evidence checks for weak matches,
multi-field replies and a one-link lookup that combines a related concept
with its mechanism. Relations must already exist in the subject graph.
The planner cannot extrapolate new factual claims or verify source accuracy.

The v7 stream inserts a sorted table before the final v6 model pointer.
Each six-byte row holds a 24-bit source offset and three byte positions in
the decoded answer (verb start, object start, clause end). A four-byte
LANG identifier and 16-bit row count follow the table. LANG and REASON
contain a magic tag, the LANG identifier and variable-length records
(plan, left length, right length, left and right ASCII context).

### Colab training

Upload `training/colab/libaice-v7-colab.ipynb` to Colab and run all cells
on an L4 or A100. The embedded archive supplies all eleven subjects.
Qwen proposes extractive triples and generic question patterns.
Only contiguous source spans are eligible. Repeated patterns with at
least three votes and 90% agreement augment REASON. LANG uses fixed
rules. Review the cards in Drive, including rejected outputs, and rerun
the build cell after edits. Delete a rejected card to retry its extraction.
Run `make notebook-v7` to refresh the embedded binaries and inputs.

The ZIP contains report.json and validation.json. The latter compares
v6, LANG alone and LANG with REASON using the same host C runtime.
The question suites are regression fixtures used during development.
Exact answer comparisons can penalize valid alternate explanations.
