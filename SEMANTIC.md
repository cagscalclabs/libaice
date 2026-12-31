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
