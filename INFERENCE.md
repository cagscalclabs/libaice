# On-device inference

## What runs

Six small integer networks (Core, AIMATH, AISCI, AIEZ80, AIBLUE, AIRED) share
one eZ80 kernel. Each is an embedding bag with a prior-action input, 24 clipped
ReLU units and a 16-way head. Actions 0-5 and 12-15 are shared conversation
moves, 6-11 are the six topics of the selected subject. The network chooses an
action and the library prints a reviewed question for it, rotating three
wordings. It does not generate text and has no answers to give.

## Where the open weights are used

An on-device LLM is out of reach. A 135M-parameter chat model is about 67 MB at
four bits, against roughly 3 MB of archive. What fits is a trimmed table of open
word embeddings, and an embedding bag already works by summing one row per word.

- Donor: minishlab/potion-base-8M (MIT), 29528 x 256 float32, distilled from
  BAAI/bge-base-en-v1.5 (MIT). `host/donor.sha256` pins the files.
- host/openwords.py keeps about 5800 words per subject: every word used in
  training phrases, then alternating frequent and on-topic words. Names and
  places are filtered out. Jargon missing from the donor uses its word pieces
  or a plain gloss (host/natural.py).
- host/train.py learns one 256 to 24 projection jointly with the network. Each
  word's projected row is rounded to int4, then rows are shared through a
  256-entry codebook. A word costs its letters plus two bytes.
- Words that never appear in training still land near related ones.

Always neutral: unknown words, words in BLOCK (answer, correct, solution, yes
and similar), more than 32 words or 15 informative ones, and unsupported
syntax. Spelled numbers and single letters are ignored, so changing a candidate
value or variable name cannot change the reply.

## Format 2 model AppVar

16-byte header (LAIP, version, domain, width, actions, payload length, VOC3,
two modulo-256 sums), network rows, 256 x 12 byte codebook, 26 bucket offsets,
then entries of length, letters after the first, row index. The library embeds
the exact expected header for each file. It compares the header on every call
and sums the whole payload once per session and data address. This detects
damage. It does not authenticate anything. Files must match the library build.

ai_Prompt uses AIWORDS when it is installed and an embedded copy of the same
network with only built-in words otherwise. If all FILEIOC handles are in use
it also takes the embedded path. A damaged AIWORDS returns AI_ERR_MODEL.

## Results

Held-out phrasing is host/heldout.py, 117 single turns written before the
open-vocabulary training. Exact preferred action, fresh context.

| Subject | Built-in words | With lexicon | Fell back | Turns |
| --- | ---: | ---: | ---: | ---: |
| Core | 1 | 17 | 8 | 27 |
| AIMATH | 0 | 9 | 6 | 18 |
| AISCI | 0 | 13 | 4 | 18 |
| AIEZ80 | 0 | 11 | 6 | 18 |
| AIBLUE | 0 | 10 | 2 | 18 |
| AIRED | 1 | 11 | 3 | 18 |
| **Total** | **2** | **71** | **29** | **117** |

So 61% get the preferred question, 25% the neutral fallback and 15% a question
about something else. The same author wrote the training and held-out phrases,
which probably flatters the result. After the first held-out run, single-letter
words were made neutral to fix a policy bug. The total did not change.

Four-fold cross-validation on training phrases: 391/728 with shared rows,
420/728 with a separate row per word, 438/728 for a float ridge classifier on
the raw donor vectors. More labeled phrases should help more than more bits.
Word dropout did not help.

CEmu, OS 5.4.0.0034: 1956 turns match the Python reference byte for byte.
128 private vectors match on every activation, score and action. Damaged,
truncated, swapped and missing files are rejected with output untouched.
1957 timed calls: median 81539 ticks (1.7 ms at 48 MHz), maximum 3289938
(69 ms, first use of a file, which sums its payload), 160-byte miss 125262
(2.6 ms). No physical hardware has been tested.

Transfer sizes: library 18923 bytes, each model file about 52 KB, all six about
314 KB. The library loads into RAM and exceeds the original 16 KiB target.

## Reproduce

`make train` fetches the donor and rebuilds src/network.json and
src/lexicon.json (seed 84, NumPy 2.4.6, byte-identical across runs here).
`python3 host/train.py --cv` cross-validates. `make evaluate` prints the tables,
`python3 host/evaluate.py -v` lists every miss.
