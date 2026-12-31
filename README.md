# libaice

Offline knowledge packs and a conversational HyperNet for the TI-84 Plus CE.

## LAIP v6 semantic packs

After a full Colab run, use [local calibration](SEMANTIC.md#local-ranking-calibration-after-colab)
to train the on-device ranking weights and produce `bin/libaice-v6-calibrated.zip`.

For the full cloud run, upload `training/colab/libaice-v6-full-colab.ipynb` to
[Google Colab](https://colab.research.google.com/), choose L4 or A100
and run all cells. [Full training instructions](SEMANTIC.md#full-training-on-google-colab)
cover notebook packaging, checkpoint recovery and output files.

Run `make bundle-v6` to build and test the semantic packs, package the
calculator files in `bin/libaice-v6.zip` and create `bin/v6-training.zip`
for [the Colab notebook](training/colab/semantic_v6.ipynb). The v6 runtime
combines indexed questions with a sparse per-pack classifier. The pilot
adds Qwen-derived paraphrases and reviewed follow-up fields to 18 concepts.
See [SEMANTIC.md](SEMANTIC.md) for installation, limits and custom data.

## Compact factual packs (LAIP v5)

Install the updated `bin/LIBAICE.8xv` and replace the desired subject packs
with the matching `training/out/*.8xg` files. Existing v4 packs still run
their original inference path. A v4 subject pack needs rebuilding to use v5.
The chat API and LibLoad version are unchanged.

Run `make subjects` to compile the 11 archived subject datasets locally.
The converter still imports NumPy and PyTorch for legacy support. No GPU,
training or download of model weights is needed for v5. Use `make test-qa`
to replay the compiled subject packs with the host C reader and FILEIOC shim.

A JSONL row can include alternate questions that share one compressed answer.

```json
{"prompt":"What is a firewall?","aliases":["network firewall","firewalls"],"response":"A firewall allows or blocks network traffic according to rules."}
```

Use concise questions and add aliases for abbreviations and paraphrases.
The first answer wins for repeated questions after case, whitespace, articles
and trailing punctuation are normalized. Answers must fit 383 ASCII bytes.
The converter transliterates common math symbols and replaces unsupported
characters with `?`. Check the resulting text when importing Unicode.
For packs too large for a TI group, send **all** files listed by the
converter under `shards/<NAME>/` together. The chain holds up to 16 parts
of 64,000 payload bytes by default.

See [the v5 layout](PACKFORMAT.md) and [retrieval rules](INFERENCE.md).
Use `--legacy` with `--input` to train v4 Q&A. SNARK uses v4.

## Legacy HyperNet and shared runtime

- **Prompt-to-Bias Multiplicative HyperNetwork (`matrix_featurize` + `matrix_compose`):**
  - 128-dim signed word/trigram/bigram + structural cue featurizer
  - Word-modulated hidden state (`h_mod = h * (64 + mw) >> 6`, stored in `uint8_t` `[0, 191]`)
  - Autoregressive slot transforms (`T01[opener]`, `T12[core]`) + pairwise
    compatibility matrices (`M01`, `M12`)
  - Honest-unknown trivia gating (`unk_head`) + `{TOPIC}` prompt binding
  - Streaming top-24 `EXP_LUT` probabilistic softmax sampler (`~150 B` RAM,
    scales cleanly across arbitrarily large multi-AppVar packs)
  - `<5 ms` exact rational arithmetic & linear algebra solver (`lib/snark_math.c`)
- **`LAIP` v4 Chained AppVar Pack Groups ([PACKFORMAT.md](PACKFORMAT.md)):**
  - Every AppVar in a pack starts with a 24-byte `LAIP` v4 link header
    identifying its role (`head` vs `part`), sequence index, and `next_name` +
    `next_crc32` of the next AppVar in the batch.
  - Packs span as many AppVars (`<= 64 KiB` each, up to 16 parts / `~1 MiB`) as
    needed to hold the training data, read directly from Flash archive via
    `ti_Open` + `ti_GetDataPtr` (`FILEIOC`).
- **Dynamic Pack Discovery in [`chat/src/main.c`](chat/src/main.c) (`bin/AICHAT.8xp`, `9.3 KiB`):**
  - Scans Flash/RAM on startup via `ai_ScanPacks()`, lets users select any
    installed training source (`Y=` / `MODE`) and reload the chat cleanly,
    restores the original pack automatically on `WINDOW` (`ai_LoadContext`),
    displays color-differentiated prefix-free AI replies, and restores 16bpp
    TI-OS Homescreen cleanly on exit.

## Documentation

- [API.md](API.md) — C API (`ai_ScanPacks`, `ai_Init`, `ai_Request`, `ai_SaveContext`/`ai_LoadContext`)
- [INFERENCE.md](INFERENCE.md) — Exact integer HyperNet & symbolic math pipeline
- [PACKFORMAT.md](PACKFORMAT.md) — `LAIP` v4 chained AppVar binary specification
- [DIRECTIONS.md](DIRECTIONS.md) & [ENGINEERING_LOG.md](ENGINEERING_LOG.md) — Scope history & experiment log
- [docs/index.md](docs/index.md) — Project overview & usage guide

## Building From Source

Requires [CEdev](https://ce-programming.github.io/toolchain/) (with `ce-libify`,
`fasmg`, and `ez80-clang`) and Python 3 + PyTorch/NumPy for pack training:

```sh
# 1. Build LIBAICE.8xv, LIBAICE.lib, install headers/lib, and build AICHAT.8xp
make all

# 2. Build SNARK.8xg + all 11 individual subfield .8xg packs into training/out/
make packs
```

## Converting Your Own Training Data to AppVar Groups

Convert any JSONL (`{"prompt": "...", "response": "..."}`, `{"question": "...", "answer": "..."}`, ShareGPT `conversations`, Alpaca, or OpenAI `messages`), JSON, CSV/TSV, Markdown/Text (`Q:`/`A:`, headings, `::`, `=>`), or Parquet file into `.8xv` shards and/or an installable `.8xg` pack group using [`training/converter.py`](training/converter.py):

```sh
python3 training/converter.py \
    --input training/data/sample_flashcards.csv \
    --name BIO101 \
    --title "Biology 101" \
    --desc "Cells, DNA & ecology" \
    --format both \
    --out training/out
```

Send **`LibLoad` + `FILEIOC`** (`clibs.8xg`), **`bin/LIBAICE.8xv`**, **`bin/AICHAT.8xp`**, and any desired **`training/out/*.8xg`** (or shard `.8xv`) packs to your calculator (keep AppVars archived in Flash). To distill larger multi-AppVar Qwen3 packs on Google Colab, run [`training/colab/subject_packs_colab.ipynb`](training/colab/subject_packs_colab.ipynb). All training scripts, datasets, Colab notebooks, and pack outputs live under `training/`.
