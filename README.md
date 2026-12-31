# libaice

Offline prompt-modulated HyperNet AI library (`LIBAICE.8xv`), interactive chat
client (`AICHAT.8xp`), and user training-pack converter for the TI-84 Plus CE.

Instead of hardcoding a single heavyweight Flash App, `libaice` separates a
compact **`27 KiB` LibLoad runtime engine** (`LIBAICE.8xv`, built from C via
`ce-libify`) from **installable, multi-AppVar chained weight packs (`.8xg`)**.
Install `SNARK.8xg` for the 11th-Doctor sarcastic calculator persona, install
individual subfield packs (`ALGEBRA`, `GEOM`, `TRIG`, `CALC`, `STATS`,
`PHYSICS`, `CHEM`, `BIOLOGY`, `CLANG`, `EZ80`, `CYBER`), or convert your own
JSONL/CSV Q&A data into custom `.8xg` AppVar chains in seconds.

## Architecture Highlights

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
