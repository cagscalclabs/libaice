# Training data

Everything the language pack and subject experts were trained on, so you can
see what the weights learned from. The data generated for this project is
here, xz-compressed. The large public datasets it also uses are pinned by
revision and checksum instead of copied.

| File | What it is | Rows |
| --- | --- | ---: |
| `teacher/subtopics.jsonl.xz` | Subtopics per subject topic, written by the teacher | 64 |
| `teacher/messages.jsonl.xz` | Opening student messages per subtopic and style | 3,042 |
| `teacher/dialogues.jsonl.xz` | Two-turn conversations: message, reply, follow-up, reply | see SHA256SUMS |
| `teacher/directed.jsonl.xz` | The same openers with a directions turn first (when generated) | |
| `UPSTREAM.sha256` | Pins for SODA and smol-smoltalk, and the two corpora derived from them | |
| `SHA256SUMS` | Checksums of every file here and of what it decompresses to | |

Each row is `{"key": "subject|topic|subtopic|style|n", "value": [turns...]}`.
Subjects: `math`, `science` (educational), `ez80`, `blue`, `red` (dev) and
`core` (general chat). `make data-check` verifies all of it.

## Where it comes from

- **Teacher conversations** (`teacher/`): generated on a Mac by
  [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
  (Apache-2.0), run 4-bit through MLX
  (`mlx-community/Qwen2.5-7B-Instruct-4bit`, revision
  `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed`), by `host/distill/run.py`
  and `host/distill/directed.py`. Each subject has its own system prompt.
  Educational prompts have numbers masked so the teacher cannot leak
  values, and educational replies containing digits are dropped at training
  time (`host/lm/train_lm.py`). Dev prompts include reference notes.
- **Open conversation corpora** (`make open-data`, about 1.6 GB, not
  committed): [SODA](https://huggingface.co/datasets/allenai/soda)
  (CC BY 4.0) and
  [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
  (Apache-2.0), converted by `host/lm/opencorpus.py` into `host/open/lang`
  (SODA 250K + smol-smoltalk shard 0, 52M tokens) and `host/open/assist`
  (SODA 50K + all four shards). Both rebuild byte for byte from the pins.

## Which run used what

The trainer takes folders holding `dialogues.jsonl` (or `.jsonl.xz`), with
`FOLDER:N` repeating one N times. Teacher data was used as it grew, so earlier
runs saw the first rows of `teacher/dialogues.jsonl`:

| Checkpoint | Data |
| --- | --- |
| `lang.pt`, `lang-att.pt` (language pack) | `host/open/lang` + teacher rows 1–3,328 |
| `assist.pt`, `assist-att.pt` (assistant fine-tune) | `host/open/assist` + teacher rows 1–4,928, ×10 |
| Subject experts | teacher rows 1–7,104 of their subjects |

To rebuild one, unpack the first N rows into a folder (`xz -dc
data/teacher/dialogues.jsonl.xz | head -n N > DIR/dialogues.jsonl`) or point
the trainer at `data/teacher` for all of them.

## Updating

`make data` (`host/data.py pack`) recompresses `host/distill/out/full` into
`teacher/` and rewrites `SHA256SUMS`. xz output depends only on the input,
so unchanged data gives identical files and no diff. Commit when a dataset
version changes, not after every run. `host/data.py scan` lists emails,
URLs, phone numbers, IP addresses and @handles for review before
publishing.

## Licenses and attribution

- Teacher outputs: generated with Qwen2.5-7B-Instruct, Apache-2.0.
- `host/open/lang` and `host/open/assist` are derived from SODA by Kim et
  al., Allen Institute for AI, CC BY 4.0
  (https://huggingface.co/datasets/allenai/soda), and from smol-smoltalk by
  Hugging Face, Apache-2.0. They are not redistributed here; models trained on
  them carry the same attribution.
- The old engine's word table comes from potion-base-8M (MIT); see the main
  README.


## v5 / v8 Qwen3-32B-AWQ Distilled Corpus (`data/v5_qwen3/`)

Generated on Google Colab A100 using `Qwen/Qwen3-32B-AWQ` (Apache-2.0) via
`host/colab/distill_vllm.py` (`5.67M` generated tokens, hybrid thinking mode +
self-verification pass):

| File | Description |
| --- | --- |
| `v5_qwen3/subtopics.jsonl.xz` | 70 expanded subtopics (incl. college-level math) |
| `v5_qwen3/messages.jsonl.xz` | 3,342 opening prompts across 6 subjects |
| `v5_qwen3/dialogues.jsonl.xz` | 6,102 raw Qwen3-32B dialogues |
| `v5_qwen3/verdicts.jsonl.xz` | 1,211 Qwen3 self-verification verdicts on `ez80` & `math` |
| `v5_qwen3/verified_dialogues.jsonl.xz` | 6,020 verified dialogues (`98.7%` pass rate) |
| `v5_qwen3/directed.jsonl.xz` | 1,444 directed dialogues across 60 instruction paraphrases |
| `v5_qwen3/SHA256SUMS` | SHA-256 checksums for compressed & uncompressed files |

### v8 Transformer (`xformer_v8_rag2.pt`) Public Datasets

Streamed directly on Colab A100 via `host/colab/train_xformer.py` and
`host/colab/train_xformer_rag2.py` (not redistributed here):

- `HuggingFaceTB/cosmopedia-100k` (Apache-2.0) — educational textbooks & RAG passages
- `roneneldan/TinyStories` (CDLA-Sharing-1.0) — clean English fluency
- `HuggingFaceTB/smoltalk` (Apache-2.0) — refusal-free chat & Q&A
- `allenai/sciq` (CC BY-NC 3.0) — grounded full-sentence science QA
- `rajpurkar/squad_v2` (CC BY-SA 4.0) — unanswerable questions for honest-IDK grounding
