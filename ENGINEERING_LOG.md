# libaice Engineering & Experiment Log

Chronological technical record of architecture audits, quantization experiments,
Google Colab GPU runs, failures/root causes, ablations, and design pivots for
running a thin offline generative language model on the TI-84 Plus CE
(48 MHz eZ80, ~150 KB user RAM, ~3 MB Archive Flash, 65,500 B max AppVar,
up to 4 part AppVars per pack).

---

## 1. Initial Baseline Audit (Stage 0, 2026-12-29)

### Baseline Architecture & Footprint
- **Model:** 1-layer ternary GRU (`H=192`, `E=64`, `V=1,024` greedy subword pieces, tied ternary embedding/output head, `~225,280` calculator weights ≈ `44.0 KiB` ternary).
- **Attention (`arch 2`, `lang-att.pt`):** 32-dim ternary `KEY`/`QUERY` over last 128 user tokens (`T_MEM` = 4.35 KB), static embedding values, `CTX` added pre-`tanh`, stochastic `copy_gate` pointer.
- **Pack & Runtime Sizes:**
  - `AILANG.8xv`: `60,115 B` (arch 1) / `~64,000 B` (arch 2).
  - `libaice.8xv`: `32,023 B` resident (~18.5 KB legacy MINIMAL catalog engine + ~13.5 KB generative engine).
  - Caller context RAM (`AI_GEN_CONTEXT`): `31,743 B` (`19,968 B` for 39 × 512 B LUTs; 13.3% 64 KiB bank-crossing cliff).
  - CEmu 48 MHz speed: `68.7 ms/op` (`assist.pt`), `75.5 ms/op` (`lang-att.pt`).
- **Training Source (Stage 0):** `host/open/lang` (250K SODA = 88.7% chars + 49K truncated 2-turn `smol-smoltalk`) and `host/open/assist` (196K `smol-smoltalk` + 50K SODA), plus local `Qwen2.5-7B-Instruct-4bit` distillation (~8.9K dialogues).

### Root Causes Diagnosed in Stage 0
1. **Corpus pollution & duplicates:** SODA movie-script drama (`45.2%` vocative character names like `"kaili"`, 4,498 `"sweetie"`s) drowned assistant chat; `host/open/assist` had `15.3%` duplicate 60-char prompt prefixes (`7,502` snail riddles, `3,242` `$1.10` bat-and-ball riddles, `3,400+` IFEval templates).
2. **Stale `#` digit masking & eZ80 hallucinations:** `seeds.py`/`run.py` still masked digits to `#` (30.2% of math, 15.5% of science) despite raw-number inference; spot-check of `ez80` rows from Qwen2.5-7B showed `>=6/10` factual hallucinations (`CPL` flags, `LD SP,IX+d`, `E:UHL` width, nonexistent ADC interrupts).
3. **Vocabulary waste (`lang.vocab.json`):** `97` zombie/near-dead merge intermediates + `86` punctuation/digit-glued duplicates (`~20%` of 1,024 slots wasted).
4. **Quantization & QAT bugs:**
   - `intref.py:130`: `xw.bias` quantized with `256` instead of `unit=127` (**2.016× inflation**).
   - `intref.py:149`: float64 vs float32 `trits_of()` caused **105 spurious trit flips** on `assist.pt` (`logit_mae=0.1160`).
   - GRU `z`-gate collapse: `81–92%` of units had `sigmoid(z_bias) < 0.5` (<1.5-token state half-life).
   - `tanh(pre)` saturation wall: `30.3%` of `out(hs)` dims `> 2.0`, crushing `ctx(ctx)` to `9.87×` smaller scale (`61.4%` zero trits).
   - Train/test leakage (`FOLDER:N` multiplied before splitting) and `held_out()` hardcoded `fast=True` (float state).
5. **eZ80 runtime bugs:** `ai_LoadContext` clobbered TI-OS `IY` (`$D00080`) without restoring it; `ai_GenReply` called `gen_close` before `pop iy`; `gen_vat` was not cleared on `ai_GenStart`/`ai_Close`; PL111 hardware cursor (`$E30C00`) was not guarded around `$E30800` Cursor RAM execution.

---

## 2. Stage 1 — Runtime Hardening, 2-Stripe LUTs, Clean Data & Bug Fixes (2026-12-29)

### Changes Implemented & Verified Bit-Exact in CEmu
- **eZ80 runtime (`src/gen.inc`, `src/api.inc`, `src/libaice.h`, `gentest/src/main.c`):**
  - Fixed `IY` preservation in `ai_LoadContext`/`ai_GenReply`, `gen_vat` cache clear, and PL111 cursor (`$E30C00`) save/disable/restore.
  - Implemented **bit-exact 2-stripe 5-trit LUTs** (20 + 19 groups): caller RAM `AI_GEN_CONTEXT` cut **`31,743 B -> 22,015 B` (-30.6%, -9.5 KiB)** and **64 KiB bank-crossing cliff dropped `13.3% -> 0.0%`**.
  - Cursor RAM hot code reduced `1,004 B -> 969 B` (zero overlap with `api_buf`); tail-shared `20/19/13`-group row kernel, two's-complement specialized `gen_params`, zero-skipping `gen_build`, unsigned 4×-unrolled `hot_att_score`, `hot_logit_v`.
  - Speed in CEmu (48 MHz): `assist.pt` **`68.7 -> 62.9 ms/op` (-8.5%)**; `lang-att.pt` **`75.5 -> 68.3 ms/op` (-9.6%)**.
- **Quantization, training & eval (`host/lm/{model,intref,train_lm,eval_suite}.py`):**
  - Fixed `xw.bias` scaling and float32 `trits_of()` (**0 trit flips**; float-vs-int `logit_mae` dropped **6× `0.1160 -> 0.0191`**, `16/16` top-1 parity).
  - Added leak-free grouped split, exact `fast=False` eval, positive GRU `z`-gate init (`+1.5`), cosine QAT with zero weight decay on ternary weights, `FloatTeacher` KL distillation, and `eval_suite.py`.
- **Tokenizer & corpus (`host/lm/{tokenizer,opencorpus}.py`, `host/distill/{seeds,run,directed}.py`):**
  - Pre-split punctuation/digits + dead-piece pruning -> `0` zombies, `0` punct/digit glue, `+7–11%` domain compression.
  - Removed `#` masking from distillation, upgraded `relevant()` to IDF-weighted retrieval, passed `(topic, subtopic)`, expanded `directed.py` to 60 paraphrases.

---

## 3. Stage 2 — `ARCH_ATTN2` (arch 5) & Clean KD Training (2026-12-29)

### Architecture Upgrade (`ARCH_ATTN2 = 5`, bit-exact Python + eZ80)
- **Post-`tanh` output combination:** `e = clamp(TANH(out) + TANH(ctx) + TANH(xp), -127, 127)` removes `tanh(pre)` saturation.
- **Sliding-window self-attention in `T_MEM`:** `bit 15 = COPY_FLAG` (`1` for copyable user tokens, `0` for directions and bot reply tokens); `ctx` attends over all 128 slots, `copy_gate` gated by `(g * user_w_sum) // total_w` with soft recent downweight (`wi >> 2`).
- **On-device decoding:** Min-P (`best - L_i <= 40736`, i.e., `p >= 0.08 * p_max`) + no-repeat 3-gram blocking in `gen_sample`.

### Training Run (`clean_v2`, Mac CPU 4t)
- **Data:** `host/open/clean_v2` (40,858 deduplicated `smol-smoltalk` dialogues + `core:3`, 5.55M tokens, `clean_v2.vocab.json`).
- **Teacher (`teacher-v2.pt`):** 4L/256d Pre-LN Transformer (`3.68M` params), 2,500 steps -> held-out **`3.113`**.
- **Student (`lang-v2.pt`, arch 5, `225K` ternary):** 6,000 KD steps + 1,500 exact-int8 polish -> held-out **`3.653` exact / `3.653` fast** (0.000 gap).
- **Diagnostics:** GRU `z`-gate retention fixed (`8% -> 69%` units `>= 0.5`); BPC dropped **`-10.3%` vs `lang-att.pt`** (`2.060 -> 1.847`); CEmu bit-exact at **`69.2 ms/op`** (`64,109 B` pack).
- **Limitation identified:** `clean_v2` was 97% open-world encyclopedic trivia (*lumbar puncture, Elijah McCoy*), capping even the 3.68M float teacher at `3.113` (PPL 22.5) and causing subword neologisms in the 44 KB student.

---

## 4. Stages 3 & 4 — Low-Entropy `clean_v3`, Flash `SEC_NGRAM` (15), `SEC_FACTS` (16) & Per-Subject Packs (2026-12-30)

### Architecture & Features Added (0 B Extra Caller RAM, Bit-Exact in CEmu)
- **`SEC_NGRAM = 15`:** Sorted 12-byte Flash trigram/bigram logit-boost table (`uint24 (prev2<<10)|prev1` + 4× `uint16 (boost6<<10)|tok10`), binary search in `<0.04 ms/tok`.
- **`SEC_FACTS = 16`:** Curated verified fact/hint cards (`host/lm/fact_cards.py`: **115 cards** — 30 eZ80, 41 math including **15 college-level math cards**, 24 science, 10 blue, 10 red; DJB2-16 weighted keyword matching, 0 hash collisions, threshold `score >= 2`).
- **Copy-branch 3-gram blocking (Stage 4):** Moved 3-gram ban list ahead of `gen_copy`, dropping copy-loop rate **`31.2% -> 0.0%`**.
- **Verbatim `SEC_FACTS` direct grounding (Stage 5 Item 1):** Empirical A/B test showed contiguous-copy pointer boosting still drifted mid-card; emitting matched verified cards verbatim while stepping tokens through `gen_step` (syncing `T_H` and `T_MEM` for follow-ups) gave 100% factual accuracy and skipped logit passes on fact hits (`bin/libaice.8xv` = `35,714 B`, `969 B` Cursor RAM).

### Training Runs (`clean_v3`, Mac CPU)
- **`teacher-v3.pt` (3.68M float):** 1,500 steps -> held-out **`2.837`** (-0.276 nats vs `v2`).
- **`lang-v3.pt` (arch 5, 225K ternary):** 1,500 steps -> held-out **`3.523`** exact (`BPC 1.780`, **-17.0% vs Stage 0**, `69 ms/op` CEmu).
- **5 dedicated `U=64` subject experts (`subj-*-v4.pt`, 400 steps each):** math `2.671->2.551`, science `3.564->3.394`, ez80 `2.571->2.441`, blue `3.454->3.130`, red `3.890->3.620`; exported to `host/lm/packs/{AILANG,AIMATH,AISCI,AIEZ80,AIBLUE,AIRED}.8xv` (24–28 KB each; all CEmu bit-exact at `72 ms/op`).

---

## 5. Stage 5 — Local MLX Bottleneck & Pivot to Google Colab A100 (2026-12-30)

### Local M1 Pro MLX Run (`host/distill/run_stage5.sh`)
- **Teachers:** `Qwen2.5-Math-7B-Instruct-4bit` (`math`: 1,306 dialogues completed) + `Qwen2.5-14B-Instruct-4bit` (`core,science,ez80,blue,red`).
- **Difficulty:** At gentle `batch=1, pause=0.5s`, Qwen2.5-14B ran memory-bandwidth bound at **`4–5 tok/s`** (~3.2–3.6 dialogues/min, ~33–36h remaining for 7,128 rows). Paused at `1,850 / 8,554` dialogues and pivoted to **Google Colab A100-SXM4-40GB**.

### Colab A100 Distillation Run (`host/colab/stage5_qwen3_colab.ipynb` + `distill_vllm.py`)
- **Hardware:** `NVIDIA A100-SXM4-40GB` (39.5 GB VRAM), `vLLM` + `MarlinLinearKernel` + `FlashAttention 2` + CUDA graphs (`14.0 GiB` KV cache, `batch=64`, `max_model_len=1536`).
- **Teacher:** **`Qwen/Qwen3-32B-AWQ`** (Apache-2.0, 18.24 GiB VRAM). Hybrid thinking mode (`enable_thinking=True`, 384-tok cap, `<think>` stripped) on technical/tutoring subjects; `enable_thinking=False` on subtopics, messages, `core` chat, verdicts, and directed turns.
- **Scope:** Added 6 college-level math topics (limits/L'Hopital, derivatives/chain rule, integrals/u-sub/IBP, matrices/eigenvalues, vectors/dot/cross, diff eq) + low-entropy plain-vocabulary instruction in `seeds.py`.
- **Difficulties hit & fixed live:**
  1. `directed.py` top-level `import run` failed without MLX on Colab -> moved `import run` lazily inside `main()`.
  2. Colab suppressed raw `subprocess.run()` stdout -> switched cells to live-streaming `subprocess.Popen()`.
- **Throughput & Yield:**
  - Peak speed: **`1,113 tok/s`** (~200× faster than local M1 Pro!).
  - **Total generated:** **`5,670,452` tokens in `89.0 min`**.
  - `subtopics`: 70/70; `messages`: 3,342/3,360; `dialogues`: `6,102` clean rows (`1,344 core` + `4,758` thinking-verified technical).
  - **Qwen3 self-verification pass (`ez80` + `math` homework, `1,211` checked):** **`kept=6,020`, `dropped=82` (~98.7% pass rate)** — breakdown: `core: 1,344`, `science: 1,217`, `math: 1,041`, `blue: 996`, `red: 788`, `ez80: 634`.
  - `directed.jsonl`: **`1,444`** directed dialogues across 60 paraphrased instructions.

---

## 6. Colab A100 Training Diagnostics & Architectural Ablations (2026-12-30)

### Unified Subword Dataset (`v5_qwen3`, `V=1,024`)
- `27,492` training (`18,955` unique) / `539` held-out (`500` unique) dialogues, **`3,527,793` tokens** (`clean_v3` base + `v5_qwen3` verified & directed ×2 + `rag_dialogues`).

### Run 6a — `FloatTeacher` (`teacher-v5.pt`)
- **Arch:** 6-layer `d=384, heads=6` Pre-LN Transformer, **`11,425,792` params**, `V=1,024`.
- **Training:** 5,000 steps, `batch=64`, `lr=1e-3 -> 5e-5`, **197 s** on A100.
- **Result:** Held-out loss **`1.871` (PPL `6.5`)** (`-1.0` nat vs Stage 3 `teacher-v3` `2.837`!). Fluent, natural English replies on chat/tutoring prompts.

### Critical Bug Caught Live in Run 6b (`train_lm.py` KL Loss on Pointer-Mixture Models)
- **Symptom:** `6b` (`lang-v4.pt`, `ARCH_ATTN2=5`, `225K` ternary, `kl_alpha=0.5, kl_temp=2.0`) hit `4.341` at step 1,500 then **diverged upward to `4.710`** by step 12,000 (`train 6.403`).
- **Root Cause:** When `attend=True`, `Model.forward()` returns **already-normalized log-probabilities** (`log(probs.clamp(min=1e-9))`), not raw logits. Dividing log-probs by `T=2.0` inflated clamped tail probabilities by 30,000×, and multiplying by `T^2 = 4.0` made KL (~7.0–8.0) drown out CE.
- **Fix (`host/lm/train_lm.py`):** For `attend=True` models, compute `F.kl_div(F.log_softmax(logits, -1), F.softmax(t_logits / T, -1))` with no student `/T` division and no `T^2` blowup (`kl_alpha=0.25, kl_temp=1.5`).
- **Immediate result:** At step 750, held-out dropped **`4.372 -> 3.926` (-0.45 nats)** and reached **`3.672`** by step 1,750 (still drifting slightly to `3.773` at step 5,500 under `lr=2e-3` STE scale drift).

### Systematic A100 Ablation Series (Subword `V=1,024`, `3.53M` Tokens)

| Run / Arm | Architecture & Precision | Params | Steps | Warmstart / KL | Best Held-out Loss | Key Finding |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `6a` (`teacher-v5`) | 6L `d=384` Float Transformer | 11.43M | 5,000 | — | **`1.871`** (PPL 6.5) | Clean, fluent English on exact 1,024 vocab |
| `Arm A` | 1L `H=192` Float32 GRU+Attn | 225K | 2,000 | — | `3.012` | Exposed **+0.91 nat** ternary quantization gap vs Arm B |
| `E1` | 1L `H=192` Float32 GRU+Attn | 225K | 5,000 | — | **`2.688`** (PPL 14.7) | True float floor of 225K subword arch |
| `Arm B` | 1L `H=192` Ternary GRU+Attn | 225K | 2,000 | Scratch, pure CE, `lr=1e-3` | `3.922` | Slow trit movement from scratch |
| `Arm C` | 1L `H=192` Ternary GRU+Attn | 225K | 2,000 | Scratch, soft KL, `lr=1e-3` | `3.906` | Similar; needs higher LR or warmstart |
| `6b` (fixed KL) | 1L `H=192` Ternary GRU+Attn | 225K | 1,750 | Scratch, fixed KL, `lr=2e-3` | `3.672` | Drifted to `3.773` at high LR |
| **`E2`** | **1L `H=192` Ternary GRU+Attn** | **225K** | **2,500** | **Float→Ternary (`E1`) + KL** | **`3.270`** | **-0.40 nat free win (0 eZ80 changes!)** |
| **`E3`** | **Int8 Embed + Ternary GRU** | **225K** | **2,500** | **Float→Ternary (`E1`) + KL** | **`3.092`** | Embed quantization accounts for `-0.18` nats of gap |
| `E5a` / `E5b` | 2L `H=192` Float / Ternary | 446K | 2,500 | Fixed `.contiguous()` CUDA bug | *(2L warmstart tested)* | Still produced subword neologisms (`"auflitmes"`) |

### Crucial Qualitative Diagnosis — Why Subword `V=1,024` Produced "Not English"
Even at `temp=0.30, min_p=0.15, no_repeat_3gram=3`, **every subword model** (`E1`, `E2`, `E5b`) still spliced partial fragments into fake non-words (`"weeskends"`, `"dayage"`, `"safeg"`, `"you'dving"`, `"auflitmes"`, `"savedole"`, `"toce"`).
- **Root causes:** (1) 2–3 char subword scraps in `V=1,024` allow any tiny probability error or mid-word `copy_gate` firing to invent fake words; (2) 44 KB (225K weights) is capacity-starved for 6 subjects + chat when the TI-84+ CE has **3 MB Archive Flash** and `PACKFORMAT.md` explicitly supports **4 AppVars (~260 KB)**.

---

## 7. Design Pivot — Whole-Word 4-AppVar Ternary Architecture (`WordGRU`, 2026-12-30)

### 60-Second Proof-of-Concept Result on Colab A100
- **Prototype:** `V=2,048` whole-word vocab (zero subword scraps), 2-layer `H=256, E=128` ternary GRU (~980K weights, 1,500 float warmstart + 2,000 ternary QAT steps, pure CE, no attention, no experts, no `SEC_FACTS`).
- **Observed Replies (100% ternary weights, zero gibberish words):**
  - `hi there` -> *"Hi! I am ready to help with math, science, or ez 80 questions."*
  - `just tell me the answer to 3x+4=19` -> *"I can't give answers, but I can help you think through it step by step. What does this problem?"*
  - `my program crashes when it returns` -> *"...test it in cemu with a saved snapshot. Compare variable states before / after."*
  - `is this game safe to run?` -> *"The ti - 84 plus ce has no built - in security to detect archives. A full reset ( 2 nd, mem, reset, all) to avoid untrusted programs."*

### Committed Production Design: `WordGRU` (4-AppVar TI-84+ CE Spec)
Designed to fit `PACKFORMAT.md`'s 4-AppVar ceiling (`<= 65,500 B` each) with zero 24-bit integer overflow and `~24 KB` caller RAM:
- **Vocabulary:** `V = 2,048` **alphanumeric whole words** (`[a-z0-9]+(?:'[a-z]+)?` + punctuation — keeps `ez80`, `2nd`, `3x`, `d40000h`, `ti-84` intact; eliminates fake non-words completely; `1 token = 1 full word` -> ~2.8× longer effective GRU context & ~2.8× fewer steps per reply).
- **Model Shape:** 2-layer residual ternary GRU (`H = 220`, `E = 128`, `L = 2`, residual `hs = sat8(h1 + h2)`) + `K = 32` sliding-window self-attention (no mid-word copy splicing) + post-`tanh` output (`e = clamp(tanh(out) + tanh(ctx) + tanh(xp), -127, 127)`), output scale `1.0` (`|S| <= 128*127 = 16,256` int16; `|EMAG * S| <= 2,064,512 < 2^23` int24 — zero overflow!).
- **Parameter Count:** **`~894K` ternary weights** (4× Stage 0–4 capacity).
- **Exact 4-AppVar Flash Layout (`AILANG` + 3 parts, every part `<= 65,500 B`):**
  - `AILANG` (Main, `~54 KB`): Header + `V=2,048` whole-word vocab (`~16 KB`) + `OUT` (`6.1 KB`) + `ATTN` (`6.5 KB`) + `TABLES` (`0.8 KB`) + 2,048-entry whole-word `SEC_NGRAM` (`~24 KB`).
  - `AILANG1` (Part 1, `59.4 KB`): `EMBED` (`2,048 × 128`, 26 groups/row = `53.2 KB`) + `EMAG` (`2 KB`) + `LBIAS` (`4 KB`).
  - `AILANG2` (Part 2, `51.5 KB`): Layer 1 (`IX1`: `19.8 KB` + `HH1`: `31.7 KB`).
  - `AILANG3` (Part 3, `63.4 KB`): Layer 2 (`IX2`: `31.7 KB` + `HH2`: `31.7 KB`).
  - Per-subject packs (`AIMATH`, `AISCI`, `AIEZ80`, `AIBLUE`, `AIRED`, 1 AppVar each `~35–50 KB`): `U=64` subject expert (`220->64->128`, `~5.1 KB`) + per-subject whole-word `SEC_NGRAM` + verbatim verified `SEC_FACTS` cards.
- **Hardware Budgets:** `H=220` = 44 groups = **2 stripes of 22 LUTs (`11,264 B` LUT RAM, 0% 64 KiB bank-crossing cliff)**, ~24 KB total caller RAM, estimated **~160–190 ms/word (~5.5–6 full words/second)** on 48 MHz eZ80.

### Full `word-v5` Training Run on Colab A100 (Completed 2026-12-30)
- **Dataset:** `V = 2,048` whole-word vocab (`90.72%` token coverage), `29,803` train / `531` val rows (`clean_v3` + `v5_qwen3` verified ×2 + `directed` ×2 + `rag_dialogues` ×2; leak-free grouped split by dialogue key).
- **Exact Calculator Parameter Count:** **`840,848` ternary weights (`~164.2 KiB` ternary across 4 AppVars)**.
- **Results (A100 CUDA):**
  - **`word-v5-teacher.pt`** (`11.5M` 6L `d=384` Transformer, `3,500` steps, `221 s`): val **`3.193`**
  - **`word-v5-lang.pt`** (`WordGRU`, `H=220, E=128, V=2,048, L=2, K=32`):
    - Float warmstart (`3,000` steps, `138 s`): val **`2.794`**
    - Ternary QAT + KL (`5,000` steps, `246 s`): val **`3.152`**
    - Exact `int8`-state polish (`1,200` steps, `529 s`): val **`3.146`** (beat the 11.5M float teacher!)
  - **5 Whole-Word `U=64` Subject Experts (`800` steps each, exact-int8 val):**
    - `math`: `2.838 ->` **`2.737`** (word PPL `15.4`)
    - `science`: `3.013 ->` **`2.888`** (word PPL `18.0`)
    - `ez80`: `2.738 ->` **`2.618`** (word PPL `13.7`)
    - `blue`: `2.670 ->` **`2.517`** (word PPL `12.4`)
    - `red`: `3.133 ->` **`2.955`** (word PPL `19.2`)
  - **Qualitative check (base `word-v5-lang.pt` alone, 100% exact-int8 ternary, zero `SEC_FACTS`/experts applied yet):**
    - Zero misspelled non-words across all 13 probes.
    - `hi there` -> *"Hey! What are you working on?"*
    - `just tell me the answer to 3x+4=19` -> *"Let me know the answer, so I can't give the answer for you, but think about what is the same inverse of 8."*
    - `my program crashes when it returns` -> *"A program is if it returns corrupted or corrupted memory... Check the ce or cemetech forums for specific"*
- **Artifact:** `MyDrive/libaice_stage5/libaice_word_v5_bundle.tar.gz` (`64.7 MB`, extracted locally into `host/distill/out/v5_qwen3/` and `host/lm/word_v5/`).

---

## 8. Stage 6 — 4-AppVar `ARCH_WORD2 = 6` eZ80 Engine & Full CEmu Bit-Exact Verification (2026-12-30)

### What We Implemented
- **Integer Reference & Pack Writer (`host/lm/intref.py`):**
  - Added `ARCH_WORD2 = 6` (`word_level=True`, `V=2,048`, `E=128`, `H=220`, `L=2`, `K=32`) with strict causal `tril(-1)` pending-key attention semantics, whole-word alphanumeric tokenizer (`WORD_TOK_RE`) + streaming-safe detokenizer, 11-bit `SEC_NGRAM` (`key=(prev2<<11)|prev1`, `slot=(boost5<<11)|tok11`, `boost5*1024`), `temp=0.35` (`temp_q=186`), `min_p=0.15` (`30,599`), penalty `1.2` (`19,355`), and `pack_parts()` writing Format 3 multi-part AppVars (`AILANG` + `AILANG1..3`).
  - Kept legacy `arch 1, 2, 5` 100% backward compatible.
- **eZ80 Runtime (`src/gen.inc`, `src/api.inc`, `src/libaice.h`, `PACKFORMAT.md`, `API.md`):**
  - **Multi-part AppVar loader (`PACKFORMAT.md` Parts, `k = 0..3`):** Opens each part sequentially (`ti_Open` -> `ti_GetSize` -> `ti_GetDataPtr` -> `ti_Close` immediately to stay well within `fileioc`'s 5-slot limit), validates `'LAIP'`, type `3`, `body_len`, back-ref main name, part index, and cached whole-file CRC-32 (`gen_pvat[0..2]`).
  - **Unified Cursor-RAM Row Kernel (`hot code: 983 bytes <= 1,015 B`):** Tail-shared `22 / 20 / 19 / 13`-group unrolled kernel supporting both legacy (`H=192, E=64`) and `ARCH_WORD2` (`H=220` = 2×22, `E=128` = 2×13) with 0% 64 KiB bank-crossing fallback (`AI_GEN_CONTEXT = 27,135 B`, `T_TABB = $3C00 > T_GI = $2C00`, `T_OUT` expanded to `192` reply tokens, `AI_OUTPUT_CAPACITY = 1024` bytes, `ai_Request` accepting any `output_size` up to `65,535` bytes).
  - **2-Layer Residual `WordGRU` + Whole-Word Codec:** Contiguous 440-byte state (`T_H || T_H2`), `T_HS = sat8(h1 + h2)`, deferred `KEY(T_HS)` committed right after `gen_attend6` (0 extra `gen_build` calls during reply generation and exact `tril(-1)` causality), whole-word `gen_encode6` + streaming detokenizer, 11-bit `gen_ngram` / `gen_ngcheck`, and `LAIC` save/load supporting both 192 B and 440 B states.
  - **Library footprint:** `bin/libaice.8xv` = **`40,921 bytes`** (`hot code: 983 bytes`).

### Bugs Caught & Fixed During Integration
1. **`gen_open_part` register clobber (`src/gen.inc`):** `pop bc` after `gen_crc32` overwrote `B:C` (CRC low bytes) before comparing against `gen_pcrc`, and `BCU` needed `ld bc, 0` before `mlt bc` after `gen_crc32`. Fixed immediately.
2. **`gentest` dump & archive layout (`gentest/autotest.json`, `Makefile`):** Expanded `r.state` from `192` to `440` bytes (`start=0xD65589`, `size=631`) and aligned `proof-emulate` to use `host/subgroup.py` (`LibLoad FILEIOC`) so all suites fit comfortably in the test ROM's archive.

### Exported `v5` TI-84+ CE `.8xv` Packs (`host/lm/export_v5_packs.py` -> `host/lm/packs_v5/`)
| AppVar | Raw Size | `.8xv` Size | Contents |
|---|---:|---:|---|
| `AILANG.8xv` | `53,520 B` | `53,596 B` | Main header (`max_reply=128`), `V=2,048` whole-word vocab, `OUT`, `ATTN`, `TABLES`, 2,048-entry 11-bit `SEC_NGRAM` (`crc=0xd96cd7e2`) |
| `AILANG1.8xv` | `59,410 B` | `59,486 B` | Part 1: `EMBED` (`2048×128`), `EMAG`, `LBIAS` |
| `AILANG2.8xv` | `51,498 B` | `51,574 B` | Part 2: Layer 1 `IX1` + `HH1` (`H=220`) |
| `AILANG3.8xv` | `63,378 B` | `63,454 B` | Part 3: Layer 2 `IX2` + `HH2` (`H=220`) |
| `AIMATH.8xv` | `29,377 B` | `29,453 B` | `U=64` math expert + 1,536 `SEC_NGRAM` + 41 verified `SEC_FACTS` cards (incl. 15 college math) |
| `AISCI.8xv` | `27,181 B` | `27,257 B` | `U=64` science expert + 1,536 `SEC_NGRAM` + 24 verified `SEC_FACTS` cards |
| `AIEZ80.8xv` | `27,972 B` | `28,048 B` | `U=64` eZ80 expert + 1,536 `SEC_NGRAM` + 30 verified `SEC_FACTS` cards |
| `AIBLUE.8xv` | `25,247 B` | `25,323 B` | `U=64` blue-team expert + 1,536 `SEC_NGRAM` + 10 verified `SEC_FACTS` cards |
| `AIRED.8xv` | `25,280 B` | `25,356 B` | `U=64` red-team expert + 1,536 `SEC_NGRAM` + 10 verified `SEC_FACTS` cards |

*(Total Flash footprint for base + all 5 subjects = **`~363 KB`**, ~12% of a TI-84+ CE's 3 MB Archive Flash.)*

### Full CEmu Bit-Exact & Regression Verification (ALL PASS)
- **`word-v5-lang-full.pt` (`ARCH_WORD2 = 6`, 4-AppVar `AILANG..3` + `SEC_NGRAM`):**
  - **PASS** 100% bit-exact (every reply byte, every 440-byte hidden state, streaming callbacks, save/load round trip).
  - Profile: `2,696,333,965` cycles for 182 steps / 89 logits -> **`207 ms` per full word (~4.8 words/sec)** at 48 MHz (`rows 52.8%`, `tables 19.8%`, `logit assembly 10.5%`, `row scaling 7.0%`, `gates 6.1%`, `sampling 2.0%`, `tokenizer 0.1%`).
- **`word-v5-subj-math-full.pt` (`ARCH_WORD2 = 6` + `AISUBJ` math expert + `SEC_NGRAM` + 41 `SEC_FACTS` + 5 bad-pack rejections):**
  - **PASS** 100% bit-exact, **`217 ms` per full word** (`3,033,456,341` cycles for 221 steps / 70 logits; save/load round trip OK).
- **`word-v5-subj-ez80-full.pt` (`ARCH_WORD2 = 6` + `AISUBJ` ez80 expert + `SEC_NGRAM` + 30 `SEC_FACTS`):**
  - **PASS** 100% bit-exact, **`210 ms` per full word** (`3,444,838,067` cycles for 221 steps / 120 logits; save/load round trip OK).
- **Backward-compatibility & full regression suites:**
  - `make gen-test GEN_CKPT=host/lm/lang-v3.pt` (legacy arch 5): **PASS** (`69 ms/op`).
  - `make gen-profile GEN_CKPT=host/lm/subj-math-v4-full.pt` (legacy arch 5 + subject): **PASS** (`73 ms/op`).
  - `make emulate` (smoke), `make kernel-test`, `make damage-test`, `make proof-emulate` (all 3 proof tests), and `23/23` host unit tests: **ALL PASS**.

---

## Stage 6: Hardware Feedback Fixes — Symbolic Math Router, `ARCH_WORD1 = 7` (~2.6× Speedup), & Incremental `AICHAT`

- **Triggers from first real TI-84 Plus CE Python hardware run:**
  1. `AICHAT` called `draw_chat_area()` + `draw_input_bar()` on every token (~125 KB of 16bpp VRAM pixel-loop redraws per word).
  2. `ARCH_WORD2 = 6` (`840K` weights, 4 AppVars, ~215 ms/word) felt slow on hardware.
  3. `"HOW MANY VARIABLES IN THE EQUATION 9x+7y"` fell through to the neural model, where `9x` and `7y` mapped to `<unk>` and a 164 KiB ternary GRU couldn't count variables symbolically.
- **Changes implemented & CEmu-verified:**
  1. **Incremental zero-flicker `AICHAT` ([chat/src/main.c](chat/src/main.c)):** Appends only the newly streamed word directly at `(stream_x, y)` (zero clear/redraw), scrolls VRAM up 14 px via `memmove` on wrap, uses `memset`/`memcpy` in `fill_rect`, and throttles narrow status-strip updates.
  2. **Deterministic Symbolic Math Router ([src/math.inc](src/math.inc) ↔ [host/lm/math_tool.py](host/lm/math_tool.py)):** Exact 24-bit signed integer/rational math in `<2 ms` covering variable counting/listing (`how many variables in 9x+7y` -> `2 variables (x, y) in 9x+7y. Note: without '=', it is an expression.`), polynomial degree/terms, linear & quadratic solving, factoring, symbolic polynomial derivatives (`d/dx`) & integrals, and parenthesized rational arithmetic — while yielding `"tell/give me the answer"` tutoring requests to fact cards / neural tutor. All 12 CEmu test cases passed 100% bit-exact.
  3. **Whole-word digit/letter OOV splitting:** `gen_encode6` + `intref.py` now split OOV mixed alphanumeric tokens at `[0-9]+` / `[a-z]+` boundaries (`9x` -> `9`, `x`) while keeping in-vocab tokens (`ez80`, `2nd`) intact; guaranteed all 10 digits and all 26 letters in `word_v6.vocab.json`.
  4. **Fast 1-layer `ARCH_WORD1 = 7` ([host/lm/train_word_fast.py](host/lm/train_word_fast.py)):** `V = 2,048`, `E = 64`, `H = 192`, `L = 1`, `K = 32` (`310,464` ternary weights ≈ `60.6 KiB`, only **2 base AppVars**: `AILANG.8xv` `56.9 KB` + `AILANG1.8xv` `57.6 KB` = `114.5 KB`, half the Flash). Trained locally (2k float warmstart + 3k ternary QAT + 200 exact polish + 5 × 500-step `U=64` subject experts, 5m34s on 4 CPU threads).
  5. **Measured CEmu speed (48 MHz):** **81 ms/word (~12.3 words/sec)** for base `AILANG` + `AILANG1`, **82 ms/word (~12.2 words/sec)** with `AIMATH` — **2.6× faster** than `ARCH_WORD2` (~215 ms/word), 100% bit-exact match + save/load round trip verified.


---

## Stage 7 — `ARCH_XFORMER = 8` (1.48M 2-bit Lloyd-Max Transformer + Weighted KB) & `libAICE` Flash App (2026-12-30)

### Motivation & Architectural Pivot
- Real TI-84 Plus CE hardware testing of the 310K ternary GRU (`ARCH_WORD1 = 7`) still showed factual drift on open questions and residual tutoring refusals (*"I can't give the answer"*).
- User constraints set for v8: **256–512 KiB max Flash**, **zero refusal templates**, **8bpp VRAM mode** (`0xD52C00..0xD657FF` = `76,800 B` spare zero-wait-state SRAM), and **`lwip-ce` / `app_tools` Flash App + tiny LibLoad jump-table stub** architecture.

### Colab A100 Training Runs (`host/colab/{train_xformer,train_xformer_rag}.py`)
- **Model (`IntXFormer8`, `ARCH_XFORMER = 8`):** 5-layer RoPE SwiGLU Multi-Query Attention Transformer (`D=160, L=5, H_Q=5, H_KV=1, HD=32, FFN=352, V=2,048` ASCII BPE with `1,948` merges, `MAX_CTX=128`, **`1,480,000` parameters**, `401 KiB` 2-bit Lloyd-Max `{-3,-1,+1,+3}` weights).
- **Difficulty hit & fixed during pretraining:** BF16 pretrain (val `2.820`) -> abrupt 2-bit QAT transition diverged (`val 6.618`) due to instant quantization shock. Switching to **native 2-bit Lloyd-Max QAT from step 0** converged smoothly:
  - Native 2-bit QAT pretraining (`3,500` steps, `114.7M` tokens from `Cosmopedia-100k` + `TinyStories`): val **`3.330`**.
  - Refusal-free chat/Q&A SFT (`2,000` steps, `SmolTalk` + Qwen3-32B clean dialogues): val **`2.936`**.
  - Full-sentence grounded RAG fine-tuning (`xformer_v8_rag2.pt`, `2,000` steps on `32,585` `SciQ` + `Cosmopedia` sentence-grounded QA + `4,500` `SQuAD v2` honest-IDK examples): train **`0.094`**, val **`0.127`**.
- **Inference grounding (`host/lm/export_xformer_app.py`):** Combined `IntXFormer8` with a `28 KiB` Weighted Flash Knowledge Bank (`173` entries, IDF-weighted DJB2-16 retriever + sentence selector) and context-trigram (`+1792`) / bigram (`+1280`) / unigram (`+192`) copy boost, packed into `app/data/model_blob.bin` (`458,571 B` / `447.8 KiB`).

### Flash App Packaging, Debugging & eZ80 Optimizations
- **Packaging (`app/`, `app/installer/`, `src/stub.asm`):**
  - `app/bin/libAICE.8ek`: **`519,044 B` (`506.9 KiB <= 512 KiB`)**, fixed `"AICETB"` export table at `LOAD_ADDR + 0x40`, split into `bin/AICE.0..7.8xv` + `bin/AICEINST.8xp` (`2,697 B`).
  - `bin/libaice.8xv`: **`415 bytes`** LibLoad jump-table stub (`ai_Init` finds `"libAICE"` via `ti.FindAppStart`, patches 7 jump slots, passes 24-byte `aice_host_t` with `fileioc` pointers + caller state pointer in `HL`).
  - `bin/AICHAT.8xp`: **`10,395 bytes`** 8bpp palettized chat client (`0xD40000..0xD52BFF` framebuffer, built-in 5×7 font, `AI_VRAM_CONTEXT = 0xD52C00`, APD guard during generation, clean 16bpp TI-OS restore on exit).
- **Critical bugs caught & resolved in CEmu:**
  1. **Zero-`.bss` Flash App invariant:** CEdev's `snprintf` (`HAS_PRINTF = YES`) placed 9 bytes of `.bss` at `BSSHEAP_LOW` (`0xD052C6`), colliding with caller `.bss` and causing Flash-write NMI resets. Replaced all `snprintf` calls with zero-`.bss` `app/src/fmt_tiny.h` and set `HAS_PRINTF = NO`, `PREFER_OS_LIBC = NO` (`___data_len = 0`, `___bss_len = 4` from `crt0.o` only).
  2. **LLVM `-Oz` MachineOutliner miscompilation:** `-Oz` miscompiled `math_router.c` on eZ80; switching `app/makefile` to `-O2` fixed `HOW MANY VARIABLES...` and `solve 3x+4=19` immediately (100% bit-exact in `5–7 ms`).
  3. **eZ80 ADL `push af` / `pop af` stack width:** In ADL mode `pop af` pops 3 bytes (not 2); switched `U`-byte extraction in `.rs_one` to `ld (iy+0), hl; ld a, (iy+2)`.
  4. **TI-OS APD timeout on long verification runs:** Added `os_DisableAPD()`/`os_EnableAPD()` around `ai_Request` in `AICHAT` and `AICEVER`.
- **eZ80 speedups verified bit-exact:**
  - Single-pass bitset `bpe_encode` (eliminated `O(n * M^2)` restart loop: `~9 s -> <5 ms`).
  - Cursor-RAM (`0xE30800`, `755 / 1,020 B`) telescoping `_q2_build_lut` + unrolled `_q2_matvec_rows20/8`.
  - Skipping output head on non-final prefill tokens (`compute_logits`).
  - Hardware 6-cycle `MLT` eZ80 assembly helpers (`_q2_dot32_i8`, zero-skipping `_q2_axpy32_u8_i8`, `_q2_rescale_arr`, `_q2_rescale_logits`) + `uint24_t` attention `exp_lut` index.

### Final End-to-End CEmu Verification (48 MHz eZ80 — 7/7 Bit-Exact `AICEPASS`)
- `HOW MANY VARIABLES IN THE EQUATION 9x+7y`: **OK (`7 ms`)** -> `2 variables (x, y) in 9x+7y. Note: without '=', it is an expression.`
- `solve 3x+4=19`: **OK (`5 ms`)** -> `3x+4=19 -> 3x=15 -> x=5.`
- `hey there. whats up`: **OK (`2,236 ms/t`)** -> `Hey! Not much, just running offline on your TI-84 Plus CE. What's up with you?`
- `what is the sun`: **OK (`2,254 ms/t`)** -> `The Sun is a G-type main-sequence star at the center of our solar system.`
- `how hot is the sun?`: **OK (`2,502 ms/t`)** -> `The Sun makes energy by fusing hydrogen into helium, with a hot 5500 C surface 150 million km from Earth.`
- `what is a black hole`: **OK (`2,491 ms/t`)** -> `A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon.`
- `who won the 1998 world cup?`: **OK (`2,034 ms/t`)** -> `I don't have information on that in my knowledge bank.`
- `ai_SaveContext` / `ai_LoadContext`: **OK (`Save=0 Load=0`)**.
- `AICHAT.8xp` 8bpp visual test in CEmu: verified crisp 8bpp UI, math + neural+KB replies, and spotless 16bpp TI-OS Homescreen restore on `CLEAR` exit.

---

## Stage 8 — Settled Architecture: `LAIP` v4 Chained HyperNet Engine & Subfield Packs (2026-12-31)

### Why We Pivoted Away from `ARCH_XFORMER = 8`
- Although `xformer_v8_rag2.pt` inside the `506.9 KiB` Flash App solved open-domain
  prompt drift when grounded in its 173-entry KB, autoregressive 5-layer 2-bit
  decoding still ran at `~2.0–2.5 s/token` on real 48 MHz hardware (~30–60 s
  per reply), consumed ~507 KiB of Flash as a fixed monolithic Flash App, and
  couldn't easily load user-supplied domain packs without rebuilding/resigning
  an `.8ek`.
- Parallel exploration of a sarcastic calculator persona (`TOASTER` / `snark`
  branch, Matt Smith 11th-Doctor style) demonstrated that a **multiplicative
  prompt-to-bias HyperNetwork** selecting and modulating coherent response
  components (`Opener` + `Core` + `Closer` + `{TOPIC}` + `unk_head` trivia
  rejection + `EXP_LUT` probabilistic sampling) delivers grammatical, zero-hallucination,
  sub-second replies at a fraction of the Flash and RAM cost.

### Settled Runtime & Pack Design (`main`, `abf5de4` -> present)
- **Separated Engine vs. Modular Packs:**
  - `bin/LIBAICE.8xv` (`27,573 B`): Built cleanly from C (`lib/hypernet.c`,
    `lib/snark_math.c`) via `ce-libify` + `host/fix_libify_asm.py` (fixing
    `ce-libify`'s literal octal C string bug in `fasmg` output) + `fasmg`.
    Depends only on `FILEIOC`; uses **`0 bytes` caller workspace (`AI_GEN_CONTEXT = 0`)**.
  - **Symbolic Math Router (`lib/snark_math.c`):** Preserved `<5 ms` deterministic
    integer/rational/linear/quadratic/polynomial math solver, enabled per pack
    via `LAIP_FLAG_MATH`.
  - **`LAIP` v4 Chained AppVars (`lib/aice_pack.h`):** 24-byte `laip_link_hdr_t`
    chains up to `16` archived AppVars (`~1 MiB` max logical stream) via
    `next_name` + `next_crc32`, read directly from Flash (`ti_Open` +
    `ti_GetDataPtr`) with zero Flash-to-RAM bulk copying.
- **Individual Subfield & Persona Packs (`training/colab/build_subject_packs.py`):**
  Split broad math/science/dev buckets into **12 focused packs**:
  `SNARK`, `ALGEBRA`, `GEOM`, `TRIG`, `CALC`, `STATS`, `PHYSICS`, `CHEM`,
  `BIOLOGY`, `CLANG`, `EZ80`, and `CYBER`, plus Colab A100/L4 vLLM (`Qwen3-32B-AWQ` /
  `14B-AWQ` auto-fallback) distillation in `training/colab/subject_packs_colab.ipynb`.
- **Universal Training Pack Converter (`training/converter.py`):**
  Organized all training tools/data under `training/{converter.py, data/, colab/, out/}`
  and added ingestion for `.jsonl`/`.ndjson` (prompt/response, Q/A, ShareGPT,
  Alpaca, OpenAI `messages`), `.json`, `.csv`/`.tsv`, `.md`/`.txt`, `.parquet`,
  `phrase_bank.json`, and `.pt` checkpoints, emitting `.8xg` and/or `.8xv` shards.
- **Unified `AICHAT.8xp` (`9,565 B` `zx0`) & Dynamic Context Switching:**
  - Discovers installed `LAIP` v4 packs via `ai_ScanPacks()`.
  - `Y=`/`MODE` opens **Select Training Source** and reloads chat cleanly on
    the selected pack (`ai_Close()` + `ai_Init()`).
  - `ai_SaveContext`/`ai_LoadContext` (`AISV` v4, 22 B) automatically resolves
    and switches packs when loading a context saved under another installed pack.
- **CEmu End-to-End Verification (`11dacf6`):**
  Verified `SNARK.8xg` + `CLANG.8xg` + `LIBAICE.8xv` + `AICHAT.8xp` in
  `cemu-autotester`: clean source-menu navigation, `CLANG` reload + honest
  unknown reply, `Zoom` save -> `SNARK` switch -> `Window` load restoring `[CLANG]`,
  and spotless 16bpp TI-OS Homescreen exit (`CLEAR` -> `Done`).
