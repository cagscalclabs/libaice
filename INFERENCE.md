See [LAIP v6](SEMANTIC.md) for the semantic extension to this format.

# LAIP v5 factual inference

A v5 request uses deterministic retrieval. A math-enabled pack can route a
standalone calculation to the symbolic solver first. The C reader scans
the vocabulary and question records directly from the chain. Its working
memory stays bounded as the pack grows, while lookup time scales with
vocabulary and query count.

The tokenizer retains the first 12 content terms, including repeats and
common math operators. Exact dictionary matches win. Otherwise both words
must be at least five characters long and exactly one dictionary entry
must be one insertion, deletion, substitution or adjacent swap away.
Unknown or ambiguous terms stop retrieval.

Candidates need two thirds of the request and half of the indexed query.
A one-term request requires a one-term entry. The score adds 64 per hit,
the matched term weights, 8 for matching intent and 4 for exact sequence.
Each unmatched indexed term costs 12. Equal best scores for different
answers request clarification. Unmatched requests get a fixed fallback.
Sampling, recency and feedback do not change factual answers.

# On-Device Inference Architecture (`LAIP` v4 HyperNet)

`libaice` (`LIBAICE.8xv`, `30,464 B`) runs a **multiplicative prompt-modulated
HyperNetwork** plus an optional **exact symbolic math solver** directly against
Flash-archived AppVar chains (`ti_Open` + `ti_GetDataPtr`), with **zero caller
workspace (`AI_GEN_CONTEXT = 0`)**.

---

## 1. Execution Pipeline (`ai_Request`)

1. **Symbolic Math Short-Circuit ([lib/snark_math.c](lib/snark_math.c), `<5 ms`):**
   - Enabled when the active head pack has `LAIP_FLAG_MATH` (`bit 0` of
     `laip_link_hdr_t.flags`).
   - Deterministically evaluates integer/rational arithmetic, variable counting
     and listing, polynomial degree/terms, linear & quadratic equations,
     factoring, and basic derivatives/integrals before neural composition runs.
2. **128-Dim Structural + Lexical Featurizer (`matrix_featurize` in [lib/hypernet.c](lib/hypernet.c)):**
   - Parses up to `24` lowercase alphanumeric tokens from the prompt (`<= 160 B`).
   - Accumulates into `hash_mod = d_in - n_cue = 112` DJB2-hashed buckets:
     - Word unigrams: `+/-4`
     - Character 3-grams (`#abc` for words `>= 4` chars): `+/-1`
     - Adjacent word bigrams (`w1_w2`): `+/-6`
   - Populates `n_cue = 16` structural & attitude indicators (`+/-8`):
     `has_q || has_wh`, `has_ex`, `has_dig`, `nw <= 2`, `nw >= 6`, compliment
     words, insult words, trivia words, Doctor/calculator lore words, `you`,
     `me/I`, math keywords, AI comparison keywords, time/weather words, WH-word,
     and mixed compliment/insult + question polarity.
   - Clamps each bin to `[-16, 16]` and scales linearly to `int8` (`[-120, 120]`).
3. **Multiplicative Prompt-to-Bias Forward Pass (`matrix_compose`):**
   - Reads weight rows directly from Flash segments via `chain_ptr` (`uint8` /
     `int8` / `int32`), handling multi-AppVar segment boundaries seamlessly via
     `row_scratch[128]`.
   - **Hidden representation:**
     `h[i] = clamp(relu((sum_j W1[i,j]*x[j] + B1[i]) * k1_mul >> 9), 0, 127)`
   - **Prompt-dependent weight modulation:**
     `mw[i] = clamp(((sum_j WM[i,j]*x[j] + BM[i]) * km_mul) >> 9, -48, 48)`
     `h_mod[i] = clamp((h[i] * (64 + mw[i])) >> 6, 0, 191)`
   - **Residual hidden state + session preference overlay:**
     `u0[i] = clamp(((sum_j W2[i,j]*h[j] + B2[i]) * k2_mul >> 9) + h_mod[i] + g_pref_bias[i], 0, 127)`
     where `g_pref_bias[0..H-1]` (`[-40, 40]`) accumulates feedback nudges
     (`+/-last_u0[d] >> 4`) from short good/bad user follow-ups (`<= 5` words,
     or `<= 8` words with an explicit reply target, no `?`, negation-aware)
     and persists to `LibAISav.8xv`.
   - **Honest-unknown trivia gate (`unk_head`):**
     `unk_s = ((sum_j WU[j]*u0[j] + bu) * m_u) >> 10`
     Positive `unk_s` adds `unk_boost = min(unk_s * 2 + 128, 640)` to cores
     flagged `is_unk` (`off_is_unk`), preventing confident fabrication when a
     prompt is outside the pack's knowledge domain.
4. **Autoregressive Slot Modulation & Streaming Top-24 Sampling:**
   - **Opener (`oid`):** Scores `EO * u0 + BO` (scaled by `m_o >> 10`), keeps
     top-24 candidates in `g_topk[24]`, and samples using `exp_lut[diff * 2]`
     (`min_p_gap = 72`) with an RTC + turn + prompt-hashed LCG PRNG.
   - **Opener-conditioned modulation (`u0 -> u1`):**
     `u1[d] = clamp((u0[d] * (64 + T01[oid][d])) >> 6, 0, 127)`
   - **Core (`cid`):** Scores `EC * u1 + BC` (scaled by `m_c >> 10`), skips
     entries with `M01[oid][cid] == -128` or missing `{TOPIC}` (`off_has_topic`
     when `extract_topic()` finds `< 3` chars), adds compatibility `4 * M01`,
     adds `+48` for liked cores / `-140` for disliked cores (`8`-entry rings),
     adds `unk_boost` if `is_unk`, applies a `-80` penalty to the last 6 recent
     cores, and samples top-24 (`min_p_gap = 68`).
   - **Core-conditioned modulation (`u1 -> u2`):**
     `u2[d] = clamp((u1[d] * (64 + T12[cid][d])) >> 6, 0, 127)`
   - **Closer (`zid`):** Scores `EZ * u2 + BZ` (`M12[cid][zid] != -128`) and
     samples top-24 (`min_p_gap = 64`).
   - **Phrase assembly:** Joins `Opener` + `Core` (substituting up to 3
     extracted topic words / `<= 22` chars into `{TOPIC}` when flagged) + `Closer`.

---

## 2. Chained `LAIP` v4 Flash Layout

A pack is never copied or decompressed into RAM. Every AppVar starts with a
24-byte `laip_link_hdr_t` (`magic="LAIP"`, `version=4`, `kind=0|1`, `seq_idx`,
`next_name[9]`, `next_crc32`, `part_bytes`, `flags`). Concatenating up to
`LAIP_MAX_CHAIN = 16` AppVars (`<= ~1 MiB`) forms one logical weight & string
stream indexed directly from Flash pointers in `g_segs[]`. See
[PACKFORMAT.md](PACKFORMAT.md) for byte offsets.

---

## 3. Earlier Archived Experiments

Earlier experimental architectures (`Format 2` embedding-bag catalog,
`ARCH_ATTN2 = 5` subword GRU, `ARCH_WORD2 = 6` / `ARCH_WORD1 = 7` word-GRU,
and `ARCH_XFORMER = 8` 507 KiB Flash App) are preserved in git history (`fe95040`
and earlier) and documented chronologically in
[ENGINEERING_LOG.md](ENGINEERING_LOG.md).
