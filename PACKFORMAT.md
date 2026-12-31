# Model pack format, version 3 (draft)

Status: implemented for single-AppVar language and subject packs (arch 1, 2, 5),
2-AppVar fast whole-word packs (`ARCH_WORD1 = 7`), and 4-AppVar 2-layer whole-word
packs (`ARCH_WORD2 = 6`, up to 3 part AppVars).
See Implemented below. Replaces the fixed 16-byte LAIP version 2 header. All
integers little-endian. A pack is one main AppVar plus up to 3 part AppVars
(see Parts), 4 AppVars in all, each at most 65,500 bytes.

## Prefix

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 4 | Magic `LAIP` |
| 4 | 1 | Format version, 3 |
| 5 | 1 | Pack type: 0 subject, 2 language, 3 part. Anything else is invalid. |

The body starts at offset 6. Packs are not signed, and none needs to be: a
pack is data, never executed, and holds no permissions. Every pack gets the
same treatment, so there is nothing a forged or edited pack could unlock.
What a subject pack teaches, and how (hints first, the full answer when the
student asks for it), is trained behaviour in its weights.

## Body

| Size | Field |
| ---: | --- |
| 3 | Body length. Must equal file size minus body start exactly. |
| 3 | Reserved. Must be 0, or the pack is rejected. |
| 2 | Pack version, for display and rollback checks |
| 8 | AppVar name, NUL padded. Must match the name it was opened by. |
| 1 | Subject count n, 1 to 8 |
| n | Subject IDs. 1 general, 2 math, 3 science, 4 eZ80, 5 blue team, 6 red team, 128 to 255 community |
| 1+t | Title length t (0 to 24), printable ASCII |
| 1+p | Starting prompt length p (0 to 160), printable ASCII |
| 1 | Architecture ID. The library rejects IDs it does not implement. |
| 4 | Subject packs: CRC-32 of the language pack body they were trained on. Rejected with any other language pack. 0 in the language pack. |
| 6 | Dimensions: vocabulary size (2: up to 1,024 for arch 1/2/5, up to 2,048 for arch 6/7), embedding width (1: 64 or 128), hidden width (1: 192 or 220), layers (1: 1 or 2), maximum reply tokens (1: 1..192) |
| 1 | Part count k, 0 to 3 |
| 12k | Parts: AppVar name (8, NUL padded), CRC-32 of the part file (4) |
| 1 | Section count s, at most 20 |
| 8s | Sections: type (1), part (1, 0 for this AppVar, 1..k for a part), offset from that part's body start (3), length (3) |
| rest | Section data held in this AppVar. Language pack: vocabulary, embeddings, base recurrent weights, output head, per-row scales, default-directions state. Subject pack: expert weights and scales, starting-directions state. Either may add a next-token memory table, usually in a part. |
| 4 | CRC-32 (IEEE) over the body up to this field. Catches damage only and grants nothing. |

Before using any byte the library checks that every length and offset stays
inside the body, with no overlap and no 24-bit wrap, and that each section's
length is exactly what the dimensions require. A pack whose dimensions need
more scratch RAM than the library has is rejected, never truncated. Pack
bytes are data and are never executed.

## Parts

A pack too large for one AppVar keeps sections in part AppVars. The client
names only the main AppVar. Opening it opens every listed part, and the pack
loads only if all of them are present, archived or in RAM, and match.

A part file is the prefix with type 3 followed by:

| Size | Field |
| ---: | --- |
| 3 | Body length, as in the main body |
| 8 | Main AppVar name, NUL padded |
| 1 | Part number, 1..3 |
| rest | Section data |

- **Binding.** The main body records each part's CRC-32 over the whole part
  file, so a part from another pack or another build is caught before use.
  This guards against mix-ups and damage, not tampering: there is nothing to
  tamper for.
- **Parts carry nothing of their own.** No title, no header fields.
  A part cannot be selected as a pack. Its back-reference (main name and part
  number) must match, which catches mix-ups between packs early.
- **Cost.** Each part is checked once per session on first use and cached
  by address and length, like the main pack's CRC.
- **Errors.** A missing part fails as "Pack is not installed", naming the
  part. A part that does not match fails as "Pack is damaged".

## Implemented

What the library accepts today:

- Language pack (type 2) `AILANG`: architecture 1 (GRU), architecture 2
  (GRU with user-turn attention, section 12), architecture 5 (`ARCH_ATTN2`:
  1-layer `H=192, E=64, V<=1024` subword GRU with post-`tanh` output,
  128-token sliding-window self-attention with bit-15 copyability flags,
  Min-P `gap <= 40736`, and no-repeat 3-gram blocking), or architecture 6
  (`ARCH_WORD2`: 4-AppVar multi-part whole-word 2-layer residual GRU,
  `H=220, E=128, V<=2048, L=2, K=32`, sections `1..12`, `14`, and layer-2
  sections `17..20` (`IX2`, `IX2P`, `HH2`, `HH2P`) split across `AILANG` +
  parts `AILANG1..AILANG3`, optional 11-bit `SEC_NGRAM`, Min-P `gap <= 30599`,
  whole-word encoder with digit/letter OOV splitting), or architecture 7
  (`ARCH_WORD1`: fast 2-AppVar whole-word 1-layer GRU, `H=192, E=64, V<=2048,
  L=1, K=32`, post-`tanh` output, causal content-word attention without copy
  gate, optional 11-bit `SEC_NGRAM`, split across `AILANG` + `AILANG1`, ~75–85
  ms/word on 48 MHz eZ80).
  temperature `0.35`, repetition penalty `1.2`, no-repeat 3-gram blocking).
  TABLES (section 14, 813 bytes) must match the reference tables (checked by
  CRC-32). Caller context RAM for NORMAL is `AI_GEN_CONTEXT` = 27,135 bytes
  (2-stripe 22-group 5-trit LUTs, up to 192 reply tokens, 0% 64 KiB bank-crossing fallback).
- Subject pack (type 0, reserved bytes 0): architecture 3 (expert width
  `U = 64`) or 4 (`U = 192`, arch 1/2/5 only), requiring section 13 (expert:
  `XW` and `XP` codes and params matching the open `AILANG`'s `H` and `E`)
  and optionally carrying section 15 (`SEC_NGRAM`, pruned 2/3-gram Flash
  logit boost table, `4 + 12*count` bytes, `count <= 4096`: 10-bit tokens
  with `boost6*512` for arch 1/2/5, 11-bit tokens with `boost5*1024` for
  arch 6; also optionally allowed in `AILANG`, overridden by `AISUBJ`) and
  section 16 (`SEC_FACTS`, verified Tiny RAG fact/hint cards, `count <= 512`,
  DJB2-16 weighted keyword matching emitting the matched card verbatim when
  `score >= 2` and syncing GRU/attention state). Its language pack CRC field
  and dimensions `(V, E, H, L)` must match the open `AILANG`.
- Multi-part loading (`k = 1..3`) is implemented for `AILANG`: each part
  AppVar is opened sequentially, verified by magic/type/body length/back-ref
  and cached whole-file CRC-32, and its `fileioc` slot closed immediately to
  stay within the 5-slot OS limit.

## Answers and hints

The library does not mask digits or operators or intercept "just tell me"
prompts. Exam mode on the CE already disables programs, so a structural block
added little and got in the way of legitimate use. Subject experts are
trained to encourage the student to work a problem through (ask what they
tried, give the next step) rather than hand over answers, but nothing stops
an answer. That is a tendency of the weights, not a rule.
