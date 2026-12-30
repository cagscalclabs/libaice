# Model pack format, version 3 (draft)

Status: implemented for language, educational and signed dev subject packs
without parts; parts are not implemented yet. See Implemented below. Replaces the fixed
16-byte LAIP version 2 header. All integers little-endian. A pack is one main
AppVar plus up to 3 part AppVars (see Parts), 4 AppVars in all, each at most 65,500 bytes.

## Prefix (never signed)

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 4 | Magic `LAIP` |
| 4 | 1 | Format version, 3 |
| 5 | 1 | Pack type: 0 educational, 1 dev, 2 language, 3 part. Anything else is invalid. |
| 6 | 2420 | Dev only: ML-DSA-44 signature (FIPS 204, pure, context string `libaice-dev-pack-v1`) |

The body starts at 6 for educational packs and at 2426 for dev packs. The
signature covers the whole body, from its first byte to the end of the file.
The language pack (type 2) is laid out like an educational pack: unsigned,
flags 0. It is trusted no more than an educational pack, because the core
heuristics, not the weights, enforce every structural limit.

Changing the type byte alone cannot add permissions. Educational to dev needs
a valid signature. Dev to educational moves the body start, and then the
body's flags must be zero and its length must match, so the pack is rejected.

## Body (signed for dev packs)

| Size | Field |
| ---: | --- |
| 3 | Body length. Must equal file size minus body start exactly. |
| 2 | Capability flags. Must be 0 in educational packs. |
| 1 | Key ID, index into the public keys built into the library. 0 in educational packs. |
| 2 | Pack version, for display and rollback checks |
| 8 | AppVar name, NUL padded. Must match the name it was opened by. |
| 1 | Subject count n, 1 to 8 |
| n | Subject IDs. 1 general, 2 math, 3 science, 4 eZ80, 5 blue team, 6 red team, 128 to 255 community |
| 1+t | Title length t (0 to 24), printable ASCII |
| 1+p | Starting prompt length p (0 to 160), printable ASCII |
| 1 | Architecture ID. The library rejects IDs it does not implement. |
| 4 | Subject packs: CRC-32 of the language pack body they were trained on. Rejected with any other language pack. 0 in the language pack. |
| 6 | Dimensions: vocabulary size (2), embedding width (1), hidden width (1, at most 192; larger is rejected), layers (1: 1, or 2 when the pack ships the layer used by reasoning HIGH), maximum reply tokens (1) |
| 1 | Part count k, 0 to 3 |
| 40k | Parts: AppVar name (8, NUL padded), SHA3-256 of the part file (32) |
| 1 | Section count s, at most 16 |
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

- **Binding.** The main body records each part's SHA3-256 over the whole
  part file. In a dev pack that list sits inside the signed body, so the
  signature covers every part and swapping or editing one fails. CRC-32
  would not do here: it can be forged on purpose. SHA3-256 reuses the Keccak
  core already needed for ML-DSA.
- **Parts carry nothing of their own.** No flags, no signature, no title.
  A part cannot be selected as a pack. Its back-reference (main name and part
  number) must match, which catches mix-ups between packs early.
- **Cost.** Each part is hashed once per session on first use and cached by
  address and length, like the main pack's signature check. About 1 to 2
  seconds per 60 KB part, estimated, not measured.
- **Errors.** A missing part fails as "Pack is not installed", naming the
  part. A part that does not match fails as "Pack is damaged".

## Implemented

What the library accepts today:

- Language pack (type 2) `AILANG`: architecture 1 (GRU), or 2 (GRU with
  attention, section 12). Sections 1 to 11 as host/lm/intref.py writes them,
  plus section 14, the SIG, TANH and EXP tables (813 bytes), which must be
  exactly the reference tables (checked by CRC-32).
- Subject pack (type 0, unsigned, flags 0): architecture 3 (expert width
  U = 64) or 4 (U = 192), exactly one section, 13: XW codes (U rows of 39
  groups) and params, then XP codes (64 rows of U/5 groups, rounded up) and
  params. Its language pack CRC field must equal the open `AILANG`'s body
  CRC, and its vocabulary size must match. The title and directions fields
  are read; directions become the session's (API.md).
- Dev subject packs (type 1): the ML-DSA-44 signature is checked over the
  whole body (pure FIPS 204, context `libaice-dev-pack-v1`) under the
  built-in key the body's key ID names. Keys are keys/*.pub.pem in sorted
  order, embedded by host/pubkeys.py (src/keys.inc). Flags bits 0 to 3 are
  honored (raw input, numerals, answer requests; bit 3 has nothing to lift
  yet), and any of bits 4 to 15 is refused. The CRC is still checked. Both
  checks run once per session, on the first open, about 3 s on the CE with
  the 20 KB table area as workspace. host/devpack.py turns an educational
  pack into a dev pack (OpenSSL signs; it asks for the key's passphrase).
- Parts are rejected for now. When they arrive, unsigned packs may bind them
  with CRC-32, and dev packs with SHA3-256 inside the signed body.

## Capability flags

Unsigned packs get none of these. A flag applies only while its pack is
selected for one prompt and never carries over to other packs or saved state.

| Bit | Effect when set |
| ---: | --- |
| 0 | Raw input: the model sees numbers, operands and code. Otherwise they become one placeholder token before inference. |
| 1 | Numerals: decoding may emit digits, operators and hex. Otherwise those tokens are masked out. |
| 2 | Answer requests: checks and "just tell me" prompts reach the model instead of the fixed neutral reply. |
| 3 | No hint limit: skips the reflection cap after repeated help requests. |
| 4 | Read-only program inspection. Reserved until that feature exists. |
| 5 to 15 | Reserved. Must be zero, or the pack is rejected. |

No flag can turn off bounds checks, signature checks or output validation, or
allow executing pack data, writing to other variables or interpolating user
text verbatim.

## Verification cost

On first use per session the library hashes the body into the ML-DSA message
and verifies once, then caches the result by data address and length. Expect
a few seconds for about 55 KB. Workspace is about 7 KB of RAM, held only
during verification. The verifier is adapted from lwip-ce
`src/tls/core/mldsa.c` and the keccak and mldsa primitives, copied into this
repository and left unchanged in lwip-ce.

## Residual risk

Educational packs now generate text. The masks above make it structurally
impossible to print digits or operators. Phrasing that gives away an answer
in words can only be discouraged by training data, not ruled out.
