# Model pack format, version 3 (draft)

Status: design agreed in direction, not implemented. Replaces the fixed
16-byte LAIP version 2 header. All integers little-endian. One AppVar per
pack, at most 65,500 bytes in total.

## Prefix (never signed)

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 4 | Magic `LAIP` |
| 4 | 1 | Format version, 3 |
| 5 | 1 | Pack type: 0 educational, 1 dev. Anything else is invalid. |
| 6 | 2420 | Dev only: ML-DSA-44 signature (FIPS 204, pure, context string `libaice-dev-pack-v1`) |

The body starts at 6 for educational packs and at 2426 for dev packs. The
signature covers the whole body, from its first byte to the end of the file.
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
| 6 | Dimensions: vocabulary size (2), embedding width (1), hidden width (1), layers (1), maximum reply tokens (1) |
| 1 | Section count s, at most 8 |
| 7s | Sections: type (1), offset from body start (3), length (3) |
| rest | Section data: vocabulary, embeddings, recurrent weights, output head, per-row scales |
| 4 | CRC-32 (IEEE) over the body up to this field. Catches damage only and grants nothing. |

Before using any byte the library checks that every length and offset stays
inside the body, with no overlap and no 24-bit wrap, and that each section's
length is exactly what the dimensions require. A pack whose dimensions need
more scratch RAM than the library has is rejected, never truncated. Pack
bytes are data and are never executed.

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
