See [LAIP v6](SEMANTIC.md) for the semantic extension to this format.

# LAIP v5 compact subject packs

Use the v4 chain link layout below with version 5 on every link. All integers
are unsigned little endian. Offsets refer to the logical stream without links.

| Offset | Contents |
|---|---|
| 0 | Title and description, 24 and 40 bytes, NUL padded |
| 64 | Four u16 values giving vocabulary size, query count, reserved zero and unique answer count |
| 72 | 128 two-byte expansion rules for symbols 128 through 255 |
| 328 | Vocabulary entries in ID order starting at 1 |
| After vocabulary | Query records |
| After queries | Compressed answer pool |

Each vocabulary entry has a byte length (1–23), a byte weight (1–15)
and lowercase ASCII bytes. Weight is 1 plus the integer part of
log2(query count / occurrences), capped at 15. Each query starts with
a byte holding intent in the high nibble (0 default, 1 how, 2 why, 3 when,
4 where) and token count in the low nibble (1–12). A three-byte offset
relative to the answer pool follows, then one u16 ID per token.

Each reply ends with zero. Codes 1–127 are literals. Higher codes expand
to two smaller nonzero codes. The compiler merges frequent byte pairs
across answers without merging across reply boundaries. Only the selected
reply expands at runtime. The decoder reuses the v4 exponential table
and row scratch space. The first shard must include the 328-byte prefix.

# Model Pack Format (`LAIP` v4 Chained AppVar Groups)

`libaice` reads HyperNet weights and phrase/knowledge banks directly out of
Flash-archived TI-84+ CE AppVars (`ti_Open` + `ti_GetDataPtr`), chained across
as many AppVars (`1..16`, up to `~1 MiB` total) as needed to hold a pack's
training data. Packs are distributed as standard `.8xg` TI Group files (plus
optional individual `.8xv` shards).

## 1. Chain Link Header (`laip_link_hdr_t`, 24 bytes at offset 0 of every AppVar)

| Offset | Size | Type | Field | Description |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | `char[4]` | `magic` | `"LAIP"` (`0x4C 0x41 0x49 0x50`) |
| 4 | 1 | `uint8_t` | `version` | `4` |
| 5 | 1 | `uint8_t` | `kind` | `0` = Head weights AppVar (`seq_idx == 0`), `1` = Continuation part (`seq_idx >= 1`) |
| 6 | 2 | `uint16_t` | `seq_idx` | `0, 1, 2, ...` |
| 8 | 9 | `char[9]` | `next_name` | NUL-terminated AppVar name of next shard (`""` if tail of chain) |
| 17 | 4 | `uint32_t` | `next_crc32` | CRC-32 of next AppVar body, or `0` if tail |
| 21 | 2 | `uint16_t` | `part_bytes` | Logical stream payload bytes following this 24-byte header (`<= 65000`) |
| 23 | 1 | `uint8_t` | `flags` | Bit `0`: enable built-in symbolic math router (`aice_match_math`) |

Concatenating `part_bytes` slices for `seq_idx = 0, 1, ...` yields a single
contiguous little-endian byte stream. `lib/hypernet.c` resolves all Flash/RAM
pointers into `g_segs[]` and reads across segment boundaries seamlessly.

## 2. Logical Pack Stream Layout (starting at stream offset `0`)

1. **`laip_pack_hdr_t` (348 bytes):**
   - `title[24]` (`char[24]`, NUL-terminated display title)
   - `desc[40]` (`char[40]`, NUL-terminated short subtitle)
   - `d_in` (`uint16_t`, `128`), `n_cue` (`uint8_t`, `16`), `h_dim` (`uint8_t`, `24..48`)
   - `n_open`, `n_core`, `n_close` (`uint16_t` × 3)
   - `k1_mul`, `km_mul`, `k2_mul`, `m_u`, `m_o`, `m_c`, `m_z` (`uint16_t` × 7)
   - `bu` (`int32_t`)
   - `exp_lut[256]` (`uint8_t[256]`, `round(255 * exp(-i / 32))`)
2. **Flags & Quantized HyperNet Weights:**
   - `is_unk_core[n_core]` (`uint8_t`), `has_topic_core[n_core]` (`uint8_t`)
   - `W1[h_dim * d_in]` (`int8_t`), `B1[h_dim]` (`int32_t`)
   - `WM[h_dim * d_in]` (`int8_t`), `BM[h_dim]` (`int32_t`)
   - `W2[h_dim * h_dim]` (`int8_t`), `B2[h_dim]` (`int32_t`)
   - `WU[h_dim]` (`int8_t`)
   - `EO[n_open * h_dim]` (`int8_t`), `BO[n_open]` (`int32_t`)
   - `EC[n_core * h_dim]` (`int8_t`), `BC[n_core]` (`int32_t`)
   - `EZ[n_close * h_dim]` (`int8_t`), `BZ[n_close]` (`int32_t`)
   - `T01[n_open * h_dim]` (`int8_t`), `T12[n_core * h_dim]` (`int8_t`)
   - `M01[n_open * n_core]` (`int8_t`, `-128` = disallowed), `M12[n_core * n_close]` (`int8_t`)
3. **String Offset Tables & Pool:**
   - `open_offs[n_open + 1]` (`uint32_t`)
   - `core_offs[n_core + 1]` (`uint32_t`)
   - `close_offs[n_close + 1]` (`uint32_t`)
   - `string_pool`: concatenated ASCII strings (lengths `offs[i+1] - offs[i]`)

## 3. Building Custom Packs

Use [`training/converter.py`](training/converter.py) to convert any Q&A `.jsonl`,
`.json`, `.csv`/`.tsv`, `.md`/`.txt`, `.parquet`, or `phrase_bank.json` dataset
into ready-to-transfer `.8xv` shards and/or a `.8xg` pack group (`--format both|8xg|8xv`):

```sh
python3 training/converter.py --input my_notes.jsonl --name MYPACK \
    --title "My Notes" --desc "Custom study flashcards" --out training/out
```
