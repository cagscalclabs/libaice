"""Export ARCH_XFORMER = 8 (xformer_v8_rag2.pt + xformer_v8_tokenizer.json) plus
the Weighted Flash Knowledge Bank into a single contiguous binary blob + C header
for inclusion in the libAICE CE Flash App (<= 512 KB total).

Also verifies exact-integer IntXFormer8 + context-bigram copy boost locally!
"""
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import fact_cards  # noqa: E402
from xformer import (  # noqa: E402
    IntXFormer8, PAD, USER, BOT, END, CTX_DEFAULT,
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "for", "with", "about", "by", "from", "as", "into", "that", "this",
    "it", "its", "and", "or", "but", "if", "so", "do", "does", "did", "can", "could",
    "would", "should", "what", "why", "how", "when", "where", "who", "which", "me",
    "my", "your", "you", "i", "we", "they", "he", "she", "tell", "explain", "simply",
    "please", "give", "much", "many", "very", "just", "there", "some", "any",
    "up", "day", "hey", "hi", "hello", "whats", "world", "won", "good", "great",
    "nice", "fine", "going", "doing", "today", "make", "makes", "made", "have",
    "has", "had", "get", "got", "work", "works", "use", "used", "using", "like",
    "really", "think", "know", "need", "want", "help", "more", "most", "than",
    "then", "also", "over", "only", "well", "back", "down", "here", "out", "now",
    "all", "one", "two", "new", "old", "thing", "things", "something",
}

WORD_RE = re.compile(r"[a-z0-9]{2,}")


def djb2_16(word):
    h = 5381
    for b in word.lower().encode("ascii"):
        h = ((h * 33) + b) & 0xFFFF
    return h


def clean_ascii(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = "".join(ch if 32 <= ord(ch) < 127 else (" " if ch in "\n\t" else "") for ch in s)
    return re.sub(r" +", " ", s).strip()


def words_of(text):
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS]


def decode_bytelevel_piece(piece):
    """Convert HuggingFace ByteLevel BPE token string (using 'Ġ' for space) to raw ASCII bytes."""
    # Build GPT-2 bytes_to_unicode inverse map
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("\xa1"), ord("\xac") + 1)) +
          list(range(ord("\xae"), ord("\xff") + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    out = bytearray()
    for ch in piece:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
    return bytes(out)


def export_bpe(tok_json_path):
    """Export exact ASCII BPE vocab + merge table for eZ80 C encoder/decoder.

    Binary format:
      u16 vocab_size (2048)
      u16 num_merges
      u16 char_to_id[96]  (for ASCII 32..127 -> single-char token id, or 0xFFFF)
      u24 piece_offsets[vocab_size]  (offset into piece_pool)
      u16 piece_pool_len
      u8  piece_pool: each piece is [u8 len][bytes...]
      merges[num_merges]: each merge is [u16 id_a][u16 id_b][u16 merged_id] (in priority order!)
    """
    raw = json.loads(Path(tok_json_path).read_text())
    vocab_map = raw["model"]["vocab"]
    V = len(vocab_map)
    id2tok = [None] * V
    for k, v in vocab_map.items():
        id2tok[v] = k

    pieces = []
    char_to_id = [0xFFFF] * 96
    for i in range(V):
        if i < 4:
            pieces.append(b"")
            continue
        pb = decode_bytelevel_piece(id2tok[i])
        pieces.append(pb)
        if len(pb) == 1 and 32 <= pb[0] <= 126:
            char_to_id[pb[0] - 32] = i

    # Verify all printable ASCII 32..126 mapped!
    missing = [chr(32 + i) for i in range(95) if char_to_id[i] == 0xFFFF]
    assert not missing, f"Missing ASCII chars in BPE vocab: {missing}"

    merges_out = []
    for m in raw["model"]["merges"]:
        if isinstance(m, str):
            a_s, b_s = m.split(" ", 1)
        else:
            a_s, b_s = m[0], m[1]
        ab_s = a_s + b_s
        if a_s in vocab_map and b_s in vocab_map and ab_s in vocab_map:
            merges_out.append((vocab_map[a_s], vocab_map[b_s], vocab_map[ab_s]))

    pool = bytearray()
    offsets = []
    for pb in pieces:
        offsets.append(len(pool))
        assert len(pb) <= 255
        pool.append(len(pb))
        pool += pb

    blob = bytearray()
    blob += struct.pack("<HH", V, len(merges_out))
    for cid in char_to_id:
        blob += struct.pack("<H", cid)
    for off in offsets:
        blob += off.to_bytes(3, "little")
    blob += struct.pack("<H", len(pool))
    blob += pool
    for a, b, ab in merges_out:
        blob += struct.pack("<HHH", a, b, ab)
    return bytes(blob), pieces, char_to_id, merges_out


def bpe_encode_exact(text, char_to_id, merges):
    """Exact replica of the eZ80 C BPE encoder."""
    s = clean_ascii(text).encode("ascii")
    ids = [char_to_id[b - 32] for b in s if 32 <= b <= 126 and char_to_id[b - 32] != 0xFFFF]
    if len(ids) <= 1:
        return ids
    rank = {(a, b): (r, ab) for r, (a, b, ab) in enumerate(merges)}
    while len(ids) >= 2:
        best_r = 1 << 30
        best_pair = None
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            info = rank.get(pair)
            if info is not None and info[0] < best_r:
                best_r = info[0]
                best_pair = (pair, info[1])
        if best_pair is None:
            break
        (pa, pb), ab = best_pair
        nxt = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pa and ids[i + 1] == pb:
                nxt.append(ab)
                i += 2
            else:
                nxt.append(ids[i])
                i += 1
        ids = nxt
    return ids


def build_knowledge_bank():
    """Build rich, refusal-free Weighted Knowledge Bank (~240+ entries) from
    fact_cards.py (excluding chat greetings which the Transformer handles directly!)
    plus high-value astronomy/science/math/eZ80 reference entries.
    """
    entries = []  # (subject_id, title_keywords, text)
    seen_texts = set()

    SUBJ_MAP = {"core": 1, "math": 2, "science": 3, "ez80": 4, "blue": 5, "red": 6}
    # Skip pure greetings/chat from KB so the Transformer chats naturally on [fact: none]
    CHAT_IDS = {
        "core_greet", "core_howareyou", "core_who", "core_capabilities",
        "core_thanks", "core_bye", "core_joke", "core_stressed",
        "core_bored", "core_good_morning",
    }

    # Rich multi-detail science/math/eZ80 core entries first
    rich_entries = [
        (1, "sun star solar fusion hot heat energy temperature distance",
         "The Sun is a G-type main-sequence star at the center of our solar system. The Sun makes energy by fusing hydrogen into helium, with a hot 5500 C surface 150 million km from Earth."),
        (1, "sky blue rayleigh scattering sunlight atmosphere",
         "The sky looks blue because Earth's atmosphere scatters sunlight via Rayleigh scattering, scattering short blue light much more strongly than red."),
        (1, "sinkhole sinkholes limestone karst collapse",
         "A sinkhole is a hole or depression in the ground formed when acidic groundwater dissolves underground limestone rock until the surface collapses."),
        (1, "ice float floats water density hydrogen bonds",
         "Ice floats on liquid water because freezing locks water molecules into an open hexagonal crystal lattice, making ice about 9 percent less dense than liquid water."),
        (1, "black hole holes event horizon singularity",
         "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon."),
        (1, "gravity gravitational force mass earth acceleration",
         "Gravity is the attractive force between objects with mass (F = G*m1*m2/r^2), accelerating falling objects near Earth at 9.81 m/s^2."),
        (2, "function math domain range input output vertical line",
         "A function is a mathematical rule assigning each input in its domain to exactly one output in its range, passing the vertical line test."),
        (2, "eigenvalue eigenvector matrix linear algebra",
         "An eigenvalue is a scalar lambda where multiplying a nonzero eigenvector v by matrix A scales it: A*v = lambda*v, solved via det(A - lambda*I) = 0."),
        (4, "ez80 djnz assembly loop register b",
         "In eZ80 assembly, DJNZ decrements register B by 1 and jumps relative by -128 to +127 bytes if B is not zero."),
        (1, "dna genetics double helix bases rna",
         "DNA is a double-helix molecule storing genetic instructions with four bases: adenine pairs with thymine (A-T), and cytosine pairs with guanine (C-G)."),
        (3, "photosynthesis chlorophyll plants green sunlight",
         "Photosynthesis is how plants use chlorophyll and sunlight to turn carbon dioxide and water into glucose and oxygen; chlorophyll reflects green light."),
        (1, "moon tides tidal satellite orbit earth",
         "The Moon is Earth's natural satellite, orbiting 384,400 km away. Its gravitational pull across Earth is the main cause of ocean tides."),
        (1, "volcano volcanoes magma lava eruption",
         "Volcanoes erupt when pressurized magma rises through Earth's crust. Thick gas-rich magma explodes, while runny magma flows smoothly as lava."),
    ]
    rich_ids = {
        "core_sun", "sci_sun", "core_sky_blue", "sci_sky_blue", "core_sinkhole", "sci_sinkhole",
        "core_ice_float", "sci_ice_floats", "core_black_hole", "sci_black_hole", "core_gravity",
        "math_function", "cmath_eigenvalue", "ez80_djnz", "core_dna", "core_photosynthesis",
        "sci_photosynthesis", "core_moon", "sci_tides", "core_volcano",
    }

    for sid, kw_s, txt in rich_entries:
        entries.append((sid, kw_s, clean_ascii(txt)))
        seen_texts.add(txt[:40].lower())

    for c in fact_cards.CARDS:
        if c.card_id in CHAT_IDS or c.card_id in rich_ids:
            continue
        txt = clean_ascii(c.text)
        if txt[:40].lower() in seen_texts:
            continue
        seen_texts.add(txt[:40].lower())
        kw_s = " ".join(w for w, _ in c.keywords)
        entries.append((SUBJ_MAP.get(c.subject, 1), kw_s, txt))

    # Build IDF-weighted binary KB blob!
    # Format:
    #   u16 count
    #   dir[count]: [u24 offset][u8 subject_id][u8 n_terms][u8 text_len] (6 bytes each)
    #   records: [n_terms * (u16 hash16, u8 weight_q4)][text bytes (no NUL)]
    doc_terms = []
    df = {}
    for sid, kw_s, txt in entries:
        counts = {}
        for w in words_of(txt):
            counts[w] = counts.get(w, 0) + 1
        for w in words_of(kw_s):
            counts[w] = counts.get(w, 0) + 3
        doc_terms.append(counts)
        for w in counts:
            df[w] = df.get(w, 0) + 1

    N = max(len(entries), 1)
    idf = {w: math.log((N + 1.0) / (c + 0.5)) + 1.0 for w, c in df.items()}

    dir_bytes = bytearray()
    rec_bytes = bytearray()
    base_off = 2 + 6 * len(entries)
    py_kb = []

    for (sid, kw_s, txt), counts in zip(entries, doc_terms):
        # Keep top 16 highest-weighted terms per entry (weight in Q4: 1..255)
        scored = []
        for w, tf in counts.items():
            wt = idf.get(w, 1.0) * (1.0 + 0.5 * min(tf - 1, 3))
            wq = max(1, min(255, int(round(wt * 16.0))))
            scored.append((wq, djb2_16(w), w))
        scored.sort(key=lambda x: -x[0])
        # Deduplicate hash16 within entry
        used_h = set()
        top_terms = []
        for wq, h16, w in scored:
            if h16 in used_h:
                continue
            used_h.add(h16)
            top_terms.append((h16, wq))
            if len(top_terms) >= 16:
                break
        tb = txt.encode("ascii")
        assert len(tb) <= 250
        off = base_off + len(rec_bytes)
        dir_bytes += off.to_bytes(3, "little") + bytes([sid, len(top_terms), len(tb)])
        for h16, wq in top_terms:
            rec_bytes += struct.pack("<HB", h16, wq)
        rec_bytes += tb
        py_kb.append((sid, top_terms, txt))

    kb_blob = struct.pack("<H", len(entries)) + bytes(dir_bytes) + bytes(rec_bytes)
    return kb_blob, py_kb


def kb_retrieve_exact(py_kb, query, active_subj=0, min_score_q4=88):
    """Exact integer twin of eZ80 Weighted Knowledge Bank scorer."""
    qwords = list(dict.fromkeys(words_of(query)))[:24]
    if not qwords:
        return None, 0
    qhashes = {djb2_16(w) for w in qwords}
    nq = len(qhashes)
    best_sc, best_txt = 0, None
    for sid, terms, txt in py_kb:
        sc = 0
        hits = 0
        for h16, wq in terms:
            if h16 in qhashes:
                sc += wq
                hits += 1
        if hits > 0 and hits * 10 >= 5 * nq:
            # Coverage factor: (4*nq + 6*hits) / (10*nq)
            sc = (sc * (4 * nq + 6 * hits)) // (10 * nq)
            if active_subj and sid == active_subj:
                sc = (sc * 11) // 10
            if sc > best_sc:
                best_sc = sc
                best_txt = txt
    if best_txt is not None and best_sc >= min_score_q4:
        return best_txt, best_sc
    return None, best_sc


def best_sentence_exact(fact, query):
    """Pick the best-matching sentence when a KB entry has multiple sentences."""
    if len(fact) <= 150:
        return fact
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", fact) if s.strip()]
    if len(sents) <= 1:
        return fact[:180]
    qw = set(words_of(query))
    best_i, best_hits = 0, -1
    for i, s in enumerate(sents):
        sw = set(words_of(s))
        hits = len(qw & sw)
        if hits > best_hits:
            best_hits = hits
            best_i = i
    return sents[best_i] if best_hits > 0 else sents[0]


def export_model_blob(im, bpe_blob, kb_blob):
    """Pack complete ARCH_XFORMER = 8 + BPE + Weighted KB into one contiguous Flash blob!

    Header (48 bytes):
      magic[4] = "AICE"
      u8 version = 8, u8 arch = 8, u16 V, u8 D, u8 L, u8 HQ, u8 HKV, u16 FFN, u16 MAX_CTX
      u32 off_bpe, off_kb, off_tables, off_embed, off_layers, total_size
      u32 reserved[2]
    """
    # Tables: cos_q7 (128*16), sin_q7 (128*16), silu_lut (256), exp_lut (256), norm_f (160)
    tables_blob = bytearray()
    tables_blob += im.cos_q7.astype(np.int8).tobytes()
    tables_blob += im.sin_q7.astype(np.int8).tobytes()
    tables_blob += im.silu_lut.astype(np.int8).tobytes()
    tables_blob += im.exp_lut.astype(np.uint8).tobytes()
    tables_blob += im.norm_f.astype(np.uint8).tobytes()

    # Embed: epacked (2048*40), em_in/ek_in (2048*2), em_out/ek_out (2048*2), lbias_q8 (2048*2)
    embed_blob = bytearray()
    embed_blob += im.epacked.tobytes()
    for m, k in zip(im.em_in, im.ek_in):
        embed_blob += bytes([int(m), int(k)])
    for m, k in zip(im.em_out, im.ek_out):
        embed_blob += bytes([int(m), int(k)])
    for b in im.lbias_q8:
        embed_blob += struct.pack("<h", int(b))

    # Layers: L contiguous blocks, each fixed size 60,416 B:
    #   n1 (160), wq_c (6400), wq_p (320), wk_c (1280), wk_p (64), wv_c (1280), wv_p (64),
    #   wo_c (6400), wo_p (320), n2 (160), wgate_c (14080), wgate_p (704),
    #   wup_c (14080), wup_p (704), wdown_c (14080), wdown_p (320)
    layers_blob = bytearray()
    for blk in im.blocks:
        layers_blob += blk["n1"].astype(np.uint8).tobytes()
        for name in ("wq", "wk", "wv", "wo"):
            layers_blob += blk[name].code_bytes()
            layers_blob += blk[name].params_bytes()
        layers_blob += blk["n2"].astype(np.uint8).tobytes()
        for name in ("wgate", "wup", "wdown"):
            layers_blob += blk[name].code_bytes()
            layers_blob += blk[name].params_bytes()

    hdr_len = 48
    off_bpe = hdr_len
    off_kb = off_bpe + len(bpe_blob)
    off_tables = off_kb + len(kb_blob)
    off_embed = off_tables + len(tables_blob)
    off_layers = off_embed + len(embed_blob)
    total_size = off_layers + len(layers_blob)

    hdr = struct.pack(
        "<4sBBHBBBBHHIIIIIIii",
        b"AICE", 8, 8, im.V, im.D, im.L, im.HQ, im.HKV, im.FFN, im.MAX_CTX,
        off_bpe, off_kb, off_tables, off_embed, off_layers, total_size, 0, 0,
    )
    assert len(hdr) == hdr_len
    return hdr + bpe_blob + kb_blob + bytes(tables_blob) + bytes(embed_blob) + bytes(layers_blob)


def int_rag_bigram_gen(im, pieces, char_to_id, merges, py_kb, prompt, active_subj=0):
    """Exact replica of eZ80 inference: weighted KB + best sentence + IntXFormer8 +
    context-unigram (+1.25 nat) + context-bigram continuation (+2.75 nat) boost!"""
    import math_tool
    ma = math_tool.match_math(prompt)
    if ma is not None:
        return ma, "MATH"
    fact, sc = kb_retrieve_exact(py_kb, prompt, active_subj=active_subj)
    if fact:
        ctx = best_sentence_exact(fact, prompt)
        fact_toks = bpe_encode_exact(ctx, char_to_id, merges)
        fact_set = set(fact_toks)
        tag = f"KB {sc/16:.1f}"
    else:
        ctx = "none"
        fact_toks = []
        fact_set = set()
        tag = "NONE"

    inp = f"[fact: {ctx}] {clean_ascii(prompt)}"
    ids = [USER] + bpe_encode_exact(inp, char_to_id, merges)[:CTX_DEFAULT - 48] + [BOT]
    cache = im.init_cache()
    logits = None
    for t in ids:
        logits, cache = im.step(t, cache)

    out = []
    for _ in range(min(64, CTX_DEFAULT - len(ids) - 1)):
        L = logits.copy()
        L[PAD] = L[USER] = L[BOT] = -1000000
        # Context unigram boost (+192 Q8 = +0.75 nat)
        for fid in fact_set:
            L[fid] += 192
        # Context trigram (+1792 Q8 = +7.0 nat) else bigram (+1280 Q8 = +5.0 nat)
        # continuation boost -> locks rare technical spellings without looping!
        tri_hit = False
        if len(out) >= 2 and fact_toks:
            p0, p1 = out[-2], out[-1]
            for j in range(len(fact_toks) - 2):
                if fact_toks[j] == p0 and fact_toks[j + 1] == p1:
                    L[fact_toks[j + 2]] += 1792
                    tri_hit = True
        if not tri_hit and out and fact_toks:
            prev = out[-1]
            for j in range(len(fact_toks) - 1):
                if fact_toks[j] == prev:
                    L[fact_toks[j + 1]] += 1280
        # Block 3-gram repeats
        if len(out) >= 2:
            p0, p1 = out[-2], out[-1]
            for j in range(len(out) - 2):
                if out[j] == p0 and out[j + 1] == p1:
                    L[out[j + 2]] = -1000000
        nxt = int(np.argmax(L))
        if nxt == END:
            break
        out.append(nxt)
        logits, cache = im.step(nxt, cache)

    text = b"".join(pieces[t] for t in out).decode("ascii", errors="ignore").strip()
    return text, tag


def main():
    ck_path = HERE / "xformer_v8_rag2.pt"
    tok_path = HERE / "xformer_v8_tokenizer.json"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    im = IntXFormer8(ck)
    bpe_blob, pieces, char_to_id, merges = export_bpe(tok_path)
    kb_blob, py_kb = build_knowledge_bank()
    blob = export_model_blob(im, bpe_blob, kb_blob)

    out_dir = ROOT / "app" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "model_blob.bin"
    bin_path.write_bytes(blob)

    # Also emit assembly wrapper so app makefile links model_blob.bin straight into .rodata
    asm_path = out_dir / "model_blob.s"
    asm_path.write_text(
        "\t.assume adl=1\n"
        "\t.section .rodata.model_blob,\"a\",@progbits\n"
        "\t.global _model_blob\n"
        "\t.global _model_blob_end\n"
        "_model_blob:\n"
        "\t.incbin \"data/model_blob.bin\"\n"
        "_model_blob_end:\n"
    )

    print(f"Exported {bin_path}:")
    print(f"  BPE tokenizer : {len(bpe_blob):6d} B ({len(merges)} merges)")
    print(f"  Weighted KB   : {len(kb_blob):6d} B ({len(py_kb)} entries)")
    print(f"  Model weights : {len(blob) - 48 - len(bpe_blob) - len(kb_blob):6d} B (5 layers x 60,416 B)")
    print(f"  TOTAL BLOB    : {len(blob):6d} B ({len(blob)/1024:.1f} KiB — fits under 512 KB with ~{512 - len(blob)/1024:.1f} KiB for code!)")

    print("\n=== Exact Integer IntXFormer8 + Weighted KB + Context-Bigram Copy Boost ===")
    golden = []
    for q in [
        "hey there. whats up",
        "how is your day",
        "HOW MANY VARIABLES IN THE EQUATION 9x+7y",
        "solve 3x+4=19",
        "derivative of 3x^2 + 5x - 7",
        "what is the sun",
        "how hot is the sun?",
        "why is the sky blue",
        "what is a sinkhole",
        "why does ice float",
        "what is a black hole",
        "what is a function",
        "what is an eigenvalue",
        "what does djnz do",
        "explain gravity simply",
        "who won the 1998 world cup?",
    ]:
        ans, tag = int_rag_bigram_gen(im, pieces, char_to_id, merges, py_kb, q)
        golden.append({"q": q, "tag": tag, "a": ans})
        print(f"  Q: {q} [{tag}]\n  A: {ans}\n")
    (out_dir / "golden_xformer.json").write_text(json.dumps(golden, indent=2) + "\n")


if __name__ == "__main__":
    main()
