"""TI archive encoding, dataset loading and subject index utilities."""
from collections import Counter
import csv
import gzip
import json
import lzma
import math
from pathlib import Path
import re
import struct
import unicodedata
import zlib

LINK_HDR_STRUCT = struct.Struct("<4sBBH9sIHB")  # 24 bytes
def valid_var_name(name: str) -> str:
    n = name.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{0,7}", n):
        raise ValueError(f"Invalid TI AppVar name {name!r}: must be 1-8 A-Z/0-9 starting with A-Z")
    return n


def shard_name(head: str, seq_idx: int) -> str:
    if seq_idx == 0:
        return head
    suffix = str(seq_idx)
    stem = head[: 8 - len(suffix)]
    return f"{stem}{suffix}"


def djb2_bytes(b: bytes) -> int:
    h = 5381
    for ch in b:
        h = ((h * 33) + ch) & 0xFFFFFFFF
    return h


def _extract_obj_pairs(obj: dict, pairs: list):
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = obj["messages"]
        for i in range(len(msgs) - 1):
            if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                q = str(msgs[i].get("content", "")).strip()
                a = str(msgs[i + 1].get("content", "")).strip()
                if q and a:
                    pairs.append((q, a))
        return
    if "conversations" in obj and isinstance(obj["conversations"], list):
        convs = obj["conversations"]
        for i in range(len(convs) - 1):
            r0 = str(convs[i].get("from") or convs[i].get("role") or "").lower()
            r1 = str(convs[i + 1].get("from") or convs[i + 1].get("role") or "").lower()
            if r0 in ("human", "user") and r1 in ("gpt", "assistant", "bot"):
                q = str(convs[i].get("value") or convs[i].get("content") or "").strip()
                a = str(convs[i + 1].get("value") or convs[i + 1].get("content") or "").strip()
                if q and a:
                    pairs.append((q, a))
        return
    if "value" in obj and isinstance(obj["value"], list) and len(obj["value"]) >= 2:
        vals = obj["value"]
        for i in range(0, len(vals) - 1, 2):
            q, a = str(vals[i]).strip(), str(vals[i + 1]).strip()
            if q and a:
                pairs.append((q, a))
        return

    norm = {str(k).strip().lower(): v for k, v in obj.items()}
    q = str(
        norm.get("prompt") or norm.get("question") or norm.get("q")
        or norm.get("instruction") or norm.get("input") or norm.get("front")
        or norm.get("term") or norm.get("query") or ""
    ).strip()
    inp = str(norm.get("input") or "").strip()
    if norm.get("instruction") and inp and q != inp:
        q = f"{q} {inp}".strip()
    a = str(
        norm.get("response") or norm.get("answer") or norm.get("a")
        or norm.get("output") or norm.get("back") or norm.get("definition")
        or norm.get("completion") or norm.get("target") or norm.get("text") or ""
    ).strip()
    if q and a:
        pairs.append((q, a))
        aliases = norm.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError("aliases must be a list of questions")
        pairs.extend((alias, a) for alias in aliases)


def _open_text(path: Path):
    s = path.name.lower()
    if s.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if s.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace", newline="")


def read_pairs(path: Path):
    """Load JSONL/JSON/CSV/TSV/Markdown/Text/Parquet Q&A into a phrase_bank + training rows."""
    pairs = []
    name_low = path.name.lower()
    suf = path.suffix.lower()
    if suf in (".xz", ".gz"):
        suf = Path(path.stem).suffix.lower()

    if suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with _open_text(path) as f:
            sample = f.read(2048)
            f.seek(0)
            has_hdr = csv.Sniffer().has_header(sample) if sample.strip() else False
            if has_hdr:
                for row in csv.DictReader(f, delimiter=delim):
                    _extract_obj_pairs(row, pairs)
            else:
                for row in csv.reader(f, delimiter=delim):
                    if len(row) >= 2 and row[0].strip() and row[1].strip():
                        pairs.append((row[0].strip(), row[1].strip()))
    elif suf == ".json":
        data = json.loads(_open_text(path).read())
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict):
                    _extract_obj_pairs(obj, pairs)
        elif isinstance(data, dict):
            seq = None
            for k in ("data", "pairs", "items", "examples", "rows"):
                if isinstance(data.get(k), list):
                    seq = data[k]
                    break
            if seq is not None:
                for obj in seq:
                    if isinstance(obj, dict):
                        _extract_obj_pairs(obj, pairs)
            else:
                for k, v in data.items():
                    if isinstance(v, str) and k.strip() and v.strip():
                        pairs.append((k.strip(), v.strip()))
    elif suf in (".md", ".txt"):
        lines = _open_text(path).read().splitlines()
        cur_q, cur_a = None, []
        for raw_ln in lines:
            ln = raw_ln.strip()
            if ln.startswith("Q:") or ln.startswith("q:"):
                if cur_q and cur_a:
                    pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = ln[2:].strip(), []
            elif (ln.startswith("A:") or ln.startswith("a:")) and cur_q is not None:
                cur_a.append(ln[2:].strip())
            elif re.match(r"^#{1,4}\s+", ln):
                if cur_q and cur_a:
                    pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = re.sub(r"^#{1,4}\s+", "", ln).strip(), []
            elif cur_q is not None and ln:
                cur_a.append(ln)
            elif not ln and cur_q and cur_a:
                pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = None, []
            elif "::" in ln:
                q, a = ln.split("::", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
            elif "=>" in ln:
                q, a = ln.split("=>", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
            elif "\t" in ln:
                q, a = ln.split("\t", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
        if cur_q and cur_a:
            pairs.append((cur_q, " ".join(cur_a)))
    elif suf == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            for rec in df.to_dict(orient="records"):
                _extract_obj_pairs(rec, pairs)
        except ImportError:
            try:
                import pyarrow.parquet as pq
                for rec in pq.read_table(path).to_pylist():
                    _extract_obj_pairs(rec, pairs)
            except ImportError as exc:
                raise RuntimeError("Parquet input requires 'pyarrow' or 'pandas'") from exc
    else:
        with _open_text(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    _extract_obj_pairs(obj, pairs)

    if not pairs:
        raise ValueError(f"No valid Q&A pairs found in {path}")

    return pairs


# Keep normalization in sync with src/lib/knowledge.h.
QA_STOP = set("""a an the is are was were be do does did can could would should will
about of in on to for with tell me explain define give what how why who where when
which and or it this that please i hi hello hey yo sup hiya greetings""".split())
ASCII_MAP = str.maketrans(dict(zip("°±·½×̄ΣΩαδεθλμπσ⁻→√∞∩∪∫≅≈≠≤≥",
    "deg +/- * 1/2 * - sum ohm alpha delta epsilon theta lambda mu pi sigma - -> sqrt infinity intersect union integral ~= ~= != <= >=".split())))


def qa_ascii(text):
    return unicodedata.normalize("NFKD", " ".join(text.split()).translate(ASCII_MAP)).encode("ascii", "replace")


def canonical_question(question):
    words = qa_ascii(question).lower().rstrip(b"?.!").split()
    return b" ".join(w for w in words if w not in (b"the", b"an", b"a"))


def qa_key(question):
    words = re.findall(r"[a-z0-9]+|[+*/^=<>|\-]", qa_ascii(question).decode().lower())
    intent = next(({"how": 1, "why": 2, "when": 3, "where": 4}[w]
                   for w in words if w in ("how", "why", "when", "where")), 0)
    return intent, tuple(w[:23] for w in words if w not in QA_STOP)[:12]


def compress_answers(answers):
    # Each merge references earlier symbols only. A zero terminates each reply.
    pairs = bytearray(256)
    for symbol in range(128, 256):
        counts = Counter((a, b) for text in answers for a, b in zip(text, text[1:]))
        if not counts:
            break
        pair, count = counts.most_common(1)[0]
        if count < 3:
            break
        pairs[2 * (symbol - 128):2 * (symbol - 127)] = bytes(pair)
        answers = [text.replace(bytes(pair), bytes([symbol])) for text in answers]
    return pairs, answers


def compile_qa(pairs, title, desc, max_cores=65535, *, model=None):
    answers, rows, seen = {}, {}, set()
    for question, answer in pairs:
        text = qa_ascii(answer)
        if not text or len(text) > 383 or b"\0" in text:
            raise ValueError(f"Expected a 1..383 byte answer for {question!r}")
        key = qa_key(question)
        if not key[1]:
            raise ValueError(f"No searchable words in {question!r}")
        # Repeated source questions prefer the first (curated) reply.
        canonical = canonical_question(question)
        if canonical in seen:
            continue
        seen.add(canonical)
        cid = answers.setdefault(text, len(answers))
        rows[key, cid] = None
    if not answers or len(answers) > min(max_cores, 65535) or len(rows) > 65535:
        raise ValueError("Check answer and query counts against pack limits")
    freq = Counter(w for (_, terms), _ in rows for w in terms)
    vocab = {w: i for i, w in enumerate(sorted(freq), 1)}
    if len(vocab) > 65535:
        raise ValueError("Too many distinct terms")
    # Preserve v4 display metadata and n_core offset for pack discovery.
    header = struct.pack("<24s40sHHHH", qa_ascii(title)[:23], qa_ascii(desc)[:39],
                         len(vocab), len(rows), 0, len(answers))
    texts = list(answers)
    if model is not None:
        model.fit(pairs, answers, texts)
    table, compressed = compress_answers(texts)
    pool, offsets = bytearray(), []
    for text in compressed:
        offsets.append(len(pool).to_bytes(3, "little"))
        pool.extend(text + b"\0")
    index = bytearray()
    for w in vocab:
        weight = min(15, 1 + int(math.log2(len(rows) / freq[w])))
        index.extend(bytes([len(w), weight]) + w.encode())
    for (intent, terms), cid in rows:
        index.append(intent << 4 | len(terms))
        index.extend(offsets[cid])
        for w in terms:
            index.extend(vocab[w].to_bytes(2, "little"))
    stream = header + table + index + pool
    if model is not None:
        stream += model.encode(offsets) + struct.pack("<I", len(stream))
    return stream, len(answers)


def build_var_entry(name: str, payload: bytes, archived: bool = True) -> bytes:
    name_b = name.encode("ascii").ljust(8, b"\0")
    flag = 0x80 if archived else 0x00
    sz = len(payload) + 2
    return struct.pack("<HHB8sBBHH", 13, sz, 0x15, name_b, 0, flag, sz, len(payload)) + payload


def wrap_ti8x(entries: list[bytes], comment: str = "libaice LAIPv4 pack") -> bytes:
    body = b"".join(entries)
    hdr = b"**TI83F*\x1a\x0a\x00" + comment.encode("ascii", errors="replace")[:42].ljust(42, b"\0")
    chk = sum(body) & 0xFFFF
    return hdr + struct.pack("<H", len(body) & 0xFFFF) + body + struct.pack("<H", chk)


def pack_chain(stream: bytes, head_name: str, out_dir: Path,
                     enable_math: bool = False, max_part_bytes: int = 64000,
                     also_shards: bool = True, emit_8xg: bool = True, version: int = 4) -> tuple[Path | None, list[Path]]:
    head_name = valid_var_name(head_name)
    if max_part_bytes < 512 or max_part_bytes > 65000:
        raise ValueError("max_part_bytes must be in 512..65000")

    slices = [stream[i:i + max_part_bytes] for i in range(0, len(stream), max_part_bytes)]
    if not slices:
        slices = [b""]
    if len(slices) > 16:
        raise ValueError(f"Chain needs {len(slices)} AppVars (runtime LAIP_MAX_CHAIN=16, max ~1 MiB)")

    names = [shard_name(head_name, i) for i in range(len(slices))]
    if len(set(names)) != len(names):
        raise ValueError("Shard names collide. Choose a shorter head name.")
    raw_vars = [b""] * len(slices)

    # Build tail -> head so next_crc32 is exact
    next_name = ""
    next_crc = 0
    for i in range(len(slices) - 1, -1, -1):
        kind = 0 if i == 0 else 1
        flags = 1 if (i == 0 and enable_math) else 0
        lh = LINK_HDR_STRUCT.pack(
            b"LAIP", version, kind, i,
            next_name.encode("ascii").ljust(9, b"\0"),
            next_crc, len(slices[i]), flags,
        )
        raw = lh + slices[i]
        raw_vars[i] = raw
        next_name = names[i]
        next_crc = zlib.crc32(raw) & 0xFFFFFFFF

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [build_var_entry(names[i], raw_vars[i], archived=True) for i in range(len(slices))]
    xg_path = None
    # TI group data length is a uint16. Never wrap it for large chains.
    if emit_8xg and sum(map(len, entries)) > 65535:
        print(f"{head_name}: exceeds TI group limit, transfer all individual shards")
        emit_8xg, also_shards = False, True
    if emit_8xg:
        xg_path = out_dir / f"{head_name}.8xg"
        xg_path.write_bytes(wrap_ti8x(entries, comment=f"libaice pack {head_name}"))

    xv_paths = []
    if also_shards:
        sdir = out_dir if len(names) == 1 and not emit_8xg else (out_dir / "shards" / head_name)
        sdir.mkdir(parents=True, exist_ok=True)
        for i, nm in enumerate(names):
            xp = sdir / f"{nm}.8xv"
            xp.write_bytes(wrap_ti8x([entries[i]], comment=f"libaice shard {nm}"))
            xv_paths.append(xp)

    return xg_path, xv_paths


# Compatibility for existing scripts and notebooks.
pack_laip4_chain = pack_chain
