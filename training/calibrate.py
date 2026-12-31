"""Decode the calibrated baseline used by v7 training and replay."""
from pathlib import Path
import re
import struct
import zlib
import converter as conv

ROOT = Path(__file__).resolve().parent


def unpack(archive):
    """Read TI groups as well as standalone shards. Check every chain link."""
    entries = {}
    for path in archive.namelist():
        if not path.startswith("packs/") or not path.endswith((".8xg", ".8xv")):
            continue
        data = archive.read(path)
        body = data[55:-2]
        if len(body) != int.from_bytes(data[53:55], "little") or sum(body)%65536 != int.from_bytes(data[-2:], "little"):
            raise ValueError(path)
        while body:
            length = int.from_bytes(body[2:4], "little")+17
            name = body[5:13].rstrip(b"\0").decode()
            if name in entries or length > len(body) or length < 43:
                raise ValueError(name)
            entries[name] = body[19:length]
            body = body[length:]
    for source in sorted((ROOT/"data/subfields").glob("*.jsonl")):
        key = source.stem
        stream = bytearray()
        seq, prev = 0, None
        while key:
            raw = entries.pop(key)
            magic, ver, kind, i, nxt, crc, length, flags = conv.LINK_HDR_STRUCT.unpack(raw[:24])
            if (magic,ver,kind,i,length) != (b"LAIP",6,int(seq>0),seq,len(raw)-24):
                raise ValueError(key)
            if prev is not None and zlib.crc32(raw) != prev:
                raise ValueError("Broken chain at "+key)
            if not seq:
                math_enabled = bool(flags & 1)
            prev, key = crc, nxt.rstrip(b"\0").decode()
            stream.extend(raw[24:])
            seq += 1
        if prev:
            raise ValueError("Missing tail")
        yield source, bytes(stream), math_enabled
    if entries:
        raise ValueError("Unexpected additional AppVars")


def u24(data):
    return int.from_bytes(data, "little")


def preserve_exponents(text):
    """Convert before Unicode normalization loses superscript placement."""
    digits = "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"
    table = str.maketrans(digits, "-0123456789")
    return re.sub("["+digits+"]+", lambda m: "^"+m.group().translate(table), text)


class Model:
    def __init__(self, stream):
        self.stream = stream
        vocab, queries, _, size = struct.unpack_from("<4H",stream,64)
        model = u24(stream[-4:])
        pos = 328
        self.vocab = {}
        for i in range(vocab):
            n = stream[pos]
            self.vocab[stream[pos+2:pos+2+n].decode()] = i+1
            pos += 2+n
        self.query_positions = []
        for _ in range(queries):
            self.query_positions.append(pos+1)
            pos += 4+2*(stream[pos]&15)
        self.pool_start = pos
        pool = stream[pos:model]
        tokens = [bytes([i]) for i in range(128)]
        for a,b in struct.iter_unpack("BB",stream[72:328]):
            tokens.append((tokens[a]+tokens[b])[:384])

        def expand(offset):
            if offset == 0xffffff:
                return ""
            end = pool.index(0,offset)
            return b"".join(tokens[b] for b in pool[offset:end]).decode("ascii")

        details = {}
        self.graph_start = model+2
        pos = self.graph_start
        for _ in range(u24(stream[model:pos])):
            offsets = [u24(stream[i:i+3]) for i in range(pos,pos+15,3)]
            details[offsets[0]] = [expand(o) for o in offsets[1:4]]
            pos += 15
        self.prefix = stream[:pos]
        self.offsets, self.weights, self.texts = [], [], []
        for _ in range(size):
            off = u24(stream[pos:pos+3])
            end = pos+4+stream[pos+3]*3
            self.weights.append(dict(struct.iter_unpack("<HB",stream[pos+4:end])))
            self.offsets.append(off)
            self.texts.append([expand(off), *details.get(off,[])])
            pos = end
        if pos != len(stream)-4:
            raise ValueError("Bad model size")

    def serialize(self):
        out = bytearray(self.prefix)
        for offset, row in zip(self.offsets,self.weights):
            kept = sorted(((k,round(v)) for k,v in row.items() if v >= 1),
                          key=lambda kv: (-kv[1],kv[0]))[:40]
            out.extend(offset.to_bytes(3,"little"))
            out.append(len(kept))
            for k,v in kept:
                out.extend(struct.pack("<HB",k,min(255,v)))
        return bytes(out)+struct.pack("<I",self.graph_start-2)
