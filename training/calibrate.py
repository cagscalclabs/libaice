"""Fit sparse v6 ranking weights from the Colab archive on CPU, without Qwen."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import random
import struct
import zlib
from zipfile import ZipFile, ZIP_DEFLATED

import converter as conv
from semantic import features, ROOT

SOURCE = ROOT/"out/full/libaice-v6-full.zip"
DEST = ROOT/"out/calibrated"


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

    def correct(self, source, fixes):
        """Redirect affected facts and follow-ups without retraining the BPE table."""
        classes = {row[0]: i for i, row in enumerate(self.texts)}
        answers = dict(conv.read_pairs(source))
        index = bytearray(self.prefix[:self.graph_start-2])
        graph = bytearray(self.prefix[self.graph_start-2:])
        changed = {}
        details = [
            "LCD VRAM stores the pixels shown on the screen.",
            "CEdev maps 153,600 bytes starting at 0xD40000.",
            "A 320x240 screen at two bytes per pixel uses 153,600 bytes.",
        ]
        new_offsets = {}
        for question,text in answers.items():
            cid = classes.get(conv.qa_ascii(text).decode())
            if cid is None:
                continue
            if question in fixes:
                self.texts[cid] = [fixes[question], *details]
            elif preserve_exponents(text) != text:
                self.texts[cid][0] = conv.qa_ascii(preserve_exponents(text)).decode()
            else:
                continue
            changed[self.offsets[cid]] = cid
        if not changed:
            return
        for text in dict.fromkeys(t for cid in changed.values() for t in self.texts[cid] if t):
            new_offsets[text] = len(index)-self.pool_start
            encoded = conv.qa_ascii(text)
            for code, pair in enumerate(struct.iter_unpack("BB",self.stream[72:328]),128):
                encoded = encoded.replace(bytes(pair),bytes([code]))
            index.extend(encoded+b"\0")
        for off,cid in changed.items():
            self.offsets[cid] = new_offsets[self.texts[cid][0]]
        for pos in self.query_positions:
            off = u24(index[pos:pos+3])
            if off in changed:
                index[pos:pos+3] = self.offsets[changed[off]].to_bytes(3,"little")
        for pos in range(2,len(graph),15):
            off = u24(graph[pos:pos+3])
            if off in changed:
                for i,text in enumerate(self.texts[changed[off]]):
                    graph[pos+3*i:pos+3*i+3] = new_offsets.get(text,0xffffff).to_bytes(3,"little")
            related = u24(graph[pos+12:pos+15])
            if related in changed:
                graph[pos+12:pos+15] = self.offsets[changed[related]].to_bytes(3,"little")
        self.prefix = bytes(index+graph)
        self.graph_start = len(index)+2

    def add_aliases(self, aliases):
        # Reuse existing token IDs. Offsets in the query table and model
        # are relative to the pool, so inserting records leaves them valid.
        index = bytearray(self.prefix[:self.pool_start])
        keys = set()
        for pos in self.query_positions:
            n = index[pos-1] & 15
            keys.add((index[pos-1],bytes(index[pos+3:pos+3+2*n])))
        count = len(self.query_positions)
        for question, names in aliases.items():
            for name in names:
                intent,words = conv.qa_key(name)
                terms = b"".join(struct.pack("<H",self.vocab[w]) for w in words)
                header = intent*16+len(words)
                if (header,terms) in keys:
                    continue
                keys.add((header,terms))
                index.append(header)
                index.extend(self.offsets[self.labels[question]].to_bytes(3,"little"))
                index.extend(terms)
                count += 1
        struct.pack_into("<H",index,66,count)
        self.graph_start += len(index)-self.pool_start
        self.prefix = bytes(index)+self.prefix[self.pool_start:]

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

    def fit(self, source, extra):
        # Join by the actual decoded answer, never by incidental JSONL position.
        classes = {row[0]: i for i,row in enumerate(self.texts)}
        self.labels = labels = {}
        examples = []
        def add(label, text, strength):
            terms = sorted(features(text))
            if len(terms) >= 2:
                examples.append((label,terms,strength))
        for q,a in conv.read_pairs(source):
            cid = classes.get(conv.qa_ascii(a).decode())
            if cid is not None:
                labels.setdefault(q,cid)
                add(cid,q,1)
        for cid,fields in enumerate(self.texts):
            for sentence in fields:
                add(cid,sentence,1)
        for line in (ROOT/"data/concepts"/source.name).read_text().splitlines():
            item = json.loads(line)
            for q in item["paraphrases"]:
                add(labels[item["prompt"]],q,2)
        for q,positive in extra.items():
            for text in positive:
                add(labels[q],text,3)

        # Seed the previously unseen terms of reviewed questions with a
        # class-frequency prior. Keep the original weights for common terms.
        df = Counter(k for row in self.weights for k in row)
        for label,terms,strength in examples:
            if strength > 1:
                for k in terms:
                    if df[k] <= 12:
                        self.weights[label].setdefault(k, max(40, 76-6*df[k]))
        # Online margin updates anchored to the exported byte weights.
        # A positive should clear both the absolute and runner-up gates.
        prior = [r.copy() for r in self.weights]
        rng = random.Random(42)
        for epoch in range(4):
            rng.shuffle(examples)
            for label,terms,strength in examples:
                scores = [sum(row.get(k,0) for k in terms) for row in self.weights]
                target = scores[label]
                scores[label] = -1
                rival = max(range(len(scores)),key=scores.__getitem__)
                margin = 85 if strength == 1 else 130
                gap = max(190, scores[rival]+margin) - target
                if gap <= 0:
                    continue
                row = self.weights[label]
                # Project only onto supported features unless a teacher or
                # curated example supplies new vocabulary.
                active = [k for k in terms if k in row or strength > 1]
                if not active:
                    continue
                delta = min(1 if strength == 1 else 8*strength, gap/(len(active)+1))
                for k in active:
                    orig = prior[label].get(k,0)
                    row[k] = min(255,orig+32*strength,row.get(k,0)+delta)
                    if strength > 1 and scores[rival]+margin > target and k in prior[rival]:
                        other = self.weights[rival]
                        other[k] = max(prior[rival][k]*0.85, other[k]-delta/3)
        # Equivalent source answers otherwise compete for first and second
        # place. Combine only their fallback evidence. Exact queries retain
        # their own response offsets, examples and follow-up links.
        groups = json.loads((ROOT/"data/rank_equivalents.json").read_text())
        for primary, *aliases in groups.get(source.stem, []):
            main = self.weights[labels[primary]]
            for alias in aliases:
                other = self.weights[labels[alias]]
                if main is other:
                    continue
                for k,v in other.items():
                    main[k] = max(main.get(k,0),v)
                other.clear()
        return len(examples)


def calibrate(source, dest):
    extra = json.loads((ROOT/"data/rank_examples.json").read_text())
    aliases = json.loads((ROOT/"data/rank_aliases.json").read_text())
    fixes = json.loads((ROOT/"data/rank_corrections.json").read_text())
    report = {}
    with ZipFile(source) as archive:
        for path, stream, math_enabled in unpack(archive):
            model = Model(stream)
            count = model.fit(path,extra.get(path.stem,{}))
            originals = [row[0] for row in model.texts]
            model.correct(path, fixes.get(path.stem,{}))
            corrected = sum(row[0] != old for row,old in zip(model.texts,originals))
            model.add_aliases(aliases.get(path.stem,{}))
            trained = model.serialize()
            checked = Model(trained)
            if checked.texts != model.texts or checked.prefix != model.prefix:
                raise ValueError("Text or index changed")
            group, parts = conv.pack_chain(trained,path.stem,dest,version=6,enable_math=math_enabled)
            report[path.stem] = dict(concepts=len(model.weights), examples=count,
                                     corrected=corrected, parts=len(parts), bytes=len(trained))
            print(path.stem,report[path.stem])
    (dest/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")


def bundle(dest):
    report = json.loads((dest/"calibration.json").read_text())
    target = ROOT.parent/"bin/libaice-v6-calibrated.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for file in (ROOT.parent/"bin/LIBAICE.8xv", ROOT.parent/"chat/bin/AICHAT.8xp",
                     dest/"calibration.json", dest/"validation.json"):
            archive.write(file,file.name)
        archive.writestr("INSTALL.txt",
            "Install LibLoad and FILEIOC. Transfer LIBAICE.8xv, AICHAT.8xp and your selected subjects. "
            "Replace older copies and keep AppVars archived. Each folder under packs contains a "
            "split pack. Transfer every .8xv in that folder. For CYBER use both CYBER and CYBER1. "
            "Select the pack with MODE. Generated facts may contain errors.\n")
        for name,item in report.items():
            if item["parts"] == 1:
                archive.write(dest/(name+".8xg"),f"packs/{name}.8xg")
            else:
                for i in range(item["parts"]):
                    shard = conv.shard_name(name,i)+".8xv"
                    archive.write(dest/"shards"/name/shard,f"packs/{name}/{shard}")
    with ZipFile(target) as archive:
        if archive.testzip():
            raise ValueError("ZIP verification failed")
        for path,stream,_ in unpack(archive):
            parts = report[path.stem]["parts"]
            expected = b"".join((dest/"shards"/path.stem/(conv.shard_name(path.stem,i)+".8xv"))
                                .read_bytes()[98:-2] for i in range(parts))
            if stream != expected:
                raise ValueError("Unexpected packed bytes for "+path.stem)
    print(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=SOURCE)
    ap.add_argument("--out",type=Path,default=DEST)
    ap.add_argument("--bundle", action="store_true", help="Package already validated outputs")
    args = ap.parse_args()
    if args.bundle:
        bundle(args.out)
    else:
        calibrate(args.source,args.out)
