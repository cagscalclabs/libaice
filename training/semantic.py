"""Train and pack LAIP 6 sparse concept classifiers. No teacher needed at build time."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct

import converter as conv

ROOT = Path(__file__).resolve().parent
NOISE = set("""you your my our their from without using used use into does which system
one tool method help helps kind type have has its through than way such also some
these those they like most other each any before after only often different""".split())


def features(text):
    result = set()
    for word in conv.qa_key(text)[1]:
        if len(word) < 3 or word in NOISE:
            continue
        if len(word) >= 5 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        result.add(conv.djb2_bytes(word.encode()) & 65535)
    return result


class ConceptModel:
    """Quantized class centroids. Documents are prompts, paraphrases and facts."""
    def __init__(self, annotations):
        self.annotations = annotations

    def fit(self, pairs, answers, texts):
        by_prompt = {}
        counts = [Counter() for _ in answers]
        for q, a in pairs:
            cid = answers.get(conv.qa_ascii(a))
            if cid is not None:
                by_prompt.setdefault(q, cid)
                counts[cid].update(features(q))
        for a, cid in answers.items():
            counts[cid].update(features(a.decode()))
        self.graph = {}
        for r in self.annotations:
            cid = by_prompt[r["prompt"]]
            if cid in self.graph:
                raise ValueError("Duplicate concept: " + r["prompt"])
            fields = []
            for key in ("purpose", "mechanism", "example"):
                value = r.get(key)
                if not value:
                    fields.append(None)
                    continue
                text = conv.qa_ascii(value)
                if not 0 < len(text) <= 180 or b"\0" in text:
                    raise ValueError(f"Invalid {key} in {r['prompt']}")
                fields.append(len(texts))
                texts.append(text)
                counts[cid].update(features(value))
            fields.append(by_prompt[r["related"]] if r.get("related") else None)
            self.graph[cid] = fields
            for q in r["paraphrases"]:
                counts[cid].update(features(q))
        df = Counter(f for doc in counts for f in doc)
        self.rows = []
        for cid, doc in enumerate(counts):
            # Inverse class frequency downweights terms shared by many concepts.
            weighted = []
            for f, tf in doc.items():
                idf = math.log2(max(256, len(counts)+1) / df[f])
                score = min(255, round(10 * idf * (1 + math.log2(tf)/2)))
                if score >= 32:
                    weighted.append((score, f))
            limit = 40 if cid in self.graph else 7
            self.rows.append(sorted(weighted, reverse=True)[:limit])

    def encode(self, offsets):
        out = bytearray(struct.pack("<H", len(self.graph)))
        for cid, fields in self.graph.items():
            for i in [cid, *fields]:
                out.extend(offsets[i] if i is not None else b"\xff"*3)
        for cid, weights in enumerate(self.rows):
            out.extend(offsets[cid])
            out.append(len(weights))
            for score, term in weights:
                out.extend(struct.pack("<HB", term, score))
        return out


def build(source, annotations, out, name, title, desc, math_flag=False, part_size=64000):
    pairs = conv.read_pairs(source)
    notes = [] if not annotations else [json.loads(s) for s in annotations.read_text().splitlines() if s.strip()]
    # A generated name may coincide with an existing prompt for another
    # answer (e.g. two spellings of Newton's second law). Never shadow it.
    indexed = {conv.qa_key(q) for q, _ in pairs}
    for row in notes:
        if not isinstance(row.get("paraphrases"), list) or not all(
                isinstance(q, str) for q in row["paraphrases"]):
            raise ValueError("Each concept needs a paraphrases array")
        if row.get("name") and conv.qa_key(row["name"]) not in indexed:
            answer = next(a for q, a in pairs if q == row["prompt"])
            pairs.append((row["name"], answer))
            indexed.add(conv.qa_key(row["name"]))
    model = ConceptModel(notes)
    stream, count = conv.compile_qa(pairs, title, desc, model=model)
    group, shards = conv.pack_chain(stream, name, out, version=6, enable_math=math_flag,
                                    max_part_bytes=part_size)
    print(name, count, "answers,", len(notes), "enriched,", len(stream), "bytes", group or shards)
    return group, shards


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"out"/"v6")
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--concepts", type=Path, default=ROOT/"data"/"concepts")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--math", action="store_true")
    args = ap.parse_args()
    if args.input:
        if not args.name:
            ap.error("--input requires --name")
        sources = [(args.name, args.input, args.name, "", args.math)]
    else:
        from colab.build_subject_packs import SUBFIELD_META
        sources = [(n, ROOT/"data"/"subfields"/(n+".jsonl"), SUBFIELD_META[n]["title"],
                    SUBFIELD_META[n]["desc"], SUBFIELD_META[n]["math_flag"])
                   for n in args.subjects or SUBFIELD_META]
    for name, source, title, desc, math_flag in sources:
        path = args.concepts/(name+".jsonl")
        build(source, path if path.exists() else None, args.out, name, title, desc, math_flag)


if __name__ == "__main__":
    main()
