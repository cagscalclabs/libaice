"""Train and pack LAIP 6 sparse concept classifiers. No teacher needed at build time."""
from collections import Counter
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
    def __init__(self, annotations, term_limit=7, variants=None):
        self.variants = variants or {}
        self.term_limit = term_limit
        self.annotations = annotations

    def fit(self, pairs, answers, texts):
        by_prompt = {}
        counts = [Counter() for _ in answers]
        for q, a in pairs:
            cid = answers.get(conv.qa_ascii(a))
            if cid is not None:
                by_prompt.setdefault(q, cid)
                counts[cid].update(features(q))
                for variant in self.variants.get(q,()):
                    counts[cid].update(features(variant))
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
            limit = 40 if cid in self.graph else self.term_limit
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
