"""Trim an open static embedding table to the vocabulary for each domain.

Donor: minishlab/potion-base-8M (MIT), 29528 x 256 float32, distilled from
BAAI/bge-base-en-v1.5. Only needed for training. Fetch with `make donor`.
"""
import json
from pathlib import Path
import struct
import numpy as np
from dialogue import DOMAINS
from natural import BLOCK, COMMON, JARGON, PHRASES
from neural import LEX, VOCAB

FOLDER = Path(__file__).resolve().parent / "open"
BYTES = 56000   # Lexicon budget per AppVar, below the 64 KiB variable limit.


class Donor:
    def __init__(self):
        raw = (FOLDER/"model.safetensors").read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        info = json.loads(raw[8:8+n])["embeddings"]
        a, b = info["data_offsets"]
        assert info["dtype"] == "F32"
        self.table = np.frombuffer(raw[8+n+a:8+n+b], "<f4").reshape(info["shape"]).astype(float)
        self.vocab = json.loads((FOLDER/"tokenizer.json").read_text())["model"]["vocab"]
        # Keep relative norms. The donor already gives function words short rows.
        self.scale = np.median(np.linalg.norm(self.table, axis=1))

    def pieces(self, word):
        out, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                i = self.vocab.get(("##" if start else "") + word[start:end])
                if i is not None:
                    out.append(i)
                    start = end
                    break
            else:
                return []
        return out

    def vector(self, word, gloss=""):
        ids = self.pieces(word)
        v = self.table[ids].mean(0) if ids else np.zeros(self.table.shape[1])
        if gloss:
            g = np.mean([self.table[self.pieces(w)].mean(0) for w in gloss.split()], 0)
            v = g if len(ids) != 1 else (v+g)/2
        return v / self.scale


# The donor's frequency order is encyclopedic. Skip words nearer to these than
# to everyday speech, so names and places do not displace useful vocabulary.
NAMES_LIKE = """john david michael james smith maria anna johnson wilson thomas
london paris germany california chicago ontario india russian italian bishop earl
duke regiment battalion championship league constituency parish census railway
album billboard episode tournament senator parliament dynasty baronet""".split()
EVERYDAY = """want think make find know feel happen forget break move change wrong
easy hard big small fast slow start stop open close use look see hear say ask
problem thing work school class friend game picture number word reason idea""".split()


def training_words(domain):
    text = "|".join([*COMMON.values(), *PHRASES[domain].values()])
    return {w for w in text.replace("|", " ").split()}


def select(domain, donor):
    """Required training words, then alternate frequent and on-topic words."""
    known = VOCAB.keys() | LEX[domain].keys() | BLOCK
    glosses = JARGON[domain]
    required = sorted((training_words(domain) | glosses.keys()) - known)
    pool = [w for w in sorted(donor.vocab, key=donor.vocab.get)
            if w.isascii() and w.isalpha() and 2 <= len(w) <= 15 and w not in known]
    unit = lambda m: m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)
    topics = unit(np.array([unit(np.array([donor.vector(w) for w in group.split()])).mean(0)
                            for group, *_ in DOMAINS[domain]]))
    near = (unit(np.array([donor.vector(w) for w in pool])) @ topics.T).max(1)
    topical = [pool[i] for i in np.argsort(-near, kind="stable")]
    seeds = [unit(np.array([donor.vector(w) for w in group])) for group in (NAMES_LIKE, EVERYDAY)]
    vectors = unit(np.array([donor.vector(w) for w in pool]))
    # Mean of the three closest seeds in each list.
    close = [np.sort(vectors @ group.T, axis=1)[:, -3:].mean(1) for group in seeds]
    pool = [w for w, a, b in zip(pool, *close) if b > a]
    chosen, used = {}, 256*12 + 26*3
    def take(word):
        nonlocal used
        cost = len(word) + 2
        if word in chosen or used + cost > BYTES:
            return
        chosen[word] = donor.vector(word, glosses.get(word, ""))
        used += cost
    for w in required:
        take(w)
    for a, b, c in zip(pool[::2], pool[1::2], topical):
        take(a); take(b); take(c)
    return chosen
