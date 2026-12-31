"""Greedy longest-match tokenizer shared by training and the calculator.

Text is lowercased printable ASCII. A space before a word is part of the
token, written as a leading space. The CE matches the same way: at each
position take the longest vocabulary entry, falling back to one character.
Output is capitalized after decoding (sentence starts and the word "i").

encode(raw_numbers=False) replaces digit runs with NUM. The calculator always
passes numbers through as written; NUM stays in the vocabulary.
"""
import json
from pathlib import Path
import re

SPECIAL = ["<pad>", "<user>", "<bot>", "<end>", "<num>"]
PAD, USER, BOT, END, NUM = range(len(SPECIAL))
CHARS = [chr(c) for c in range(32, 127) if not chr(c).isupper()]


def normalize(text, raw_numbers):
    text = "".join(c if 32 <= ord(c) < 127 else " " if c.isspace() else "" for c in text.lower())
    text = " ".join(text.split())
    if not raw_numbers:
        text = re.sub(r"\d+(?:[.,]\d+)*", "\x00", text)
    return text


class Tokenizer:
    def __init__(self, pieces):
        self.pieces = list(pieces)
        assert self.pieces[:len(SPECIAL)] == SPECIAL
        self.index = {p: i for i, p in enumerate(self.pieces)}
        self.longest = max(len(p) for p in self.pieces[len(SPECIAL):])
        assert all(c in self.index for c in CHARS)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(self.pieces))

    def encode(self, text, raw_numbers=False):
        """Pieces never cross a word boundary, so each word is matched on its
        own and cached. Same result as matching the whole text."""
        cache = self.__dict__.setdefault("_cache", {})
        ids = []
        for w in re.findall(r" ?[^ ]+", normalize(text, raw_numbers)):
            got = cache.get(w)
            if got is None:
                got = self.match(w)
                if len(cache) < 500000:
                    cache[w] = got
            ids += got
        return ids

    def match(self, text):
        ids, i = [], 0
        while i < len(text):
            if text[i] == "\x00":
                ids.append(NUM)
                i += 1
                continue
            for n in range(min(self.longest, len(text) - i), 0, -1):
                j = self.index.get(text[i:i+n])
                if j is not None and "\x00" not in text[i:i+n]:
                    ids.append(j)
                    i += n
                    break
        return ids

    def decode(self, ids):
        text = "".join(self.pieces[i] for i in ids if i >= len(SPECIAL))
        return capitalize(text.strip())


def capitalize(text):
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bi'", "I'", text)
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


WORD_RE = re.compile(r" ?[a-z]+(?:'[a-z]+)*")
FORBIDDEN_MERGE_RE = re.compile(r"[0-9.,?!;:()\[\]{}]")


def _count_hits(words, vocab, longest):
    hits = {}
    for w, n in words.items():
        for p in greedy(w, vocab, longest):
            hits[p] = hits.get(p, 0) + n
    return hits


def _best_joins(words, vocab, longest, dead):
    from collections import Counter
    gain = Counter()
    for w, n in words.items():
        seg = greedy(w, vocab, longest)
        for a, b in zip(seg, seg[1:]):
            ab = a + b
            if len(ab) <= 16 and ab not in vocab and ab not in dead and not FORBIDDEN_MERGE_RE.search(ab):
                gain[ab] += n
    return gain


def train(texts, size):
    """Pick pieces by repeatedly adding the substring that saves the most tokens.

    Pre-splits punctuation and digits so merged pieces never cross
    [.,?!;:()[]{}] or glue punctuation/digits onto words, merges in small
    batches, and prunes any 0-hit pieces shadowed by longer greedy matches.
    """
    from collections import Counter
    words = Counter()
    for text in texts:
        for w in WORD_RE.findall(normalize(text, True)):
            words[w] += 1
    if len(words) > 50000:
        # Rare words (names, typos) cost time and earn no pieces.
        words = Counter({w: n for w, n in words.items() if n >= 3})
    pieces = SPECIAL + CHARS
    base_len = len(pieces)
    vocab = set(CHARS)
    dead = set()
    while len(pieces) < size:
        longest = max(map(len, vocab))
        gain = _best_joins(words, vocab, longest, dead)
        if not gain:
            break
        step = min(8, max(1, (size - len(pieces)) // 64))
        for piece, _ in gain.most_common(step):
            if len(pieces) >= size:
                break
            pieces.append(piece)
            vocab.add(piece)
    # Prune merged pieces shadowed to zero or negligible greedy hits and refill 1-by-1.
    min_hits = max(1, sum(words.values()) // 20000)
    for _ in range(10):
        longest = max(map(len, vocab))
        hits = _count_hits(words, vocab, longest)
        low = [p for p in pieces[base_len:] if hits.get(p, 0) < min_hits]
        if not low:
            break
        dead.update(low)
        pieces = pieces[:base_len] + [p for p in pieces[base_len:] if p not in dead]
        vocab = set(pieces[len(SPECIAL):])
        while len(pieces) < size:
            longest = max(map(len, vocab))
            gain = _best_joins(words, vocab, longest, dead)
            if not gain:
                break
            piece, g = gain.most_common(1)[0]
            if g < min_hits:
                break
            pieces.append(piece)
            vocab.add(piece)
    return Tokenizer(pieces)


def greedy(word, vocab, longest=None):
    longest = longest or max(map(len, vocab))
    out, i = [], 0
    while i < len(word):
        for n in range(min(longest, len(word) - i), 0, -1):
            if word[i:i+n] in vocab:
                out.append(word[i:i+n])
                i += n
                break
    return out
