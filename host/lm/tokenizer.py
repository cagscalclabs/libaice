"""Greedy longest-match tokenizer shared by training and the calculator.

Text is lowercased printable ASCII. A space before a word is part of the
token, written as a leading space. The CE matches the same way: at each
position take the longest vocabulary entry, falling back to one character.
Output is capitalized after decoding (sentence starts and the word "i").

Educational packs replace digit runs in the input with NUM so the model never
sees operand values. Dev packs keep digits.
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


def train(texts, size):
    """Pick pieces by repeatedly adding the substring that saves the most tokens."""
    from collections import Counter
    words = Counter()
    for text in texts:
        for w in re.findall(r" ?[^ ]+", " " + normalize(text, True)):
            words[w] += 1
    if len(words) > 50000:
        # Rare words (names, typos) cost time and earn no pieces.
        words = Counter({w: n for w, n in words.items() if n >= 3})
    pieces = SPECIAL + CHARS
    vocab = set(CHARS)
    while len(pieces) < size:
        gain = Counter()
        longest = max(map(len, vocab))
        for w, n in words.items():
            seg = greedy(w, vocab, longest)
            # Candidates: joins of two adjacent current pieces.
            for a, b in zip(seg, seg[1:]):
                if len(a + b) <= 16:
                    gain[a + b] += n
        if not gain:
            break
        for piece, _ in gain.most_common(max(1, (size - len(pieces)) // 8)):
            if len(pieces) >= size:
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
