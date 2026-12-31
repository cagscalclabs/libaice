"""Build the CE tables and the read-only model AppVars. AIWORDS extends the core."""
import json
from pathlib import Path
import string
import struct
import subprocess
from neural import load, VOCAB, CONTEXT, CHECK_WORDS, MARGIN, MATH, WIDTH, LEX, ACTIONS, LEXICON, unpack
from dialogue import NAMES, replies

FILES = ("AIWORDS",) + NAMES[1:]


def payload(domain):
    embed, head = load(domain)
    assert len(embed) == CONTEXT + ACTIONS and len(head) == ACTIONS == 16
    assert all(len(r) == WIDTH == 24 for r in embed+head)
    return bytes((a+8) | ((b+8)<<4) for row in embed+head for a,b in zip(row[::2],row[1::2]))


def nibbles(rows):
    return bytes((a+8) | ((b+8)<<4) for row in rows for a,b in zip(row[::2],row[1::2]))


def lexicon(domain):
    """256 shared rows, 26 bucket offsets from the table start, then entries.
    Entry: length, letters after the first, row index. Zero ends a bucket."""
    data = json.loads(LEXICON.read_text())[NAMES[domain]]
    codes = nibbles(unpack(bytes.fromhex(row)) for row in data["codes"])
    assert len(codes) == 256*12
    index, body = [], bytearray()
    for letter in string.ascii_lowercase:
        index.append(52+len(body))
        for word, row in sorted(data["words"].items(), key=lambda p: (len(p[0]), p[0])):
            if word[0] == letter:
                assert 2 <= len(word) <= 15 and word.isalnum() and word.isascii()
                body += bytes([len(word)]) + word[1:].encode() + bytes([row])
        body.append(0)
    return codes + struct.pack("<26H", *index) + bytes(body)


def checksum(data):
    a = b = 0
    for byte in data:
        a = (a+byte) % 256
        b = (b+a) % 256
    return a,b


def header(domain):
    data = payload(domain) + lexicon(domain)
    assert len(data)+16 <= 65500
    return struct.pack("<4sBBBBH4sBB", b"LAIP", 2, domain, WIDTH, ACTIONS, len(data),
                       b"VOC3", *checksum(data))


def db(data):
    return " db "+",".join(map(str, data))


def emit():
    packed = payload(0)
    a,b = checksum(packed)
    yield f"MARGIN := {MARGIN}"
    yield f"MATH_ROW := {MATH}"
    yield f"CONTEXT_OFFSET := {CONTEXT*12}"
    yield f"HEAD_OFFSET := {(CONTEXT+ACTIONS)*12}"
    yield f"MODEL_A := {a}"
    yield f"MODEL_B := {b}"
    yield f"MODEL_SIZE := {len(packed)}"
    yield "embeddings:"
    for i in range(0,len(packed),24):
        yield db(packed[i:i+24])
    yield f"PACK_COUNT := {len(NAMES)-1}"
    yield "pack_names:"
    for name in FILES:
        yield db(name.encode().ljust(9,b"\0"))
    yield "pack_headers:"
    for d in range(len(NAMES)):
        yield db(header(d))
    yield "lex_index:"
    for letter in string.ascii_lowercase:
        yield f" dw lex_{letter}-lex"
    yield "lex:"
    for letter in string.ascii_lowercase:
        yield f"lex_{letter}:"
        for tag, words in enumerate([VOCAB]+LEX):
            for word, i in words.items():
                if word.startswith(letter):
                    flags = tag | (128 if word in CHECK_WORDS else 0)
                    yield f' db {len(word)},{i},{flags},"{word}"'
        yield " db 0"
    yield "replies:"
    catalog = {}
    for d in range(len(NAMES)):
        for action in range(ACTIONS):
            for text in replies(d,action):
                idx = catalog.setdefault(text, len(catalog))
                yield f" dw reply_{idx}-catalog"
    yield "catalog:"
    for text, i in catalog.items():
        assert text.isascii() and len(text)<128 and '"' not in text
        yield f'reply_{i}: db {len(text)+1},"{text}",0'


if __name__ == "__main__":
    obj = Path("obj")
    minimal = obj / "minimal"
    minimal.mkdir(parents=True, exist_ok=True)
    (obj / "network.inc").write_text("\n".join(emit()) + "\n")
    for d, name in enumerate(FILES):
        data = minimal / (name + ".bin")
        data.write_bytes(header(d) + payload(d) + lexicon(d))
        subprocess.run(["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name, "-i", str(data),
                        "-o", str(minimal / (name + ".8xv"))], check=True)
