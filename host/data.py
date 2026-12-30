"""Open training data: pack the generated corpora into data/ and check them.

    python3 host/data.py pack     host/distill/out/full -> data/teacher/*.jsonl.xz
    python3 host/data.py check    verify data/SHA256SUMS
    python3 host/data.py unpack   data/teacher -> host/distill/out/full (refuses to overwrite)
    python3 host/data.py scan     list emails, URLs, phone numbers, IPs, @handles

xz output is a function of the input bytes and settings only (no timestamps),
so packing unchanged data reproduces the same files and git sees no change.
SHA256SUMS lists both the .xz files and the .jsonl they decompress to.
train_lm.py reads FOLDER/dialogues.jsonl.xz directly when the .jsonl is absent.
"""
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SRC = ROOT / "host/distill/out/full"
DATA = ROOT / "data"
TEACHER = DATA / "teacher"
FILES = ["subtopics.jsonl", "messages.jsonl", "dialogues.jsonl", "directed.jsonl"]
PRESET = 9 | lzma.PRESET_EXTREME
PATTERNS = {"email": r"[\w.+-]+@[\w-]+\.[\w.]+", "url": r"https?://\S+|www\.\S+",
            "phone": r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", "ip": r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
            "handle": r"(?<![\w@])@\w{3,}"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pack():
    TEACHER.mkdir(parents=True, exist_ok=True)
    sums = []
    for name in FILES:
        src = SRC / name
        if not src.exists():
            print(f"skip {name} (not generated yet)")
            continue
        raw = src.read_bytes()
        for i, line in enumerate(raw.decode().splitlines(), 1):
            json.loads(line)                    # every row must parse
        packed = lzma.compress(raw, preset=PRESET)
        dest = TEACHER / (name + ".xz")
        if not dest.exists() or dest.read_bytes() != packed:
            dest.write_bytes(packed)
        sums += [f"{sha(packed)}  teacher/{name}.xz", f"{sha(raw)}  teacher/{name}"]
        print(f"{name}: {i} rows, {len(raw):,} -> {len(packed):,} bytes")
    (DATA / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def check():
    bad = 0
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        want, rel = line.split("  ")
        if rel.endswith(".xz"):
            got = sha((DATA / rel).read_bytes())
        else:
            got = sha(lzma.decompress((DATA / (rel + ".xz")).read_bytes()))
        ok = got == want
        bad += not ok
        print(("ok   " if ok else "FAIL ") + rel)
    sys.exit(1 if bad else 0)


def unpack():
    SRC.mkdir(parents=True, exist_ok=True)
    for xz in sorted(TEACHER.glob("*.jsonl.xz")):
        dest = SRC / xz.name[:-3]
        if dest.exists():
            sys.exit(f"{dest} exists: not overwriting generated data")
        dest.write_bytes(lzma.decompress(xz.read_bytes()))
        print(dest)


def scan():
    for name in FILES:
        path = SRC / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            text = json.dumps(row["value"])
            for kind, pat in PATTERNS.items():
                for m in re.finditer(pat, text):
                    print(f"{name}\t{kind}\t{m.group(0)}\t{row['key']}")


if __name__ == "__main__":
    {"pack": pack, "check": check, "unpack": unpack, "scan": scan}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
