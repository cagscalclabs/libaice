"""Convert open conversation datasets into the language pack corpus.

Usage: .venv/bin/python -I host/lm/opencorpus.py [--soda N] [--out DIR]

Sources, pinned in host/open by revision:
  SODA (allenai/soda, CC BY 4.0): everyday two-person conversations. The
    first speaker becomes the user, the second the bot.
  smol-smoltalk (HuggingFaceTB/smol-smoltalk, Apache-2.0): assistant chat.
    Single exchanges only; the reply is cut at the last sentence end within
    MAX characters, and replies with code, lists or tables are skipped.

Writes DIR/dialogues.jsonl with keys "lang|soda|i" and "lang|smoltalk|i", the
format host/lm/train_lm.py reads. Every turn is at most MAX characters.
"""
import argparse
import json
from pathlib import Path
import random
import re

import pyarrow.parquet as pq

ROOT = Path(__file__).parents[1] / "open"
SODA = ROOT / "soda" / "train.parquet"
SMOL = sorted((ROOT / "smol-smoltalk" / "data").glob("train-*.parquet"))
MAX = 300
SEED = 84
SKIP = re.compile(r"```|^\s*(?:[-*#|]|\d+[.)])\s", re.M)


def clean(text):
    return " ".join(text.split())


def shorten(text):
    """Whole sentences from the start, up to MAX characters, or None."""
    if SKIP.search(text):
        return None
    text = clean(text)
    if len(text) <= MAX:
        return text
    cut = max(text.rfind(p, 0, MAX) for p in (". ", "! ", "? "))
    return text[:cut + 1] if cut >= 40 else None


def soda(limit, rng):
    table = pq.read_table(SODA, columns=["dialogue", "speakers"])
    dialogues = table.column("dialogue").to_pylist()
    speakers = table.column("speakers").to_pylist()
    order = list(range(len(dialogues)))
    rng.shuffle(order)
    n = 0
    for i in order:
        turns, who = dialogues[i], speakers[i]
        # Two people taking strict turns, starting with the user.
        if len(turns) < 2 or len(set(who)) != 2 or any(a == b for a, b in zip(who, who[1:])):
            continue
        turns = [clean(t) for t in turns[:len(turns) // 2 * 2]]
        if any(not t or len(t) > MAX for t in turns):
            continue
        yield f"lang|soda|{i}", turns
        n += 1
        if n >= limit:
            return


def smoltalk(shards=None):
    for f in SMOL[:shards]:
        rows = pq.read_table(f, columns=["messages"]).column(0).to_pylist()
        for i, messages in enumerate(rows):
            m = [x for x in messages if x["role"] != "system"]
            if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
                continue
            user, reply = clean(m[0]["content"]), shorten(m[1]["content"])
            if not reply or not user or len(user) > MAX:
                continue
            yield f"lang|smoltalk|{f.stem}|{i}", [user, reply]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soda", type=int, default=250000)
    ap.add_argument("--out", default=str(ROOT / "lang"))
    ap.add_argument("--shards", type=int, help="smol-smoltalk train shards to use (default all)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    counts = {}
    with open(out / "dialogues.jsonl", "w") as fh:
        for source in (soda(args.soda, rng), smoltalk(args.shards)):
            for key, turns in source:
                fh.write(json.dumps(dict(key=key, value=turns)) + "\n")
                name = key.split("|")[1]
                counts[name] = counts.get(name, 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
