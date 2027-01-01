"""Distill labeled paraphrases into a Flash-resident signed action classifier."""
import json
import random
import struct
import re
from pathlib import Path

ACTIONS = json.loads((Path(__file__).parent/"data/actions.json").read_text())
LABELS = ("solve","explain","define","compare","calculate","simplify","example",
          "why","verify","summary","continue","elaborate","other")
WIDTH = 1024


def frames():
    # Only reviewed frames may remove words from a query or imply a follow-up.
    # Emit wrappers in parsing order. Each pass can unwrap another layer,
    # so "hey, could you please ..." needs only three small records.
    wrappers = [
        (0, ("hey","hello","hi","ok","okay")),
        (0, ("please",)),
        (0, ("would you mind","can you","could you","would you","will you",
             "could someone","can someone","i need you to","i want you to")),
        (0, ("please","kindly","just")),
        (1, ("please","for me","thanks")),
    ]
    for suffix, group in wrappers:
        for phrase in group:
            raw = phrase.encode("ascii")
            yield bytes([255, suffix,len(raw)])+raw
    for i, label in enumerate(LABELS[:-1]):
        for pattern in ACTIONS[label][1]:
            raw = pattern.encode("ascii")
            if not 0 < len(raw) < 128 or raw.count(b"@")>1:
                raise ValueError(f"Invalid action frame {pattern}")
            yield bytes([3+i, raw.find(b"@") & 255, len(raw)]) + raw


def samples(rows):
    if not isinstance(rows,list):
        raise ValueError("Expected paraphrase array")
    valid = list(dict.fromkeys(s.lower().strip() for s in rows if isinstance(s,str)
                and re.fullmatch(r"[a-zA-Z @'?]{3,80}",s) and s.count("@")==1))
    if not valid:
        raise ValueError("No usable paraphrases")
    return valid[:128]


def features(text):
    for word in re.findall("[a-z]+",text):
        if len(word)<2:
            continue
        word = "\0"+word+"\0"
        for a,b,c in zip(word,word[1:],word[2:]):
            yield (ord(a)*37+ord(b)*17+ord(c)) % WIDTH


def train(extra):
    # Multiclass margin perceptron. Balance actions and keep hand-reviewed
    # examples in every epoch even when one class has many more paraphrases.
    rng = random.Random(42)
    n = len(LABELS)
    weights = [[0]*n for _ in range(WIDTH)]
    corpus = []
    for label in LABELS:
        seed = ACTIONS[label][1]
        corpus.append(seed + (samples(extra[label]) if extra.get(label) else []))
    for epoch in range(10):
        batch = []
        for i,patterns in enumerate(corpus):
            for j in range(max(64,len(patterns))):
                topic = rng.choice(["a firewall","velocity","an equation","it","that","the moon","x",""])
                text = patterns[j%len(patterns)].replace("@",topic)
                if j%4==0:
                    text = rng.choice(["please ","could you ","can you ","hey "])+text
                if j%7==0 and len(text)>6:
                    k = rng.randrange(len(text))
                    text = text[:k]+text[k+1:]
                batch.append((i,list(features(text))))
        rng.shuffle(batch)
        for target,ids in batch:
            if not ids:
                continue
            scores = [sum(weights[k][j] for k in ids) for j in range(n)]
            rival = max((j for j in range(n) if j!=target),key=scores.__getitem__)
            if scores[target]-scores[rival]<24:
                for k in ids:
                    weights[k][target]+=1
                    weights[k][rival]-=1
    matrix = [ACTIONS[label][0] for label in LABELS]
    if any(len(row)!=8 or any(type(v) is not int or abs(v)>8 for v in row)
           for row in matrix):
        raise ValueError("Expected eight signed action weights in [-8,8]")
    return bytes(max(-127,min(127,w)) & 255 for row in matrix+weights for w in row)+b"ACT1"

def compress(model):
    """Lossless row addressing. The low nibble 8 escapes to a signed byte."""
    n = len(LABELS)
    if len(model) != n*(WIDTH+8)+4 or not model.endswith(b"ACT1"):
        raise ValueError("Invalid dense action model")
    data = bytearray()
    offsets = [0]
    for start in range(8*n,len(model)-4,n):
        for column,w in enumerate(model[start:start+n]):
            if not w:
                continue
            if w < 8 or w >= 249:
                data.append(column*16+(w&15))
            else:
                data.extend((column*16+8,w))
        offsets.append(len(data))
    body = model[:8*n]+struct.pack(f"<{WIDTH+1}H",*offsets)+data
    compact = body + struct.pack("<H4s",len(body),b"ACT2")
    return compact if len(compact)<len(model) else model
