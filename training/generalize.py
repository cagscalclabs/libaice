"""Train compact semantic rows from existing v6 evidence, entirely on the host."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import re
import struct
from zipfile import ZipFile

from calibrate import ROOT, Model, conv, unpack
from colab.build_subject_packs import CURATED
from semantic import NOISE

BASE = ROOT.parent/"bin/libaice-v6-calibrated.zip"
OUT = ROOT/"out/generalized"
FILLER = set("""get give find about example such also like known way thing called
what one two any all same each both another only other explain which does need
something understand type name different know always usually often just actual
able really simple example another could say tell still thing please between
this that through part would using than from into while where make take
purpose role functionally value correct first when use these those represents
help describe used specific best change show work most means using called""".split())


STOP = FILLER | NOISE | conv.QA_STOP


def key(word):
    if len(word) >= 5 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return conv.djb2_bytes(word.encode()) & 65535


def words(text):
    return [w for w in re.findall("[a-z]+", text.lower())
            if 3 <= len(w) <= 23 and w not in STOP]


def family(word):
    """Conservative English inflections; never expand single-letter variables."""
    if len(word) < 4:
        return
    if word.endswith("ing") and len(word) >= 6:
        yield word[:-3]
        yield word[:-3]+"e"
    elif word.endswith("ed") and len(word) >= 6:
        yield word[:-2]
        yield word[:-1]
    elif word.endswith("ies"):
        yield word[:-3]+"y"
    elif word.endswith("s") and not word.endswith(("ss","is","us")):
        yield word[:-1]
    elif not word.endswith(("ion","ity","ness","ment","ous","al","ic","ly")):
        stem = word[:-1] if word.endswith("e") else word
        yield stem+"ing"
        yield stem+"ed"
        if word.endswith("y"):
            yield word[:-1]+"ies"


def learn(model, subject):
    # Derive class labels from packed index offsets, including aliases. This
    # works even for corrected text and never assumes source row ordering.
    offsets = {off:i for i,off in enumerate(model.offsets)}
    vocab = [""]+list(model.vocab)
    questions = defaultdict(list)
    curated = {conv.qa_key(q)[1] for q,_ in CURATED[subject]}
    reviewed = json.loads((ROOT/"data/rank_examples.json").read_text()).get(subject,{})
    for line in (ROOT/"data/concepts"/(subject+".jsonl")).read_text().splitlines():
        record = json.loads(line)
        reviewed.setdefault(record["prompt"], []).extend(record["paraphrases"])
    examples = {conv.qa_key(q)[1]:values for q,values in reviewed.items()}
    trusted = set()
    calibrated = set()
    for pos in model.query_positions:
        size = model.stream[pos-1] & 15
        cid = offsets[int.from_bytes(model.stream[pos:pos+3],"little")]
        terms = tuple(vocab[i] for (i,) in
                      struct.iter_unpack('<H',model.stream[pos+3:pos+3+2*size]))
        if terms in curated or terms in examples:
            trusted.add(cid)
        if terms in examples:
            calibrated.add(cid)
        questions[cid].append(" ".join(terms))
        questions[cid].extend(examples.get(terms,()))

    groups = json.loads((ROOT/"data/word_families.json").read_text())
    related = defaultdict(set)
    for group in groups["common"]+groups.get(subject,[]):
        terms = group.split()
        for w in terms:
            related[w].update(set(terms)-{w})
    docs = []
    freq = Counter()
    for i,fields in enumerate(model.texts):
        evidence = Counter()
        for text,weight in [*((q,2) for q in questions[i]), (fields[0],3),
                            *((d,1) for d in fields[1:])]:
            for w in set(words(text)):
                evidence[w] += weight
        freq.update(set(map(key,evidence)))
        docs.append(evidence)

    shared = Counter(h for i in calibrated for h in model.weights[i])
    for i,(row,doc) in enumerate(zip(model.weights,docs)):
        if not row:
            continue
        primary = i in trusted
        candidate = {}
        focus = {key(w) for q in questions[i] for w in words(q)}
        for w,n in doc.items():
            k = key(w)
            rarity = math.log2((1+len(docs))/(1+freq[k]))
            val = (30+8*rarity)*(1+0.09*min(n,6))
            if primary:
                val *= 1.55
            else:
                val *= 0.87
            if k in focus and not primary:
                val *= 1.44
            candidate[k] = max(candidate.get(k,0),val)
            for term in family(w):
                h = key(term)
                if h != k:
                    candidate[h] = max(candidate.get(h,0),0.76*val)
            for term in related[w]:
                h = key(term)
                candidate[h] = max(candidate.get(h,0),0.83*val)
        for h in row:
            if h in candidate:
                # Retain the margins learned from reviewed paraphrases.
                ceiling = 1.22 * row[h] if i in calibrated and (shared[h] > 1 or freq[h] > 15) else 255
                row[h] = max(row[h], min(ceiling, candidate[h]))
        budget = min(40-len(row), 14 if primary else 5)
        for k,v in sorted(candidate.items(),key=lambda x:(-x[1],x[0])):
            if budget <= 0 or v < 59:
                break
            if k not in row:
                row[k] = v
                budget -= 1
        for w in ("first", "word", "some", "take", "object", "used", "using", "most", "often", "other", "people"):
            if key(w) in row and key(w) not in focus:
                row[key(w)] *= 0.35
    return len(trusted)


def main():
    report = {}
    with ZipFile(BASE) as z:
        for path,stream,math_flag in unpack(z):
            m = Model(stream)
            trusted = learn(m,path.stem)
            result = m.serialize()
            if Model(result).prefix != m.prefix:
                raise ValueError("Fact bank changed")
            _,parts = conv.pack_chain(result,path.stem,OUT,enable_math=math_flag,version=6)
            report[path.stem] = dict(concepts=len(m.weights),parts=len(parts),
                                     bytes=len(result), curated=trusted)
    (OUT/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
