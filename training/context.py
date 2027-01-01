"""Terms, topic records and word relations shared by the v8 compiler and the C reader.

stem() and terms() must stay in sync with src/lib/rank.h.
"""
from collections import Counter, defaultdict
import json
import math
import random
from pathlib import Path
import re

import converter as conv

DATA = Path(__file__).parent/"data"
SUFFIXES = ("ically","ical","ics","ic","ations","ation","ingly","ings","ing","ions","ion","ies","ied",
            "ers","er","ed","es","ly","al","s","e","y")
STEM, TOPIC, PAIR = 0x010000, 0xC00000, 0x800000
SCALE = 13  # A single 8-bit posting holds the largest term score.
STUB = re.compile(r"(Understand|Identify|Recognize|Learn|Explore|Know|Describe|Discuss|Explain|Study)\b")


def stem(word):
    for s in SUFFIXES:
        if word.endswith(s) and len(word)-len(s) >= 4:
            if s == "y" and word[-2] in "aeiou":
                break  # decay, decays
            return word[:-len(s)]
    # bits, ions, sets
    return word[:-1] if len(word)==4 and word[-1]=="s" and word[-2]!="s" else word


def terms(text):
    """Content terms of a whole text. qa_key() stops after twelve."""
    return [w[:23] for w in re.findall(r"[a-z0-9]+",conv.qa_ascii(text).decode().lower())
            if w not in conv.QA_STOP and (len(w)>1 or w.isdigit())]


def token(word):
    return conv.djb2_bytes(word.encode()) & 65535


def pair(a,b):
    a,b = sorted((token(a),token(b)))
    return PAIR | ((a*257+b) & 0x3fffff)


def questions(f):
    return [f["question"],*f.get("aliases",[]),*f.get("variants",[])]


def clean(rows, info):
    """Drop stubs and fold cut-off or repeated facts into the complete version.

    Pass 1 shows the teacher 55-character topic fragments. It sometimes returned
    those as facts, so an answer could stop mid-word. Their questions still
    describe the full fact and train it. Level-local IDs are renumbered.
    """
    text = {f["id"]:rows[f["index"]-1]["fact"].strip() for f in info["facts"]}
    order = sorted(text,key=lambda k:(k>>14,k))
    target, pruned, same = {}, [], {}
    for k in order:
        t = text[k]
        if STUB.match(t):
            target[k] = None
            continue
        if not re.search(r"[.!?)\]$;`\"]$",t):
            longer = [o for o in order if text[o]!=t and text[o].startswith(t) and not STUB.match(text[o])]
            if longer:
                target[k] = max(longer,key=lambda o:len(text[o]))
                continue
        # Symbols and word order matter: "a > b" and "b > a" are different facts.
        key = tuple(re.findall(r"[a-z0-9]+|[^\w\s.,]",t.lower()))
        if same.setdefault(key,k)!=k:
            target[k] = same[key]
    keep = [f for f in info["facts"] if f["id"] not in target]
    if {f["id"]>>14 for f in keep} != {f["id"]>>14 for f in info["facts"]}:
        raise ValueError("Cleaning would empty a level")
    byid = {f["id"]:f for f in info["facts"]}
    def final(k):
        while k in target:
            k = target[k]
        return k
    used = {conv.qa_key(q) for f in keep for q in questions(f)}
    for k in sorted(target):
        dst = final(k)
        pruned.append(dict(index=byid[k]["index"],merged=byid[dst]["index"] if dst is not None else None))
        if dst is None:
            continue
        for q in questions(byid[k]):
            key = conv.qa_key(q)
            if key[1] and key not in used:
                used.add(key)
                byid[dst].setdefault("variants",[]).append(q)
    counts, number = [0,0,0], {}
    for f in sorted(keep,key=lambda f:f["id"]):
        level = f["id"]>>14
        counts[level] += 1
        number[f["id"]] = (level<<14)|counts[level]
    for f in keep:
        old = f["id"]
        refs = (final(k) for k in f["supports"])
        f["supports"] = list(dict.fromkeys(number[k] for k in refs if k is not None and k!=old))
        f["id"] = number[old]
    # A held-out question may now also train the fact that absorbed its twin.
    trained = {conv.qa_key(q) for f in keep for q in questions(f)}
    for f in keep:
        if "heldout" in f and conv.qa_key(f["heldout"]) in trained:
            del f["heldout"]
    info.update(facts=keep,counts=counts,pruned=pruned)


def features(text):
    """Yield (kind, key) for words, stems and adjacent stem pairs."""
    words = terms(text)
    stems = [stem(w) for w in words]
    for w in words:
        yield 0.5,token(w)
    for s in stems:
        yield 1,STEM|token(s)
    for a,b in zip(stems,stems[1:]):
        yield 0.4,pair(a,b)


CURATED = 1.15
_CURATED_TEXT = None


def is_curated(rows, f):
    """Answers that exist in the reviewed question bank, whatever added them."""
    global _CURATED_TEXT
    if _CURATED_TEXT is None:
        _CURATED_TEXT = {conv.canonical_question(json.loads(line)["response"])
                         for path in (DATA/"concepts").parent.glob("subfields/*.jsonl")
                         for line in path.read_text().splitlines()}
    return conv.canonical_question(rows[f["index"]-1]["fact"]) in _CURATED_TEXT


def term_weights(rows, entries, k=3, b=0.5):
    """BM25 over every wording of a fact. One scale for all levels of a subject."""
    docs = {}
    kind = {}
    reviewed = {f["id"] for f in entries if f.get("source") in ("curated","subfield") or is_curated(rows,f)}
    for f in entries:
        table = Counter()
        for text in [rows[f["index"]-1]["fact"],*questions(f)]:
            for scale,key in features(text):
                table[key] += 1
                kind[key] = scale
        if "=" in rows[f["index"]-1]["fact"]:
            # "What is the formula" should find facts that only state one.
            for scale,key in features("formula"):
                table[key] += 1
                kind[key] = scale
        docs[f["id"]] = table
    df = Counter(key for table in docs.values() for key in table)
    mean = sum(sum(t.values()) for t in docs.values())/len(docs)
    for fact,table in docs.items():
        trust = CURATED if fact in reviewed else 1
        norm = k*(1-b+b*sum(table.values())/mean)
        for key,tf in table.items():
            idf = math.log(1+(len(docs)-df[key]+0.5)/(df[key]+0.5))
            yield fact,key,kind[key]*idf*tf*4/(tf+norm)*SCALE*trust


def train(rows, entries, epochs=6, rate=8, drop=0.4, heat=60):
    """Fit the word weights to the training questions, starting from BM25.

    This is a sparse softmax classifier with one class per fact. Words are left
    out at random so a fact cannot depend on a single cue. A weight that starts
    at zero stays absent, so training does not add records.
    """
    table = {}
    for fact,key,weight in term_weights(rows,entries):
        table.setdefault(key,{})[fact] = min(255,weight)
    examples = []
    for f in entries:
        for q in questions(f):
            keys = [k for k in dict.fromkeys(k for _,k in features(q)) if k in table]
            if keys:
                examples.append((keys,f["id"]))
    rng = random.Random(1)
    for _ in range(epochs):
        rng.shuffle(examples)
        for keys,answer in examples:
            keys = [k for k in keys if rng.random()>drop] or keys
            score = {}
            for k in keys:
                for fact,weight in table[k].items():
                    score[fact] = score.get(fact,0)+weight
            best = max(score.values())
            # Facts this far behind have no measurable share.
            near = {f:math.exp((v-best)/heat) for f,v in score.items() if best-v<7*heat}
            total = sum(near.values())
            step = {f:-rate*v/total for f,v in near.items() if v>total/1000}
            step[answer] = step.get(answer,0)+rate
            for k in keys:
                row = table[k]
                for fact,delta in step.items():
                    if fact in row:
                        row[fact] = min(255,max(0,row[fact]+delta))
    for key,row in table.items():
        for fact,weight in row.items():
            yield fact,key,weight


def topics(rows, entries):
    """What each fact is about, strongest first. This is the chat's topic memory."""
    texts = {f["id"]:[stem(w) for w in terms(rows[f["index"]-1]["fact"])] for f in entries}
    asked = {f["id"]:{stem(w) for w in terms(f["question"])} for f in entries}
    df = Counter(w for f in entries for w in set(texts[f["id"]])|asked[f["id"]])
    generic = {stem(w) for g in json.loads((DATA/"aspects.json").read_text())["groups"] for w in g.split()}
    result = {}
    for f in entries:
        fact,first = texts[f["id"]],asked[f["id"]]
        qs = questions(f)
        seen = Counter(w for q in qs for w in {stem(t) for t in terms(q)})
        score = {}
        for w in set(fact)|first:
            if w.isdigit():
                continue
            # The grammatical subject usually comes first in these short facts.
            place = {0:3,1:2.2,2:1.4}.get(fact.index(w),1) if w in fact else 1
            score[w] = (math.log(1+len(entries)/df[w])*place*(1+2*seen[w]/len(qs))
                        *(1.3 if w in first else 1)*(0.3 if w in generic else 1))
        ranked = sorted(score.items(),key=lambda x:(-x[1],x[0]))[:4]
        result[f["id"]] = [(w,min(255,max(1,round(2*v)))) for w,v in ranked]
    return result


def relations(banks):
    """Learn which answer words each question word predicts, from every subject."""
    together,ask,say,total = Counter(),Counter(),Counter(),0
    for rows,info in banks.values():
        for f in info["facts"]:
            answer = {stem(w) for w in terms(rows[f["index"]-1]["fact"])+terms(f["question"])}
            prompt = {stem(w) for q in questions(f) for w in terms(q)}
            total += 1
            ask.update(prompt)
            say.update(answer)
            together.update((q,w) for q in prompt for w in answer if q!=w)
    for (q,w),n in together.items():
        if n < 2:
            continue
        pmi = math.log(n*total/(ask[q]*say[w]))/-math.log(n/total)
        if pmi > 0:
            yield token(q),token(w),pmi


def aspects():
    """Reviewed synonyms for what follow-ups ask about. These may satisfy a request."""
    table = json.loads((DATA/"aspects.json").read_text())
    links = {}
    for group in table["groups"]:
        ids = list(dict.fromkeys(stem(w) for w in group.split()))
        for a in ids:
            for b in ids:
                if a!=b:
                    links[STEM|token(a),token(b)] = 140
    for word,related in table["questions"].items():
        for b in related.split():
            links[STEM|token(stem(word)),token(stem(b))] = 120
    return links
