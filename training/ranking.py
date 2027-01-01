"""Local supervised binary embeddings and pairwise learning to rank."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import struct
import subprocess

import numpy as np

import capacity as cap
import converter as conv


def block(tag, data):
    return data + struct.pack("<H4s", len(data), tag)


def check_duplicates(rows, info):
    """Only merge punctuation/space duplicates for learning. Preserve all public IDs."""
    canonical, labels, seen, review = {}, {}, [], []
    for f in info["facts"]:
        text = rows[f["index"]-1]["fact"]
        key = " ".join(text.split()).removesuffix(".")
        labels[f["id"]] = canonical.setdefault(key, f["id"])
        words = set(re.findall(r"\w+|[^\w\s.,]", text.lower())) - set("a an the is of and to in".split())
        for other, prev in seen:
            shared = len(words & other)
            if shared >= 6 and shared*10 >= 9*len(words | other):
                review.append([prev, f["id"]])
        seen.append((words, f["id"]))
    info["similar_pairs"] = review
    info["equivalent"] = {str(k):v for k,v in labels.items() if k!=v}
    return labels


def split(banks):
    """Reserve one unique training paraphrase per label for hard-negative mining."""
    shadow = deepcopy(banks)
    queries = {}
    for name, (_, info) in shadow.items():
        counts = Counter(conv.qa_key(q) for f in info["facts"]
                         for q in [f["question"],*f["aliases"],*f.get("variants",[])])
        queries[name] = []
        for f in info["facts"]:
            for q in f.get("variants",[]):
                if counts[conv.qa_key(q)] == 1 and len(cap.words(q))>=2:
                    queries[name].append((f["id"],q))
                    f["variants"].remove(q)
                    break
    return shadow,queries


def embeddings(banks):
    """Random indexing. A word learns the sum of the fact codes it predicts."""
    vocab, sums, docs = Counter(), defaultdict(lambda: np.zeros(64,dtype=np.int32)), {}
    for name,(rows,info) in banks.items():
        for f in info["facts"]:
            weights = Counter()
            for terms,strength in cap.documents(rows,f,answer_weight=5):
                for word in terms:
                    weights[cap.token(word)] += strength
            docs[name,f["id"]] = weights
            vocab.update(weights.keys())
            label = info["equivalent"].get(str(f["id"]),f["id"])
            seed = sha256(f"{name}/{label}".encode()).digest()[:8]
            code = np.unpackbits(np.frombuffer(seed,dtype=np.uint8)).astype(np.int32)*2-1
            for term,w in weights.items():
                sums[term] += code*min(w,16)
    # 10 bytes per term, reserving at least 8 KB for the LANG spelling index.
    selected = sorted(sorted(vocab,key=lambda t:(-vocab[t],t))[:4300])
    table = b"".join(struct.pack("<H",t)+np.packbits(sums[t]>0).tobytes() for t in selected)
    family = sha256(table).digest()[:4]
    vectors = {t:np.where(sums[t]>0,1,-1) for t in selected}
    signatures = {}
    for name,(_,info) in banks.items():
        for level in range(3):
            records = bytearray(family)
            for f in info["facts"]:
                if f["id"]>>14 != level:
                    continue
                acc = np.zeros(64,dtype=np.int32)
                for t,w in docs[name,f["id"]].items():
                    if t in vectors:
                        acc += vectors[t]*round(32*math.sqrt(w/vocab[t]))
                mask = 0
                for term in cap.words(f["question"]):
                    mask |= 1 << (cap.token(term)%16)
                records.extend(np.packbits(acc>0).tobytes())
                records.extend(struct.pack("<HBB",mask,conv.qa_key(f["question"])[0],
                                           min(255,len(docs[name,f["id"]]))))
            signatures[name+str(level+1)] = block(b"FPR1",bytes(records))
    return block(b"VEC1",family+table),signatures


def mine(probe,folder,files,lang,reason,queries,info):
    paths = []
    for var,data in {**files,"LANG":lang,"REASON":reason}.items():
        path = folder/(var+".8xv")
        path.write_bytes(data)
        paths.append(path)
    prompts = "".join(conv.qa_ascii(q).decode()+"\n" for _,q in queries)
    trace = subprocess.check_output([probe,*paths],input=prompts,text=True)
    pairs, candidates = [], {}
    i = 0
    for line in trace.splitlines():
        if line != ".":
            label,score,*features = map(int,line.split())
            candidates[label] = (score,features)
            continue
        target = queries[i][0]
        i += 1
        if target in candidates:
            positive = candidates[target]
            equiv = info["equivalent"]
            excluded = {b if a==target else a for a,b in info["similar_pairs"] if target in (a,b)}
            negatives = [value for k,value in candidates.items() if k not in excluded and
                         equiv.get(str(k),k)!=equiv.get(str(target),target)]
            for negative in sorted(negatives,reverse=True)[:3]:
                pairs.append((positive,negative))
        candidates.clear()
    if i!=len(queries):
        raise ValueError("Incomplete candidate trace")
    return pairs


def fit(pairs):
    """Eight ReLU units learn a bounded correction to the lexical score."""
    if not pairs:
        return b""
    x = np.asarray([[a[1],b[1]] for a,b in pairs],dtype=float)/32
    margin = np.array([a[0]-b[0] for a,b in pairs])/160
    rng = np.random.default_rng(42)
    w = rng.normal(0,0.2,(9,8))
    v = rng.normal(0,0.2,8)
    x = np.concatenate([x,np.ones((*x.shape[:2],1))],axis=2)
    for epoch in range(24):
        for batch in np.array_split(rng.permutation(len(x)),max(1,len(x)//128)):
            inputs = x[batch].reshape(-1,9)
            h = np.maximum(0,inputs@w)
            diff = h[::2]-h[1::2]
            residual = margin[batch]+diff@v
            grad = -1/(1+np.exp(np.clip(residual,-20,20)))
            delta = np.column_stack((grad,-grad)).reshape(-1,1)*v*(h>0)
            w -= 0.04*(inputs.T@delta/len(batch)+0.003*w)
            v -= 0.04*(diff.T@grad/len(batch)+0.003*v)
    params = np.column_stack((w.T,v))
    return block(b"NNR1",np.clip(np.rint(params*32),-127,127).astype(np.int8).tobytes())


def train(banks,lang,reason,compiler,root,folder):
    for rows,info in banks.values():
        check_duplicates(rows,info)
    shadow,queries = split(banks)
    vectors,signatures = embeddings(shadow)
    lex,rel = cap.shared(shadow,lang,reason,vectors)
    probe = folder/"mine"
    subprocess.run(["cc","-O2","-DAICE_MINE","-Itests/host/qa","tests/host/qa/probe.c",
                    "src/lib/snark_math.c","-o",probe],cwd=root,check=True)
    pairs = []
    for name,(rows,info) in shadow.items():
        if not queries[name]:
            continue
        files = compiler(name,rows,info,lang[78:82],shared=True)
        files = cap.subject(name,rows,info,files,signatures)
        examples = mine(probe,folder,files,lex,rel,queries[name],info)
        banks[name][1]["mining"] = dict(queries=len(queries[name]),pairs=len(examples),
                                         outranked=sum(a[0]<b[0] for a,b in examples))
        print(name,"hard-negative pairs",len(examples),flush=True)
        pairs.extend(examples)
    vectors,signatures = embeddings(banks)
    model = fit(pairs)
    print("Embedding vocabulary",(len(vectors)-10)//10,"reranker bytes",len(model))
    return (*cap.shared(banks,lang,reason,vectors,model),signatures)
