"""Fit the gate that decides whether the best fact answers a question.

Logistic regression on three integer features the calculator already has:
coverage of the request, log2 of the match score and the share of unknown
words. Positives are correct replies to held-out questions. Negatives are
held-out questions from an unrelated subject. Half of each is kept for testing.
Run: python3 training/gate.py [bundle.zip], then copy the values to rank.h.
"""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import converter as conv

ROOT = Path(__file__).resolve().parents[1]
UNRELATED = dict(CYBER="BIOLOGY",BIOLOGY="CLANG",TRIG="CYBER",CHEM="CLANG",STATS="EZ80",CLANG="BIOLOGY",
                 PHYSICS="CLANG",GEOM="CYBER",EZ80="BIOLOGY",ALGEBRA="CYBER",CALC="CHEM")
FALSE_ANSWERS = 0.045  # share of unrelated questions that may be answered


def samples(bundle, folder):
    probe = Path(folder)/"probe"
    subprocess.run(["cc","-O2","-w","-DAICE_TRACE_GATE","-I",ROOT/"tests/host/qa",ROOT/"tests/host/qa/probe.c",
                    ROOT/"src/lib/snark_math.c","-o",probe],check=True)
    with ZipFile(bundle) as z:
        report = json.loads(z.read("report.json"))
        for name,info in report.items():
            rows = json.loads(z.read(f"facts/{name}.json"))
            cases = [(f["heldout"],conv.qa_ascii(rows[f["index"]-1]["fact"]).decode())
                     for f in info["facts"] if "heldout" in f]
            cases += [(f["heldout"],None) for f in report[UNRELATED[name]]["facts"] if "heldout" in f]
            paths = [z.extract(p,folder) for p in
                     [f"packs/{name}/{name}{i}.8xv" for i in (1,2,3)]+["LANG.8xv","REASON.8xv"]]
            text = "".join("/new\n"+conv.qa_ascii(q).decode()+"\n" for q,_ in cases)
            out = subprocess.run([probe,*paths],input=text,text=True,capture_output=True,check=True)
            traced = {m[0]:tuple(map(int,m[1:])) for m in
                      re.findall(r"GATE\|([^\n]*?)\n?\|(\d+)\|(\d+)\|(\d+)\n",out.stderr)}
            for (q,want),reply in zip(cases,out.stdout.splitlines(),strict=True):
                x = traced.get(conv.qa_ascii(q).decode())
                if x and (want is None or reply==want):
                    yield x,want is not None


def solve(a, b):
    n = len(b)
    m = [row[:]+[v] for row,v in zip(a,b)]
    for i in range(n):
        p = max(range(i,n),key=lambda r:abs(m[r][i]))
        m[i],m[p] = m[p],m[i]
        for r in range(n):
            if r!=i:
                k = m[r][i]/m[i][i]
                m[r] = [x-k*y for x,y in zip(m[r],m[i])]
    return [m[i][n]/m[i][i] for i in range(n)]


def fit(data):
    w = [0.0]*4
    for _ in range(25):
        h = [[1e-3*(i==j) for j in range(4)] for i in range(4)]
        g = [0.0]*4
        for x,y in data:
            v = (*(c/100 for c in x),1)
            p = 1/(1+math.exp(-max(-30,min(30,sum(a*b for a,b in zip(w,v))))))
            for i in range(4):
                g[i] += v[i]*(y-p)
                for j in range(4):
                    h[i][j] += v[i]*v[j]*p*(1-p)
        w = [a+b for a,b in zip(w,solve(h,g))]
    return w


if __name__ == "__main__":
    bundle = sys.argv[1] if len(sys.argv)>1 else ROOT/"bin/libaice-v1.0.zip"
    with tempfile.TemporaryDirectory() as tmp:
        data = list(samples(bundle,tmp))
    w = fit(data[::2])
    scale = 64/max(map(abs,w[:3]))
    weights = [round(a*scale) for a in w[:3]]
    score = lambda x: sum(a*b for a,b in zip(weights,x))
    wrong = sorted((score(x) for x,y in data[::2] if not y),reverse=True)
    limit = wrong[int(FALSE_ANSWERS*len(wrong))]+1
    test = data[1::2]
    print("COVERAGE_WEIGHT, SCORE_WEIGHT, UNKNOWN_WEIGHT, MIN_CONFIDENCE =",*weights,limit)
    for label,wanted in (("correct replies kept",True),("unrelated questions answered",False)):
        group = [score(x)>=limit for x,y in test if y==wanted]
        print(f"{label}: {sum(group)} / {len(group)}")
