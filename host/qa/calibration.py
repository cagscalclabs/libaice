"""Replay v6 archives and local calibration through the actual C reader."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"training"))
from calibrate import conv, unpack, preserve_exponents, SOURCE, DEST


def reply(files, questions):
    prompts = "".join(conv.qa_ascii(q).decode()+"\n" for q in questions)
    result = subprocess.run([probe,*files],input=prompts,text=True,check=True,capture_output=True)
    return result.stdout.splitlines()


def replay(files, pairs, label, show=False):
    correct = wrong = declined = 0
    responses = reply(files,[q for q,_ in pairs])
    for (q,a), result in zip(pairs,responses,strict=True):
        if result.startswith(("No matching","Several entries","That detail isn't")):
            declined += 1
            if show:
                print("  declined",q)
        elif a is not None and result == conv.qa_ascii(a).decode():
            correct += 1
        else:
            wrong += 1
            print("  mismatch",label,q,result[:70])
    return correct,wrong,declined


def check(folder, corrections=None):
    results = {}
    def run(label, cases, show=False):
        a = replay(files,cases,label,show)
        results[label] = [i+j for i,j in zip(results.get(label,[0]*3),a)]
    transfer = json.loads(Path(__file__).with_name("transfer.json").read_text())
    fresh = json.loads(Path(__file__).with_name("fresh.json").read_text())
    for path in sorted((ROOT/"training/data/subfields").glob("*.jsonl")):
        name = path.stem
        files = []
        key = name
        while key:
            if len(files) == 16:
                raise ValueError("Invalid shard chain")
            files.append(folder/name/(key+".8xv"))
            key = files[-1].read_bytes()[82:91].split(b"\0")[0].decode()
        labels, canonical = {}, {}
        for q,a in conv.read_pairs(path):
            if corrections is not None:
                a = corrections.get(name,{}).get(q,preserve_exponents(a))
            labels.setdefault(q,a)
            canonical.setdefault(conv.canonical_question(q),(q,a))
        run("indexed", list(canonical.values()))
        mutations = []
        for q,a in canonical.values():
            word = max(conv.qa_key(q)[1],key=len)
            if len(word) < 6:
                continue
            q = conv.qa_ascii(q).decode().lower()
            i = q.index(word)+len(word)//2
            mutations.append((q[:i]+q[i+1:],a))
        run("typo",mutations)
        for label,q in transfer[name]:
            run("transfer" if label else "unrelated",[(q,labels[label] if label else None)], bool(label))
        for label,q in fresh[name]:
            run("fresh" if label else "fresh_unknown", [(q,labels[label] if label else None)])
        if name != "CYBER":
            continue
        for split in ["development","heldout"]:
            cases = json.loads(Path(__file__).with_name(split+".json").read_text())
            for key,queries in cases.items():
                run(split if key!="unknown" else "unknown",[(q,labels.get(key)) for q in queries],key!="unknown")
        replies = reply(files,["what is a firewll","give me an example","why?","how does it work","summary","related"])
        assert replies[0]==labels["What is a firewall?"] and replies[1].startswith("For example")
        assert replies[4]==replies[2]+" "+replies[3] and replies[5].startswith("A WAF")
    print("correct / wrong / declined",results)
    return results


with tempfile.TemporaryDirectory() as tmp:
    probe = Path(tmp)/"probe"
    subprocess.run(["cc","-O2","-Ihost/qa","host/qa/probe.c","lib/snark_math.c","-o",probe],
                   check=True,cwd=ROOT)
    with ZipFile(SOURCE) as archive:
        for path,stream,math_enabled in unpack(archive):
            conv.pack_chain(stream,path.stem,Path(tmp),version=6,enable_math=math_enabled)
    print("Colab weights")
    before = check(Path(tmp)/"shards")
    print("Local weights")
    after = check(DEST/"shards", json.loads((ROOT/"training/data/rank_corrections.json").read_text()))

    assert after["indexed"] == [2768,0,0]
    assert after["typo"][0] >= before["typo"][0] and after["typo"][1] == 0
    for label in ("development","heldout","transfer"):
        assert after[label][0] >= before[label][0] and after[label][1] == 0
    for label in ("unrelated","unknown","fresh_unknown"):
        assert after[label][1] == 0
    assert after["fresh"][0] >= before["fresh"][0] and after["fresh"][1] <= before["fresh"][1]
    (DEST/"validation.json").write_text(json.dumps({
        "columns":["matches","different_answers","declined"],
        "colab_weights":before,"calibrated_weights":after},indent=2)+"\n")
