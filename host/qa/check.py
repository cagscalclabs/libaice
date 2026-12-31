"""Exercise the production reader with archived questions and synthetic shards."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import converter as conv


def ask(files, prompts):
    result = subprocess.run([probe, *files], input="".join(q+"\n" for q in prompts),
                            text=True, capture_output=True, check=True)
    replies = result.stdout.splitlines()
    assert len(replies) == len(prompts)
    return replies


def evaluate(pack, cases):
    source = ROOT / "training/data/subfields/CYBER.jsonl"
    answers = {}
    for q, a in conv.read_pairs(source):
        answers.setdefault(q, conv.qa_ascii(a).decode())
    data = json.loads(Path(__file__).with_name(cases).read_text())
    hits = wrong = false = total = 0
    for label, questions in data.items():
        for question, reply in zip(questions, ask([pack], questions)):
            declined = reply.startswith(("No matching", "Several entries"))
            if label == "unknown":
                false += not declined
            else:
                total += 1
                hits += reply == answers[label]
                wrong += not declined and reply != answers[label]
            if not declined and reply != answers.get(label):
                print("  mismatch", question, "=>", reply[:75])
    print(cases, hits, "/", total, "correct,", wrong, "wrong,", false, "/", len(data["unknown"]), "false positives")
    return hits, wrong, false


v6 = "--v6" in sys.argv
packs = ROOT / "training/out"
if v6:
    packs /= "v6"

with tempfile.TemporaryDirectory() as temp:
    probe = Path(temp) / "probe"
    subprocess.run(["cc", "-O2", "-Ihost/qa", "host/qa/probe.c", "lib/snark_math.c", "-o", probe],
                   cwd=ROOT, check=True)
    total = matched = 0
    typo_hits = typo_total = typo_wrong = 0
    for path in sorted((ROOT / "training/data/subfields").glob("*.jsonl")):
        canonical = {}
        for q, a in conv.read_pairs(path):
            canonical.setdefault(conv.canonical_question(q), (q, a))
        pairs = list(canonical.values())
        pack = packs / (path.stem+".8xg")
        replies = ask([pack], [conv.qa_ascii(q).decode() for q, _ in pairs])
        correct = 0
        for (q, a), reply in zip(pairs, replies):
            if reply == conv.qa_ascii(a).decode():
                correct += 1
            elif not reply.startswith("Several entries"):
                raise AssertionError((q, reply))
        # Delete one interior character in the longest searchable word.
        mutations = []
        for q, a in pairs:
            term = max(conv.qa_key(q)[1], key=len)
            if len(term) < 6:
                continue
            q = conv.qa_ascii(q).decode().lower()
            i = q.index(term) + len(term)//2
            mutations.append((q[:i]+q[i+1:], conv.qa_ascii(a).decode()))
        for (mutation, expected), actual in zip(mutations, ask([pack], [q for q, _ in mutations])):
            typo_total += 1
            typo_hits += actual == expected
            if actual != expected and not actual.startswith(("Several entries", "No matching")):
                print("Typo", mutation, "=>", actual[:90])
            typo_wrong += actual != expected and not actual.startswith(("Several entries", "No matching"))
        total += len(pairs)
        matched += correct
        print(path.stem, correct, "/", len(pairs))
    print("Total", matched, "/", total)

    assert total == matched
    print("Deletion cases", typo_hits, "/", typo_total, "wrong replies", typo_wrong)
    cyber = packs / "CYBER.8xg"
    dev = evaluate(cyber, "development.json")
    evaluation = evaluate(cyber, "heldout.json")
    if v6:
        assert dev == (15, 0, 0) and evaluation == (14, 0, 0)
        prompts = ["How does a firewall work?", "Give me an example", "why?", "summary", "related"]
        a, b, c, d, e = ask([cyber], prompts)
        assert a.startswith("It checks") and b.startswith("For example") and c.startswith("A firewall")
        assert d == c+" "+a and e.startswith("A WAF")
    assert typo_wrong == 0 and typo_hits >= 0.95 * typo_total
    legacy = ROOT / "training/out/SNARK.8xg"
    if legacy.exists():
        ask([legacy], [])  # legacy initialization
    assert ask([packs / "ALGEBRA.8xg"], ["2+3"])[0].startswith("5")
    cyber = packs / "CYBER.8xg"
    questions = ["What is a "+s+"?" for s in
                 ["firewll", "firewall", "fireawll", "firewaall", "firewoll", "firewal"]]
    assert all(r.startswith("A firewall monitors") for r in ask([cyber], questions))
    assert ask([cyber], ["what is an aardvark"])[0].startswith("No matching")
    data = [("topic "+str(i), "Answer "+str(i)+"! "+"long text "*20) for i in range(100)]
    stream, _ = conv.compile_qa(data, "TEST", "")
    for size in (512, 513, 521):
        _, files = conv.pack_chain(stream, "TEST", Path(temp), version=5,
                                         max_part_bytes=size)
        assert ask(files, [q for q, _ in data]) == [a.strip() for _, a in data]

    if v6:
        from semantic import ConceptModel
        for size in (512, 517):
            model = ConceptModel([dict(prompt="topic 0", paraphrases=["quantum rainbow"],
                                       example="A test example.")])
            stream, _ = conv.compile_qa(data, "TEST", "", model=model)
            _, files = conv.pack_chain(stream, "TEST", Path(temp), version=6,
                                       max_part_bytes=size)
            assert ask(files, ["quantum rainbow", "example"]) == [data[0][1].strip(), "A test example."]

    # A real >64 KiB stream, including answer offsets past the first segment.
    large = [("entry "+str(i), "entry "+str(i)+" "+str(i*i)*12) for i in range(3000)]
    stream, _ = conv.compile_qa(large, "LARGE", "", model=ConceptModel([]) if v6 else None)
    group, files = conv.pack_chain(stream, "LARGE", Path(temp), version=6 if v6 else 5)
    assert group is None and len(files) > 1
    assert ask(files, [large[-1][0]]) == [large[-1][1]]
