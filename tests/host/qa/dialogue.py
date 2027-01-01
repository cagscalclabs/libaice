"""Score multi-turn chats. Each turn has a pattern that a correct reply must match.

A null pattern marks a turn outside the pack, where only a decline is correct.
Patterns are checked against the fact bank, so a failure always means that an
available answer was not reached. With -m, fewer correct follow-ups fail the run.
Run: dialogue.py [-v] [-s suite] [-m minimum] [bundle.zip]
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DECLINES = ("No matching", "Several entries", "Ask about", "No supporting", "That detail",
            "No indexed", "Nothing indexed", "Name two")


def chat(probe, paths, prompts):
    out = subprocess.run([probe, *paths], input="".join(p+"\n" for p in prompts),
                         text=True, capture_output=True, check=True).stdout
    return out.splitlines()


def evaluate(probe, bundle, folder, suite="development", verbose=False):
    score = dict(opening=[0, 0], follow_up=[0, 0], declined=0, wrong=0, off_topic=[0, 0])
    data = json.loads((HERE/f"dialogue_{suite}.json").read_text())
    with ZipFile(bundle) as z:
        for name, chats in data.items():
            facts = [r["fact"] for r in json.loads(z.read(f"facts/{name}.json"))]
            files = [f"packs/{name}/{name}{i}.8xv" for i in (1, 2, 3)]
            paths = [z.extract(f, folder) for f in files+["LANG.8xv", "REASON.8xv"]]
            for turns in chats:
                replies = chat(probe, paths, [p for p, _ in turns])
                for i, ((prompt, pattern), reply) in enumerate(zip(turns, replies, strict=True)):
                    declined = reply.startswith(DECLINES)
                    if pattern is None:
                        ok = declined
                        score["off_topic"][0] += ok
                        score["off_topic"][1] += 1
                    else:
                        if not any(re.search(pattern, f, re.I) for f in facts):
                            raise ValueError(f"No {name} fact can satisfy {prompt!r}")
                        ok = not declined and bool(re.search(pattern, reply, re.I))
                        row = score["follow_up" if i else "opening"]
                        row[0] += ok
                        row[1] += 1
                        if not ok:
                            score["declined" if declined else "wrong"] += 1
                    if verbose:
                        print(f"{'  ' if ok else 'X '}{name}: {prompt} | {reply}")
                if verbose:
                    print()
    return score


def compile_probe(folder):
    probe = Path(folder)/"probe"
    subprocess.run(["cc", "-O2", "-I", HERE, HERE/"probe.c", ROOT/"src/lib/snark_math.c",
                    "-o", probe], check=True)
    return probe


if __name__ == "__main__":
    args = sys.argv[1:]
    verbose = "-v" in args
    suites = [args[i+1] for i, a in enumerate(args) if a == "-s"] or ["development", "reserved"]
    bundles = [a for a in args if a.endswith(".zip")] or [ROOT/"release/libaice.zip"]
    minimum = int(args[args.index("-m")+1]) if "-m" in args else 0
    with tempfile.TemporaryDirectory() as tmp:
        probe = compile_probe(tmp)
        for bundle in bundles:
            for suite in suites:
                score = evaluate(probe, bundle, tmp, suite, verbose)
                print(suite, score)
                if score["follow_up"][0] < minimum:
                    sys.exit(f"{suite}: fewer than {minimum} correct follow-ups")
