"""Exercise the production reader with archived questions and synthetic shards."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
import converter as conv


def ask(files, prompts):
    result = subprocess.run([probe, *files], input="".join(q+"\n" for q in prompts),
                            text=True, capture_output=True, check=True)
    replies = result.stdout.splitlines()
    assert len(replies) == len(prompts)
    return replies


v6 = "--v6" in sys.argv

with tempfile.TemporaryDirectory() as temp:
    probe = Path(temp) / "probe"
    subprocess.run(["cc", "-O2", "-Itests/host/qa", "tests/host/qa/probe.c", "src/lib/snark_math.c", "-o", probe],
                   cwd=ROOT, check=True)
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
