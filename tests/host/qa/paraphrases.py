"""Compare paraphrases against installed question keys, including abstentions."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"training"))
import converter as conv


def evaluate(probe, bundle, folder, suites=("fresh","transfer","generalization","heldout")):
    result = Counter()
    with ZipFile(bundle) as z:
        for name, info in json.loads(z.read("report.json")).items():
            rows = json.loads(z.read(f"facts/{name}.json"))
            expected = {conv.qa_key(q):conv.qa_ascii(rows[f["index"]-1]["fact"]).decode()
                        for f in info["facts"] for q in [f["question"],*f["aliases"]]}
            cases = []
            for suite in suites:
                data = json.loads((HERE/(suite+".json")).read_text())
                if suite == "heldout":
                    if name != "CYBER":
                        continue
                    pairs = [(q,p) for q,variants in data.items() for p in variants]
                else:
                    pairs = data.get(name,[])
                for original,prompt in pairs:
                    if original is None:
                        cases.append((prompt,None))
                    elif conv.qa_key(original) in expected:
                        cases.append((prompt,expected[conv.qa_key(original)]))
                    else:
                        result["outside index"] += 1
            files = [f"packs/{name}/{name}{i}.8xv" for i in (1,2,3)]
            paths = [z.extract(x,folder) for x in files+["LANG.8xv","REASON.8xv"]]
            prompts = "".join("/new\n"+p+"\n" for p,_ in cases)
            out = subprocess.check_output([probe,*paths],input=prompts,text=True)
            for (_,answer),reply in zip(cases,out.splitlines(),strict=True):
                declined = reply.startswith(("No matching","Several entries"))
                if answer is None:
                    result["abstained" if declined else "false positive"] += 1
                elif reply == answer:
                    result["exact"] += 1
                else:
                    result["missed" if declined else "different answer"] += 1
    return dict(result)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp)/"probe"
        subprocess.run(["cc","-O2","-I",HERE,HERE/"probe.c",ROOT/"src/lib/snark_math.c",
                        "-o",probe],check=True)
        for bundle in sys.argv[1:] or [ROOT/"release/libaice.zip"]:
            print(bundle,evaluate(probe,bundle,tmp))
            print("Additional spot check",evaluate(probe,bundle,tmp,("spotcheck",)))
