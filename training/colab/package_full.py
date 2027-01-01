"""Build a single-file Colab handoff with the current CE binaries and training sources."""
import sys
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
tiered = "--v7" not in sys.argv
name = "libaice-v8" if tiered else "libaice-v7"
files = [
    "training/converter.py", "training/semantic.py", "training/calibrate.py",
    "training/generalize.py", "training/language.py", "training/data/curated.json",
    "training/data/word_families.json", "training/data/rank_examples.json",
    "training/data/rank_corrections.json", "training/data/inputs/calibrated.zip",
    "tests/host/qa/fileioc.h", "tests/host/qa/probe.c", "tests/host/qa/calibration.py",
    "src/lib/rank.h","src/lib/train.h","src/lib/actions.h", "src/lib/intent.h", "src/lib/intent_weights.h",
    "src/lib/levels.h", "src/lib/level_reply.h", "src/lib/hypernet.c", "src/lib/aice_pack.h", "src/lib/knowledge.h",
    "src/lib/semantic.h", "src/lib/language.h", "src/lib/snark_math.c",
    "src/libaice.h", "bin/LIBAICE.8xv", "bin/AICHAT.8xp",
]
files.extend("tests/host/qa/"+f+".json" for f in
             ("development","heldout","transfer","fresh","generalization"))
for folder in ("subfields", "concepts"):
    files.extend(p.relative_to(ROOT).as_posix() for p in
                 sorted((ROOT/"training/data"/folder).glob("*.jsonl")))
if tiered:
    files = [f for f in files if not f.startswith("training/data/") and
             not f.endswith((".json", "calibration.py"))]
    files.extend(["training/context.py","training/data/aspects.json","training/capacity.py","training/data/word_families.json","tests/host/qa/paraphrases.py"])
    files.extend("tests/host/qa/"+suite+".json" for suite in ("fresh","transfer","generalization","heldout","spotcheck"))
    for folder in ("subfields","concepts"):
        files.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/"training/data"/folder).glob("*.jsonl")))
    files.extend(["training/data/inputs/colab-v8.zip","training/actions.py","training/data/actions.json","training/data/shared_words.json","training/levels.py","training/data/triggers.json","training/data/definitions.json","training/data/curated.json","training/import_v7.py",
                  "training/reason_preview.py"])
payload = io.BytesIO()
with ZipFile(payload, "w") as z:
    for filename in files:
        z.writestr(ZipInfo(filename), (ROOT/filename).read_bytes(), compress_type=ZIP_DEFLATED)
raw = payload.getvalue()
digest = hashlib.sha256(raw).hexdigest()
cells = []


def cell(kind, text, **metadata):
    if tiered:
        text = text.replace("libaice-v7","libaice-v8").replace("training/language.py","training/levels.py")
        text = text.replace('batch = 128 if "A100" in gpu else 64','batch = 8 if "A100" in gpu else 4')
        if "run = Path(" in text:
            text = text.replace("run.mkdir(exist_ok=True,parents=True)", """# Existing v8 runs use the same fact and link formats.
previous = run.parent / "4f66d70c4c2c"
if previous.is_dir():
    run = previous
    print("Resuming compatible v8 checkpoints", run)
else:
    run = run.parent / "full-v8"
run.mkdir(exist_ok=True,parents=True)""")
    c = dict(cell_type=kind, source=text.splitlines(True), metadata=metadata)
    if kind == "code":
        c.update(outputs=[],execution_count=None)
    cells.append(c)


cell("markdown", """# libaice v1.0 · Engine revision v8 · Progressive subject packs
The v8 filename identifies the engine and its training checkpoints.
The result is a retrieval model made of small quantized classifiers that select
stored facts. Qwen is the offline teacher and does not run on the calculator.
Choose L4 or A100 and run all cells. Allow Drive access for resumable checkpoints.
Keep `reuse_bank` enabled to start with all 11 subject banks and supplemental
answers. Uncheck it only to regenerate facts and links. The plan cell counts
missing jobs before Qwen starts. Pass 3 uses the same GPU model for intent
and per-answer paraphrases. Resume with the same settings after interruptions.
The last stages train and pack LANG, REASON and all 33 subject levels on CPU.
Each targets 64,000 payload bytes, using up to the last complete weight record.
Qwen2.5 7B Instruct AWQ generates each subject overview and syllabus units in
pass 1. Each array in **facts/** contains only fact and level. Pass 2 indexes
questions and supporting facts in **links/**. Review the lists before use.
After changing a fact array, rerun pass 2 to refresh its links.
The output includes all 11 subjects, LANG, optional REASON and the CE binaries.
""" if tiered else """# libaice v7 · LANG and REASON
Select an L4 or A100, run all cells and connect Google Drive. All eleven
calibrated subject packs, sources, tests and calculator binaries are embedded.
Qwen2.5 7B Instruct AWQ proposes source spans and generic question patterns.
Accepted spans reference the original text. Repeated patterns train the optional
REASON table. Basic LANG rules are fixed. Checkpoints are stored by answer hash
in the cards folder on Drive. Review the generated cards and QA report before use.
""")
cell("code", '''#@title Check the cloud GPU and connect Drive
from pathlib import Path
import base64, hashlib, io, json, subprocess, sys, zipfile
from google.colab import drive
gpu, memory = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
    "--format=csv,noheader,nounits"], text=True).splitlines()[0].split(",")
if "L4" not in gpu and "A100" not in gpu:
    raise RuntimeError("Choose an L4 or A100 GPU in Colab and reconnect.")
batch = 128 if "A100" in gpu else 64
print(gpu, memory, "MiB, batch", batch)
drive.mount("/content/drive")
work = Path("/content/libaice-v7")
work.mkdir(exist_ok=True)
''')
cell("code", '''#@title Unpack and verify embedded training files
digest = "''' + digest + '''"
data = base64.b64decode("""\n''' + base64.encodebytes(raw).decode() + '''""")
if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError("Notebook payload checksum mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(work)
run = Path("/content/drive/MyDrive/libaice-v7") / digest[:12]
run.mkdir(exist_ok=True,parents=True)
print("Saving to", run)
''',cellView="form")
if not tiered:
    cell("code", '''#@title Install the GPU backend
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
command = [sys.executable, "-u", "training/language.py"]
''')
else:
    cell("code", '''#@title Install the GPU backend and enable live logs
from collections import deque
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
print(sys.version)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
command = [sys.executable, "-u", "training/levels.py"]

def run_stage(stage):
    argv = command + [stage, "--run", str(run), "--batch", str(batch)]
    if stage in ("train","plan") and not reuse_bank:
        argv.append("--fresh")
    log = run / (stage + ".log")
    tail = deque(maxlen=35)
    print("Logging to", log, flush=True)
    with log.open("a", encoding="utf-8") as stream:
        print("Starting", stage, "batch", batch, file=stream, flush=True)
        with subprocess.Popen(argv, cwd=work, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                    tail.append(line)
                status = child.wait()
            except BaseException:
                child.terminate()
                raise
    if status:
        raise RuntimeError(f"{stage} failed with exit {status}. Full log: {log}\\n" + "".join(tail))
''')
if tiered:
    cell("code", '''#@title Pass 1 · Generate ranked fact arrays
reuse_bank = True #@param {type:"boolean"}
if not reuse_bank:
    run_stage("facts")
from collections import Counter
for path in ([] if reuse_bank else sorted((run/"facts").glob("*.json"))):
    rows = json.loads(path.read_text())
    print(path.stem, dict(sorted(Counter(row["level"] for row in rows).items())))
print("Reusing the embedded knowledge bank" if reuse_bank else f"Review arrays in {run / 'facts'}")
''')
    cell("markdown", """### Optional review before pass 2
Pause here to edit the per-subject arrays in Drive. Use exactly
`[{"fact":"A self-contained fact.","level":1}]` with integer levels 1, 2 and 3.
Keep a substantial bank of distinct facts in every level. The compiler will
report any shortage of distinct associations needed to fill a level.
Pass 2 uses the array order as
one-based source IDs. Edited subjects receive new checkpoints.""")
    cell("code", '''#@title Pass 2 · Generate lookup questions and supporting fact IDs
if not reuse_bank:
    run_stage("links")
run_stage("plan")
''')
    cell("code", """#@title Pass 3 · Train on all answers and intents with a single Qwen session
run_stage("train")
""")
    cell("markdown", """### Build and replay the three levels
Each subject requires level 1. Levels 2 and 3 can be added independently.
Check the indexed recall counts and omissions below. The full fact arrays stay
in the ZIP even if a level exceeds the AppVar capacity. Review report.json
and edit the Drive checkpoints before distribution. Replay cannot check truth.""")
    cell("code", '''#@title Compile all levels and test the production C reader
run_stage("import" if reuse_bank else "build")
archive = run/"libaice-v8.zip"
with zipfile.ZipFile(archive) as z:
    sizes = {n:len(z.read(n))-76 for n in z.namelist()
             if n.endswith(".8xv") and n != "LIBAICE.8xv"}
    assert len(sizes)==35 and all(63995<=v<=64000 for v in sizes.values())
    print("Validated 35 AppVar payloads",min(sizes.values()),"to",max(sizes.values()),"bytes")
    report = json.loads(z.read("report.json"))
    for name,meta in report.items():
        print(name,"answers",sum(meta["counts"]),"held-out matches / tested",
              meta.get("heldout_recall",{}).get("123",[0,0]))
    tested = sum(m.get("heldout_recall",{}).get("123",[0,0])[1] for m in report.values())
    print("Answers with held-out tests",tested,"of",sum(sum(m["counts"]) for m in report.values()))
    if tested < sum(sum(m["counts"]) for m in report.values()):
        print("Some facts have no unique holdout. Review train.log and report.json for coverage.")
    if not tested:
        raise RuntimeError("No semantic holdouts. Check train.log and resume pass 3.")
print("Independent wording check")
print(subprocess.check_output([sys.executable,"tests/host/qa/paraphrases.py",str(archive)],cwd=work,text=True))
''')
else:
    cell("code", '''#@title Distill all subjects with one GPU model and checkpoint every batch
subprocess.run(command + ["distill", "--run", str(run), "--batch", str(batch)], cwd=work, check=True)
''')
    cell("markdown", """### Compile and test all subjects
The host C engine checks archived v7 packs with and without REASON.
The archive contains the CE library, client, LANG, REASON, subjects and reports.
Run these remaining cells again after editing generated cards.
""")
    cell("code", '''#@title Build the calculator ZIP on Colab
subprocess.run(command + ["build", "--run", str(run)], cwd=work, check=True)
subprocess.run([sys.executable,"tests/host/qa/calibration.py",str(run)],cwd=work,check=True)
subprocess.run(command + ["bundle","--run",str(run)],cwd=work,check=True)
report = json.loads((run/"report.json").read_text())
print(json.dumps(report, indent=2))
print("Saved", run/"libaice-v7.zip")
''')
cell("code", '''#@title Download a copy of the candidate ZIP
from google.colab import files
files.download(str(run/"libaice-v7.zip"))
''')
nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
          metadata=dict(accelerator="GPU", colab=dict(gpuType="L4"),
                        kernelspec=dict(display_name="Python 3",language="python",name="python3")))
for item in cells:
    if item["cell_type"] == "code":
        compile("".join(item["source"]), "<cell>", "exec")
target = ROOT/f"training/colab/{name}-colab.ipynb"
target.write_text(json.dumps(nb,indent=1)+"\n")
print(target, target.stat().st_size, "bytes", digest[:12])
