"""Build a single-file Colab handoff with the current CE binaries and training sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
name = "libaice-v7"
files = [
    "training/converter.py", "training/semantic.py", "training/calibrate.py",
    "training/generalize.py", "training/language.py", "training/data/curated.json",
    "training/data/word_families.json", "training/data/rank_examples.json",
    "training/data/rank_corrections.json", "training/data/inputs/calibrated.zip",
    "tests/host/qa/fileioc.h", "tests/host/qa/probe.c", "tests/host/qa/calibration.py",
    "src/lib/hypernet.c", "src/lib/aice_pack.h", "src/lib/knowledge.h",
    "src/lib/semantic.h", "src/lib/language.h", "src/lib/snark_math.c",
    "src/libaice.h", "bin/LIBAICE.8xv", "bin/AICHAT.8xp",
]
files.extend("tests/host/qa/"+f+".json" for f in
             ("development","heldout","transfer","fresh","generalization"))
for folder in ("subfields", "concepts"):
    files.extend(p.relative_to(ROOT).as_posix() for p in
                 sorted((ROOT/"training/data"/folder).glob("*.jsonl")))
payload = io.BytesIO()
with ZipFile(payload, "w") as z:
    for filename in files:
        z.writestr(ZipInfo(filename), (ROOT/filename).read_bytes(), compress_type=ZIP_DEFLATED)
raw = payload.getvalue()
digest = hashlib.sha256(raw).hexdigest()
cells = []


def cell(kind, text, **metadata):
    c = dict(cell_type=kind, source=text.splitlines(True), metadata=metadata)
    if kind == "code":
        c.update(outputs=[],execution_count=None)
    cells.append(c)


cell("markdown", """# libaice v7 · LANG and REASON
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
cell("code", '''#@title Install the GPU backend
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
command = [sys.executable, "-u", "training/language.py"]
''')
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
