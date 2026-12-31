"""Build a single-file Colab handoff with the current CE binaries and training sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
files = [
    "training/full_run.py", "training/converter.py", "training/semantic.py",
    "training/distill_concepts.py", "training/colab/build_subject_packs.py",
    "host/lm/fact_cards.py", "host/qa/fileioc.h", "host/qa/probe.c",
    "lib/hypernet.c", "lib/aice_pack.h", "lib/knowledge.h", "lib/semantic.h",
    "lib/snark_math.c", "src/libaice.h", "bin/LIBAICE.8xv", "chat/bin/AICHAT.8xp",
]
for folder in ("subfields", "concepts"):
    files.extend(p.relative_to(ROOT).as_posix() for p in
                 sorted((ROOT/"training/data"/folder).glob("*.jsonl")))
payload = io.BytesIO()
with ZipFile(payload, "w") as z:
    for name in files:
        z.writestr(ZipInfo(name), (ROOT/name).read_bytes(), compress_type=ZIP_DEFLATED)
raw = payload.getvalue()
digest = hashlib.sha256(raw).hexdigest()
cells = []


def cell(kind, text, **metadata):
    c = dict(cell_type=kind, source=text.splitlines(True), metadata=metadata)
    if kind == "code":
        c.update(outputs=[],execution_count=None)
    cells.append(c)


cell("markdown", """# libaice v6 · Full subject training
Choose **Runtime → Change runtime type → L4 or A100**, then **Run all**.
Authorize Google Drive when prompted. This uses Colab compute and downloads
Qwen2.5 7B Instruct AWQ. All eleven subjects, pilot records, training scripts,
the C test harness and CE binaries are embedded. No repository clone or second upload.

Progress and output live in **My Drive / libaice-v6-full**. Rerun the notebook
to resume. Keep the same notebook version to reuse its run folder.
This distills Qwen into small per-subject classifiers. The teacher stays frozen.""")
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
work = Path("/content/libaice-v6-full")
work.mkdir(exist_ok=True)
''')
cell("code", '''#@title Unpack and verify embedded training files
digest = "''' + digest + '''"
data = base64.b64decode("""\n''' + base64.encodebytes(raw).decode() + '''""")
if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError("Notebook payload checksum mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(work)
run = Path("/content/drive/MyDrive/libaice-v6-full") / digest[:12]
run.mkdir(exist_ok=True,parents=True)
print("Saving to", run)
''',cellView="form")
cell("code", '''#@title Install the GPU backend
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
command = [sys.executable, "-u", "training/full_run.py"]
''')
cell("code", '''#@title Distill all subjects with one GPU model and checkpoint every batch
subprocess.run(command + ["distill", "--run", str(run), "--batch", str(batch)], cwd=work, check=True)
''')
cell("markdown", """### Compile and test the candidate packs
The next cell trains the sparse models, replays the indexed questions through
the C engine and saves a ZIP. It can run separately after editing the draft
JSONL files. Review generated explanations and examples before distribution.
Indexed recall checks cannot verify the accuracy of generated facts.""")
cell("code", '''#@title Build the calculator ZIP on Colab
subprocess.run(command + ["build", "--run", str(run)], cwd=work, check=True)
report = json.loads((run/"report.json").read_text())
print(json.dumps(report, indent=2))
print("Saved", run/"libaice-v6-full.zip")
''')
cell("code", '''#@title Download a copy of the candidate ZIP
from google.colab import files
files.download(str(run/"libaice-v6-full.zip"))
''')
nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
          metadata=dict(accelerator="GPU", colab=dict(gpuType="L4"),
                        kernelspec=dict(display_name="Python 3",language="python",name="python3")))
for item in cells:
    if item["cell_type"] == "code":
        compile("".join(item["source"]), "<cell>", "exec")
target = ROOT/"training/colab/libaice-v6-full-colab.ipynb"
target.write_text(json.dumps(nb,indent=1)+"\n")
print(target, target.stat().st_size, "bytes", digest[:12])
