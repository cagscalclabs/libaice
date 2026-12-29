"""Read timing samples from CEmu's diagnostic hash dump after a passing run."""
import json
from pathlib import Path
import statistics
import struct
import subprocess
from export_cases import vectors

folder = Path("proof/bin")
config = json.loads((folder / "autotest.json").read_text())
rows = list(vectors())
size = (len(rows) + 1) * 4
marker = config["hashes"]["1"]
marker.update(start=hex(int(marker["start"], 16) - size), size=str(size + 13),
              expected_CRCs=["00000000"], description="Diagnostic timing dump")
# CEmu only dumps the requested memory region on a hash mismatch.
path = folder / "timing.json"
path.write_text(json.dumps(config))
dump = folder / "failure_hash1_num1_dump.bin"
dump.unlink(missing_ok=True)
run = subprocess.run(["cemu-autotester", "-d", str(path)], capture_output=True, text=True)
if not dump.exists():
    raise SystemExit(run.stdout + run.stderr)
data = dump.read_bytes()
if not data.endswith(b"AIPROOF PASS\0") or len(data) != size + 13:
    raise SystemExit("CEmu timing run did not pass")
samples = struct.unpack(f"<{len(rows)+1}I", data[:-13])
if not min(samples):
    raise SystemExit("Timer did not advance")
print(f"{len(samples)} CEmu CPU tick samples including timer read overhead")
print(f"median {statistics.median(samples)}, maximum {max(samples)}, 160-byte miss {samples[-1]}")
