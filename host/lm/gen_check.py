"""Decode gentest's result block from CEmu's deliberate hash-miss dump."""
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).parents[2]
d = (ROOT / "gentest/bin/failure_hash1_num1_dump.bin").read_bytes()
if not d.endswith(b"AIGEN DONE\0"):
    raise SystemExit("gentest did not finish")
status, cycles, steps, logits = struct.unpack("<4I", d[:16])
start, case, code = d[16], d[17], d[18]
reply = d[20:532].split(b"\0")[0].decode("ascii", "replace")
state = list(struct.unpack("<440b", d[532:972]))
prof = struct.unpack("<8I", d[972:1004])
if any(prof):
    names = ["tables", "rows", "row scaling", "gates", "logit assembly", "sampling", "tokenizer", "piece lookup"]
    total = sum(prof)
    for name, c in sorted(zip(names, prof), key=lambda x: -x[1]):
        print(f"  {name:15s} {c:11d} cycles  {100 * c / max(1, cycles):5.1f}%")
    print(f"  {'(other)':15s} {cycles - total:11d} cycles")
if status & 2:
    raise SystemExit(f"ai_GenStart failed with {start}")
print(f"{cycles} cycles for {steps} steps and {logits} logit passes; "
      f"about {cycles / (steps + logits) / 48e3:.0f} ms per step+logits at 48 MHz")
if not status & 1:
    print(f"UNFINISHED: stopped after case {d[17] if d[17] != 255 else '?'}; last reply {reply!r}")
    sys.exit(1)
if status & (1 << 30):
    print("FAIL: a bad subject pack was accepted")
    status &= ~(1 << 30)
    if status == 1:
        sys.exit(1)
if status & (1 << 31):
    print(f"FAIL: save/load round trip, code {d[19]}")
    status &= ~(1 << 31)
    if status == 1:
        sys.exit(1)
if status == 1:
    print("PASS: every reply and hidden state matches host/lm/intref.py; save/load round trip too")
    sys.exit(0)
print(f"FAIL status {status:#x}: case {case}, reply code {code}")
print(f"CE reply: {reply!r}")
print(f"CE state: {state[:16]} ...")
sys.exit(1)
