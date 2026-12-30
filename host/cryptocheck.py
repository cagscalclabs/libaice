"""Compare cryptotest's CE results (CEmu hash-miss dump) with hashlib and
the ML-DSA-44 vectors' expected outcomes (host/mldsavec.py)."""
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1] / "cryptotest/bin"
d = (ROOT / "failure_hash1_num1_dump.bin").read_bytes()
if not d.endswith(b"CRYPTO DONE\0"):
    raise SystemExit("cryptotest did not finish")
data = bytes((i * 7 + 3) & 255 for i in range(600))
want = [hashlib.shake_128(b"").digest(32), hashlib.shake_256(b"").digest(32),
        hashlib.shake_128(data).digest(320), hashlib.shake_256(data[:136]).digest(320)]
fail = 0
bad = [i for i, w in enumerate(want) if d[i * 320:i * 320 + len(w)] != w]
print("SHAKE128/256: " + ("match hashlib" if not bad else f"FAIL cases {bad}"))
fail += bool(bad)

MAXVEC = 32
o = 4 * 320
n = d[o]
res = d[o + 1:o + 1 + MAXVEC]
ticks = struct.unpack("<" + "I" * MAXVEC, d[o + 1 + MAXVEC:o + 1 + MAXVEC + 4 * MAXVEC])
vecs = json.load(open(ROOT / "mdvec.json"))["vectors"]
if n != len(vecs):
    print(f"ML-DSA: FAIL ran {n} of {len(vecs)} vectors (0xEE = AppVar missing): {list(res[:n])}")
    fail += 1
for i, (ok, desc) in enumerate(vecs[:n]):
    got = res[i] == 0
    mark = "ok  " if got == ok and res[i] in (0, 6) else "FAIL"
    fail += mark == "FAIL"
    print(f"  {mark} {'valid' if got else 'reject'} {ticks[i] / 32768:6.2f} s  {desc}")
print("PASS" if not fail else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
