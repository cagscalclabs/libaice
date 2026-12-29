"""Decode the AIBENCH result block that CEmu dumps on its deliberate hash miss."""
import struct
d = open("bench/bin/failure_hash1_num1_dump.bin", "rb").read()
if not d.endswith(b"AIBENCH DONE\0"):
    raise SystemExit("benchmark did not finish")
ok, i4r, i4f, tb, tr, tf, b4, bt = struct.unpack("<8I", d[:32])
if ok != 1:
    raise SystemExit(f"kernel check failed, status {ok}")
w, wt = 384*128, 384*130
print(f"int4 MLT   RAM {i4r/w:6.2f}  archive {i4f/w:6.2f} cycles/weight, {b4} bytes")
print(f"ternary    RAM {tr/wt:6.2f}  archive {tf/wt:6.2f} cycles/weight, {bt} bytes, "
      f"plus {tb} cycles per 130-input table build")
