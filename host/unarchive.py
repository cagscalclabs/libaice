"""Copy a .8xv with its archived flag cleared, so CEmu keeps it in RAM.

The test ROM's archive has limited free space; with the library at ~32 KB
plus six ~52 KB packs, archived transfers stop the test program launching.
Usage: python3 host/unarchive.py IN.8xv OUT.8xv
"""
import sys

data = bytearray(open(sys.argv[1], "rb").read())
FLAG = 0x45   # var entry: header length, data length, type, name[8], version, flag
if data[FLAG] not in (0, 0x80):
    raise SystemExit(f"{sys.argv[1]}: unexpected var header")
data[FLAG] = 0
data[-2:] = (sum(data[0x37:-2]) & 0xFFFF).to_bytes(2, "little")
open(sys.argv[2], "wb").write(data)
