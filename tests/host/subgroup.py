"""Copy a TI group file keeping only the named variables.

    python3 tests/host/subgroup.py clibs.8xg out.8xg LibLoad FILEIOC

CEmu's test ROM has little free archive: the full clibs group (37 KB) plus a
large library no longer fits, and the program then silently fails to start.
"""
import sys
from pathlib import Path


def subgroup(data: bytes, keep: set[bytes]) -> bytes:
    body, out, i = data[55:-2], bytearray(), 0
    while i < len(body):
        head = int.from_bytes(body[i:i + 2], "little")
        size = int.from_bytes(body[i + 2:i + 4], "little")
        entry = body[i:i + 2 + head + 2 + size]
        if body[i + 5:i + 13].rstrip(b"\0") in keep:
            out += entry
        i += len(entry)
    return data[:53] + len(out).to_bytes(2, "little") + out + (sum(out) & 0xFFFF).to_bytes(2, "little")


if __name__ == "__main__":
    src, dst, *names = sys.argv[1:]
    data = subgroup(Path(src).read_bytes(), {n.encode() for n in names})
    Path(dst).write_bytes(data)
