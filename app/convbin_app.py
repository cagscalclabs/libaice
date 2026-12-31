#!/usr/bin/env python3
"""Run convbin, then clear the TI-OS launch-copy fields of an 8ek app header.

Adapted from lwip-ce/tools/build/scripts/convbin_app.py.
Prevents TI-OS from copying .hot_q2.reloc into 0xD1787C on app launch.
"""
import subprocess
import sys

MARKER = b"eZ8"
CODE_OFFSET = 0x12
DATA_OFFSET = 0x15
DATA_SIZE = 0x18
CODE_OFFSET_COPY = 0x1B
SEARCH_LIMIT = 0x400


def u24(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 3], "little")


def clear_launch_copy(path: str) -> None:
    data = bytearray(open(path, "rb").read())
    meta = data.find(MARKER, 0, SEARCH_LIMIT)
    if meta < 0:
        sys.exit(f"convbin_app: no app metadata in {path}")
    if u24(data, meta + CODE_OFFSET) != u24(data, meta + CODE_OFFSET_COPY):
        sys.exit(f"convbin_app: unexpected app metadata layout in {path}")
    size = u24(data, meta + DATA_SIZE)
    if size == 0:
        return
    data[meta + DATA_OFFSET:meta + DATA_OFFSET + 3] = bytes(3)
    data[meta + DATA_SIZE:meta + DATA_SIZE + 3] = bytes(3)
    open(path, "wb").write(data)
    print(f"[convbin_app] cleared {size}-byte TI-OS launch copy in {path}")


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit("usage: convbin_app.py <convbin> <args...>")
    convbin, args = sys.argv[1], sys.argv[2:]
    result = subprocess.run([convbin, *args])
    if result.returncode:
        return result.returncode
    formats = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg in ("-k", "--oformat")]
    outputs = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg in ("-o", "--output")]
    if "8ek" in formats:
        for path in outputs:
            clear_launch_copy(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
