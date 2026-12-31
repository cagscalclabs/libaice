#!/usr/bin/env python3
"""Decode C/LLVM octal & backslash escapes in fasmg `db "..."` lines emitted by ce-libify."""
import re
import sys
from pathlib import Path

DB_STR_RE = re.compile(r'^(\s*)db\t"((?:[^"\\]|\\.)*)"\s*$')

SIMPLE_ESC = {
    "a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13,
    '"': 34, "'": 39, "\\": 92,
}


def decode_c_str(raw: str) -> bytes:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ord(ch))
            i += 1
            continue
        i += 1
        if i >= n:
            break
        esc = raw[i]
        if esc in SIMPLE_ESC:
            out.append(SIMPLE_ESC[esc])
            i += 1
        elif "0" <= esc <= "7":
            j = i
            while j < n and j < i + 3 and "0" <= raw[j] <= "7":
                j += 1
            out.append(int(raw[i:j], 8) & 0xFF)
            i = j
        elif esc == "x":
            j = i + 1
            while j < n and j < i + 3 and raw[j] in "0123456789abcdefABCDEF":
                j += 1
            out.append(int(raw[i + 1:j], 16) & 0xFF)
            i = j
        else:
            out.append(ord(esc))
            i += 1
    return bytes(out)


def fmt_fasmg_db(indent: str, data: bytes) -> str:
    parts = []
    run = []
    for b in data:
        if 32 <= b <= 126 and b != 34:  # printable ASCII except '"'
            run.append(chr(b))
        else:
            if run:
                parts.append('"' + "".join(run) + '"')
                run.clear()
            parts.append(str(b))
    if run:
        parts.append('"' + "".join(run) + '"')
    return f"{indent}db\t" + ", ".join(parts) if parts else f"{indent}db\t0"


def main():
    path = Path(sys.argv[1])
    lines = path.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    changed = 0
    out_lines = []
    for line in lines:
        m = DB_STR_RE.match(line)
        if m and "\\" in m.group(2):
            data = decode_c_str(m.group(2))
            out_lines.append(fmt_fasmg_db(m.group(1), data))
            changed += 1
        else:
            out_lines.append(line)
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8", errors="surrogateescape")
    print(f"[fix_libify_asm] fixed {changed} db string line(s) in {path}")


if __name__ == "__main__":
    main()
