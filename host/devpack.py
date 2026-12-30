"""Turn an unsigned format 3 subject pack into a signed dev pack.

    python3 host/devpack.py IN.bin OUT.bin --flags N --key-id K --key KEY.pem

The body gets the capability flags and key ID and a new CRC-32, then
OpenSSL signs it with ML-DSA-44 under the context string libaice-dev-pack-v1
(OpenSSL asks for the key's passphrase itself). Wrap OUT.bin with convbin.
Flags (PACKFORMAT.md): 1 raw input, 2 numerals, 4 answer requests, 8 no hint
limit; the rest are reserved and refused by the library.
"""
import argparse
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

CTX = "libaice-dev-pack-v1"
SIG_LEN = 2420


def sign(body, key):
    with tempfile.TemporaryDirectory() as d:
        msg, sig = os.path.join(d, "m"), os.path.join(d, "s")
        Path(msg).write_bytes(body)
        subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(key), "-rawin", "-in", msg,
                        "-pkeyopt", "context-string:" + CTX, "-out", sig], check=True)
        s = Path(sig).read_bytes()
    assert len(s) == SIG_LEN
    return s


def dev_body(pack, flags, key_id):
    """Body of the educational pack `pack` with flags and key ID set."""
    if pack[:6] != b"LAIP\x03\x00":
        raise ValueError("not an unsigned format 3 subject pack")
    if flags & ~0x0F:
        raise ValueError("reserved capability flags")
    body = bytearray(pack[6:])
    body[3:5] = struct.pack("<H", flags)
    body[5] = key_id
    body[-4:] = struct.pack("<I", zlib.crc32(body[:-4]))
    return bytes(body)


def dev_pack(pack, flags, key_id, key, body=None):
    body = dev_body(pack, flags, key_id) if body is None else body
    return b"LAIP\x03\x01" + sign(body, key) + body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--flags", type=int, default=0)
    ap.add_argument("--key-id", type=int, default=0)
    ap.add_argument("--key", required=True, help="ML-DSA-44 private key (PEM); never commit it")
    a = ap.parse_args()
    out = dev_pack(Path(a.inp).read_bytes(), a.flags, a.key_id, a.key)
    if len(out) > 65500:
        raise SystemExit(f"{len(out)} bytes: over the 65,500-byte AppVar limit")
    Path(a.out).write_bytes(out)
    print(f"{a.out}: {len(out)} bytes, flags {a.flags}, key {a.key_id}")


if __name__ == "__main__":
    main()
