"""ML-DSA-44 verify vectors for cryptotest: NIST ACVP sigVer (pure, external
interface, from lwip-ce's fixture) plus signatures made with a throwaway
OpenSSL key under libaice's dev-pack context string.

    python3 host/mldsavec.py OUTDIR    -> OUTDIR/MDVEC1.8xv ..., OUTDIR/mdvec.json

AppVar: count, then per vector: expect, mlen (2), clen, pk, sig, ctx, msg.
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FIXTURE = Path.home() / "CEdev/source/lwip-ce/tests/host/mldsa44/acvp_mldsa44.json.gz"
CTX = b"libaice-dev-pack-v1"
LIMIT = 45000


def openssl_vectors():
    out = []
    with tempfile.TemporaryDirectory() as d:
        key, pub = os.path.join(d, "k.pem"), os.path.join(d, "p.der")
        subprocess.run(["openssl", "genpkey", "-algorithm", "ML-DSA-44", "-out", key], check=True)
        subprocess.run(["openssl", "pkey", "-in", key, "-pubout", "-outform", "DER", "-out", pub], check=True)
        pk = Path(pub).read_bytes()[-1312:]
        for n, msg in enumerate([bytes(range(256)) * 2, os.urandom(1999), b""]):
            m = os.path.join(d, f"m{n}")
            s = os.path.join(d, f"s{n}")
            Path(m).write_bytes(msg)
            subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", key, "-rawin", "-in", m,
                            "-pkeyopt", "context-string:" + CTX.decode(), "-out", s], check=True)
            sig = Path(s).read_bytes()
            out.append((True, pk, sig, CTX, msg, f"openssl {len(msg)} bytes"))
            if n == 0:
                out.append((False, pk, sig, b"", msg, "openssl, empty context"))
                bad = bytearray(msg)
                bad[7] ^= 1
                out.append((False, pk, sig, CTX, bytes(bad), "openssl, message bit flipped"))
    return out


def acvp_vectors():
    d = json.load(gzip.open(FIXTURE))
    out = []
    for g in d["sigVer"]["testGroups"]:
        if (g["parameterSet"], g.get("preHash"), g["signatureInterface"]) != ("ML-DSA-44", "pure", "external"):
            continue
        for t in g["tests"]:
            out.append((t["testPassed"], bytes.fromhex(t["pk"]), bytes.fromhex(t["signature"]),
                        bytes.fromhex(t.get("context") or ""), bytes.fromhex(t["message"] or ""),
                        f'ACVP tg {g["tgId"]} tc {t["tcId"]}: {t.get("reason", "")}'))
    return out


def main(outdir):
    outdir = Path(outdir)
    vecs = openssl_vectors() + acvp_vectors()
    files, cur = [], []
    for v in vecs:
        size = 5 + 1312 + 2420 + len(v[3]) + len(v[4])
        if cur and 1 + sum(c[0] for c in cur) + size > LIMIT:
            files.append(cur)
            cur = []
        cur.append((size, v))
    files.append(cur)
    names = []
    for i, f in enumerate(files, 1):
        data = bytearray([len(f)])
        for _, (ok, pk, sig, ctx, msg, _) in f:
            data += bytes([int(ok)]) + len(msg).to_bytes(2, "little") + bytes([len(ctx)]) + pk + sig + ctx + msg
        name = f"MDVEC{i}"
        raw = outdir / f"{name}.bin"
        raw.write_bytes(data)
        subprocess.run(["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name, "-i", str(raw),
                        "-o", str(outdir / f"{name}.8xv")], check=True, capture_output=True)
        names.append(name)
    json.dump({"files": names, "vectors": [[v[0], v[5]] for _, v in sum(files, [])]},
              open(outdir / "mdvec.json", "w"), indent=1)
    print(f"{len(vecs)} vectors in {len(names)} AppVars")


if __name__ == "__main__":
    main(sys.argv[1])
