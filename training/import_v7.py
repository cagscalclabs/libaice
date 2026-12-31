"""Build a separate v7 candidate from compiled Colab output, without Qwen."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
from zipfile import ZipFile

from calibrate import ROOT, conv
from language import bundle
from reason_preview import appvar, decode_subject, inspect, read_stream

NON_VERBS = set("of with and for in by to where on or from as at into than that which when if through without".split())


def clean_frames(payload):
    kept = bytearray(payload[:8])
    rejected = []
    pos = 8
    while pos < len(payload):
        plan, left, right = struct.unpack_from("BBB", payload, pos)
        end = pos + 3 + left + right
        if end > len(payload) or not 1 <= plan <= 11:
            raise ValueError("Invalid REASON frame")
        frame = (payload[pos+3:pos+3+left]+b"@"+payload[pos+3+left:end]).decode("ascii")
        # Purpose, calculation, representation and measurement are distinct.
        if (plan == 1 and "measurement" in frame or
                plan == 2 and frame in ("@ how is represented", "@ how is calculated")):
            rejected.append(frame)
        else:
            kept.extend(payload[pos:end])
        pos = end
    return bytes(kept), rejected


def prepare(path, out):
    if path.resolve() == (out/"libaice-v7.zip").resolve():
        raise ValueError("Choose a separate output directory")
    audit = inspect(path)
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError("Damaged input archive")
        report = json.loads(archive.read("report.json"))
        lang = appvar(archive, "LANG.8xv")
        reason, rejected = clean_frames(appvar(archive, "REASON.8xv"))
        (out/"LANG.8xv").write_bytes(archive.read("LANG.8xv"))
        entry = conv.build_var_entry("REASON", reason, archived=True)
        (out/"REASON.8xv").write_bytes(conv.wrap_ti8x([entry], comment="LAIP 7 REASON"))
        report.update(reason_frames=report["reason_frames"]-len(rejected),
                      reason_bytes=len(reason), removed_frames=rejected)
        for subject, meta in report["subjects"].items():
            stream = read_stream(archive, subject, meta, lang[4:8])
            facts, clauses = decode_subject(stream, meta, subject)
            rows = [row for verb, row in clauses.values() if verb not in NON_VERBS]
            start = len(stream)-10-6*len(clauses)
            updated = (stream[:start]+b"".join(rows)+lang[4:8]+
                       struct.pack("<H", len(rows))+stream[-4:])
            raw = appvar(archive, f"packs/{subject}/{subject}.8xv")
            math_enabled = bool(conv.LINK_HDR_STRUCT.unpack(raw[:24])[-1] & 1)
            _, files = conv.pack_chain(updated, subject, out, version=7, enable_math=math_enabled)
            meta.update(bytes=len(updated), triples=len(rows), removed=len(clauses)-len(rows),
                        files=[f.name for f in files])
            if decode_subject(updated, meta, subject)[0] != facts:
                raise ValueError("Source text changed")
    (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT.parent/"obj/v7")
    args = parser.parse_args()
    out = args.out.resolve()
    before = prepare(args.archive, out)
    subprocess.run([sys.executable, "tests/host/qa/calibration.py", str(out)],
                   check=True, cwd=ROOT.parent)
    bundle(out)
    after = inspect(out/"libaice-v7.zip")
    if before["derived"] != after["derived"]:
        raise ValueError("Derived geometry results changed")
    (out/"audit.json").write_text(json.dumps(dict(input=before, output=after), indent=2)+"\n")
    print(out/"libaice-v7.zip", after["clauses"], "retained clauses")
