"""Inspect a v7 archive and exercise the proposed proof rules off-device.

Read only. Run with the same Python environment as make v7.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

from calibrate import Model, conv, u24


def appvar(archive, path):
    data = archive.read(path)
    body = data[55:-2]
    if (len(body) < 19 or len(body) != int.from_bytes(data[53:55], "little")
            or sum(body) % 65536 != int.from_bytes(data[-2:], "little")
            or body[5:13].rstrip(b"\0").decode() != Path(path).stem):
        raise ValueError(f"Invalid TI file {path}")
    return body[19:]


def read_stream(archive, subject, meta, lang_id):
    files = meta["files"]
    if not 1 <= len(files) <= 16:
        raise ValueError("Bad chain length")
    stream = bytearray()
    expected, crc = subject, None
    for i, name in enumerate(files):
        if name != expected + ".8xv":
            raise ValueError(f"Unexpected link {name}")
        raw = appvar(archive, f"packs/{subject}/{name}")
        if crc is not None and zlib.crc32(raw) != crc:
            raise ValueError(f"Broken link {name}")
        magic, ver, kind, seq, nxt, crc, length, _ = conv.LINK_HDR_STRUCT.unpack(raw[:24])
        if (magic, ver, kind, seq, length) != (b"LAIP", 7, int(i > 0), i, len(raw)-24):
            raise ValueError(f"Bad v7 link {name}")
        expected = nxt.rstrip(b"\0").decode()
        stream.extend(raw[24:])
    if expected or crc or len(stream) != meta["bytes"] or stream[-10:-6] != lang_id:
        raise ValueError(f"Inconsistent v7 subject {subject}")
    return bytes(stream)


def decode_subject(stream, meta, subject):
    count = u24(stream[-6:-4])
    start = len(stream)-10-6*count
    if start < 328 or count != meta["triples"]:
        raise ValueError(f"Bad clause table {subject}")
    # Strip the v7 extension so the existing v6 decoder can recover the text.
    model = Model(bytes(stream[:start]+stream[-4:]))
    facts = dict(zip(model.offsets, (fields[0] for fields in model.texts)))
    clauses = {}
    prev = -1
    for pos in range(start, len(stream)-10, 6):
        offset = u24(stream[pos:pos+3])
        v, o, end = stream[pos+3:pos+6]
        text = facts.get(offset, "")
        if not (prev < offset and 0 < v < o-1 < end-1 < len(text)
                and text[v-1] == text[o-1] == " "):
            raise ValueError(f"Bad clause {subject} at {offset}")
        clauses[offset] = (text[v:o-1], stream[pos:pos+6])
        prev = offset
    if len(model.offsets) != meta["concepts"]:
        raise ValueError("Concept count mismatch")
    return facts, clauses


@dataclass(frozen=True)
class Edge:
    subject: str
    relation: str
    target: str
    source: int
    negative: bool = False


def prove(edges, subject, prop):
    """Return status and source offsets. Only universal properties inherit."""
    # Test the entire bounded candidate set before accepting a conclusion.
    if len(edges) > 24:
        return "limit", {}
    proofs = {}
    for edge in edges:
        if edge.relation != "always_has" or edge.target != prop:
            continue
        paths = []
        if edge.subject == subject:
            paths.append((edge.source,))
        else:
            for link in edges:
                if (link.subject == subject and link.relation == "subclass"
                        and not link.negative and link.target == edge.subject):
                    contrary = next((e for e in edges if e.negative
                                     and (e.subject, e.relation, e.target) ==
                                     (subject, "subclass", edge.subject)), None)
                    if contrary:
                        return "conflict", {"membership": (link.source, contrary.source)}
                    paths.append((link.source, edge.source))
        for path in paths:
            sign = "no" if edge.negative else "yes"
            if sign not in proofs or len(path) < len(proofs[sign]):
                proofs[sign] = path
    if len(proofs) == 2:
        return "conflict", proofs
    return next(iter(proofs), "unknown"), proofs


def geometry_fixture(facts):
    # Reviewed mappings only. A missing or edited source fails closed.
    rules = {
        "A rectangle is a parallelogram with congruent diagonals.":
            ("rectangle", "subclass", "parallelogram"),
        "In a parallelogram, opposite sides are congruent.":
            ("parallelogram", "always_has", "congruent opposite sides"),
    }
    edges = [Edge(*triple, offset) for offset, text in facts.items()
             for sentence, triple in rules.items() if text.startswith(sentence)]
    properties = ("parallel opposite sides", "equal opposite angles",
                  "supplementary consecutive angles", "mutually bisecting diagonals")
    for offset, text in facts.items():
        if text == ("A parallelogram has opposite sides equal and parallel, opposite angles "
                    "equal, consecutive angles supplementary, and diagonals that bisect each other."):
            edges.extend(Edge("parallelogram", "always_has", prop, offset)
                         for prop in properties)
    return edges


def consequences(edges):
    """Enumerate proven subject/property pairs absent from the explicit edge set."""
    for link in edges:
        if link.relation != "subclass" or link.negative:
            continue
        for prop in edges:
            if prop.subject != link.target or prop.relation != "always_has":
                continue
            status, paths = prove(edges, link.subject, prop.target)
            if status in ("yes", "no") and len(paths[status]) == 2:
                yield dict(subject=link.subject, property=prop.target,
                           answer=status, sources=paths[status])


def inspect(path):
    with ZipFile(path) as archive:
        lang = appvar(archive, "LANG.8xv")
        reason = appvar(archive, "REASON.8xv")
        if len(lang) < 8 or lang[:4] != b"LNG7" or reason[:8] != b"RSN7"+lang[4:8]:
            raise ValueError("Mismatched LANG and REASON")
        report = json.loads(archive.read("report.json"))
        verbs = Counter()
        concepts = 0
        edges = []
        for name, meta in report["subjects"].items():
            stream = read_stream(archive, name, meta, lang[4:8])
            facts, clauses = decode_subject(stream, meta, name)
            verbs.update(verb for verb, _ in clauses.values())
            concepts += meta["concepts"]
            if name == "GEOM":
                edges = geometry_fixture(facts)
        status, proof = prove(edges, "rectangle", "congruent opposite sides")
        return dict(concepts=concepts, clauses=sum(verbs.values()), verbs=len(verbs),
                    most_common=verbs.most_common(8), geometry=status, sources=proof,
                    derived=list(consequences(edges)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(inspect(parser.parse_args().archive), indent=2))
