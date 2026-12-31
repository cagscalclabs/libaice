"""Stage the tested calculator bundle, SDK and user documentation."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]


def assemble(root):
    source = root/"bin/libaice-v7.zip"
    destination = root/"release"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir()
    with ZipFile(source) as bundle:
        report = json.loads(bundle.read("report.json"))
        files = ["LIBAICE.8xv", "AICHAT.8xp", "LANG.8xv", "REASON.8xv",
                 "INSTALL.txt", "report.json", "validation.json"]
        subjects = report["subjects"]
        if set(subjects) != {p.stem for p in (root/"training/data/subfields").glob("*.jsonl")}:
            raise ValueError("Unexpected subject list")
        for name, meta in subjects.items():
            if not meta["files"]:
                raise ValueError("Missing shards for "+name)
            for i, file in enumerate(meta["files"]):
                if file != name+str(i or "")+".8xv":
                    raise ValueError("Unexpected shard "+file)
                files.append(f"packs/{name}/{file}")
        for file in files:
            path = destination/file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(file))

    extras = {"src/libaice.h":"sdk/include/libaice.h",
              "bin/LIBAICE.lib":"sdk/lib/libload/libaice.lib",
              "LICENSE":"LICENSE"}
    for doc in (root/"docs").glob("*.md"):
        extras["docs/"+doc.name] = "docs/"+doc.name
    for src, dst in extras.items():
        path = destination/dst
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/src,path)
    archive = destination/source.name
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for file in sorted(files+list(extras.values())):
            out.write(destination/file, file)
    with ZipFile(archive) as out:
        if out.testzip() or len(out.namelist()) != len(files)+len(extras):
            raise ValueError("Invalid release archive")
    print(archive, len(subjects), "subjects")


if __name__ == "__main__":
    assemble(ROOT)
